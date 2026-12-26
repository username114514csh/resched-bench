"""Build train-only RFT and iterative DPO data from local evaluation episodes.

Use --rollouts once per sampling run. Reference PASS rows can supply a chosen
trajectory, but never enter RFT or the rejected pool. Ranking uses the terminal
verdict and score once, with shorter successful trajectories breaking ties.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import warnings

DEFAULT_MANIFEST = Path(__file__).with_name("unified_18factory_split_manifest.json")
if str(DEFAULT_MANIFEST.parent.parent) not in sys.path:
    sys.path.insert(0, str(DEFAULT_MANIFEST.parent.parent))

from resched_bench.exporter import _format_messages


def _train_index(manifest):
    """A custom manifest may select tasks but cannot reassign held-out factories."""
    official = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    allowed = set(official["train_factories"])
    held_tasks, held_factories, held_sources = set(), set(), set()
    for source in (official, manifest):
        for split in ("val", "test", "heldout"):
            held_factories.update(source.get(f"{split}_factories", []))
            for task in source.get(f"{split}_tasks", []):
                held_tasks.add(task["task_id"])
                held_factories.add(task["factory_id"])
                if task.get("source_sha256"):
                    held_sources.add(task["source_sha256"])
    train = set(manifest.get("train_factories", [t["factory_id"] for t in manifest["train_tasks"]]))
    if train - allowed or train & held_factories:
        raise ValueError("Factory leakage in training manifest")
    index = {}
    for task in manifest["train_tasks"]:
        tid = task["task_id"]
        if (tid in held_tasks or tid in index or task["factory_id"] not in train
                or held_factories.intersection(tid.lower().split("_"))
                or task.get("source_sha256") in held_sources):
            raise ValueError(f"Task or source leakage in manifest: {tid}")
        index[tid] = task
    return index


def _validate_row(row, index):
    tid = row.get("task_id")
    if tid not in index:
        raise ValueError(f"Potential leakage: {tid!r} is not a manifest Train-10 task")
    entry = index[tid]
    for info in (row, row.get("metadata") or {}, row.get("verification") or {}):
        if (info.get("task_id", tid) != tid
                or info.get("factory_id", entry["factory_id"]) != entry["factory_id"]
                or info.get("source_factory_id", entry["factory_id"]) != entry["factory_id"]
                or info.get("split", "train") != "train"
                or info.get("source_sha256", entry.get("source_sha256")) != entry.get("source_sha256")):
            raise ValueError(f"Potential leakage: conflicting task, factory or split for {tid}")
    for message in row.get("messages") or []:
        if message.get("role") == "assistant":
            break
        content = str(message.get("content", "")).strip()
        if message.get("role") == "user" and content.startswith("Task ID: "):
            if content.removeprefix("Task ID: ").split(". ", 1)[0].rstrip(".") != tid:
                raise ValueError(f"Potential leakage: opening prompt does not match {tid}")


def _messages(row):
    messages = row.get("messages")
    if not messages and row.get("steps"):
        # Older AgentRunner exports only saved sandbox actions and observations.
        # Reuse the benchmark's canonical, public-only export for those rows.
        messages = _format_messages(row)
    turns = [{"role": m["role"], "content": m["content"]} for m in messages or []]
    # A terminal tool receipt is not a policy decision.
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    return turns


def _verified_pass(row):
    report = row.get("verification") or {}
    return (
        row.get("verdict") == "PASS"
        and report.get("verdict", "PASS") == "PASS"
        and row.get("verifier_verdict", "PASS") == "PASS"
        and row.get("termination_reason", "finished") == "finished"
        and row.get("submitted", True) and row.get("success", True)
        and not (row.get("truncated") or row.get("step_limit_exceeded")
                 or row.get("clean_control_false_alarm") or row.get("frozen_prefix_violated"))
    )


def _rank(item):
    return item["score"], -item["num_steps"]


def _action_key(content):
    """Compare decisions while retaining malformed completions as format negatives."""
    if isinstance(content, str):
        try:
            action = json.loads(content)
        except json.JSONDecodeError:
            return content
    else:
        action = content
    if isinstance(action, dict) and "tool" in action:
        return action["tool"], action.get("args", {})
    return action


def _first_action_fork(good, bad):
    """Return the first action difference under a shared prompt and observations."""
    for i, (left, right) in enumerate(zip(good, bad)):
        if left == right:
            continue
        if left["role"] != "assistant" or right["role"] != "assistant":
            return None
        if _action_key(left["content"]) != _action_key(right["content"]):
            return i
    return None


def _pair(chosen, rejected, *, single_turn_fork=False):
    good, bad = chosen["messages"], rejected["messages"]
    n = _first_action_fork(good, bad)
    if not n:
        return None
    end = n + 1 if single_turn_fork else None
    return {
        "task_id": chosen["task_id"], "factory_id": chosen["factory_id"],
        "workspace_init_hash": chosen["workspace_init_hash"],
        "prompt": good[:n], "chosen": good[n:end], "rejected": bad[n:end],
        "chosen_verdict": "PASS", "rejected_verdict": rejected["verdict"],
        "chosen_score": chosen["score"], "rejected_score": rejected["score"],
        "chosen_source": chosen["source"], "failure_mode": rejected["failure_mode"],
    }


def build_onpolicy_pairs(rollouts, manifest=None, reference_sft=(), *, single_turn_fork=False):
    """Return (RFT rows, DPO rows, summary). Validate every input before filtering."""
    rollouts, reference_sft = list(rollouts), list(reference_sft)
    if manifest is None:
        manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    index = _train_index(manifest)
    for rows in (rollouts, reference_sft):
        for row in rows:
            _validate_row(row, index)

    groups = defaultdict(dict)
    skipped = Counter()
    for source, rows in (("onpolicy", rollouts), ("reference", reference_sft)):
        for row in rows:
            tid = row["task_id"]
            meta = row.get("metadata") or {}
            workspace = row.get("workspace_init_hash") or meta.get("workspace_init_hash")
            if not isinstance(workspace, str) or not workspace.strip():
                skipped["missing_workspace_hash"] += 1
                continue
            steps = row.get("steps") or []
            if (meta.get("workspace_init_hash", workspace) != workspace
                    or (steps and steps[0].get("state_hash_before", workspace) != workspace)):
                raise ValueError(f"Conflicting initial workspace hashes for {tid}")
            attribution = row.get("failure_attribution") or {}
            if attribution.get("category") in {"material_missing", "env_or_verifier_fault"}:
                skipped["environment_error"] += 1
                continue
            passed = _verified_pass(row)
            if source == "reference" and not passed:
                skipped["non_pass_reference"] += 1
                continue
            verdict = row.get("verdict")
            if verdict not in {"PASS", "PARTIAL", "FAIL", "TRUNCATED"}:
                raise ValueError(f"Missing or invalid verdict for {tid}")
            if verdict == "PASS" and not passed:
                skipped["unverified_pass"] += 1
                continue
            messages = _messages(row)
            if not messages or messages[0]["role"] == "assistant":
                skipped["missing_conversation"] += 1
                continue
            score = float(row.get("score") or 0)
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for {tid}")
            actions = sum(m["role"] == "assistant" for m in messages)
            item = {
                "task_id": tid, "factory_id": index[tid]["factory_id"],
                "workspace_init_hash": workspace, "messages": messages,
                "verdict": verdict, "score": score, "source": source,
                "num_steps": int(row.get("num_steps", meta.get("num_steps", actions))),
            }
            if not passed:
                item["failure_mode"] = (row.get("failure_mode") or attribution.get("sub_reason") or verdict)
            first = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
            prompt = json.dumps(messages[:first], sort_keys=True, ensure_ascii=False)
            group = groups[tid, workspace, prompt]
            signature = json.dumps(messages[first:], sort_keys=True, ensure_ascii=False)
            if signature in group:
                skipped["duplicate"] += 1
                previous = group[signature]
                if previous["verdict"] == "PASS" or not passed:
                    continue
            group[signature] = item

    sft, pairs = [], []
    failures = Counter()
    for group in groups.values():
        passes = [item for item in group.values() if item["verdict"] == "PASS"]
        best = max(passes, key=_rank, default=None)
        for item in group.values():
            if item["source"] != "onpolicy":
                continue
            if item["verdict"] == "PASS":
                sft.append(item.copy())
                if _rank(item) == _rank(best):
                    continue
                item["failure_mode"] = "suboptimal_pass"
            failures[item["failure_mode"]] += 1
            pair = _pair(best, item, single_turn_fork=single_turn_fork) if best else None
            if pair:
                pairs.append(pair)
            else:
                skipped["unmatched_negative"] += 1

    if skipped["missing_workspace_hash"]:
        warnings.warn(f"Skipped {skipped['missing_workspace_hash']} rows without workspace_init_hash")
    summary = {
        "num_onpolicy_pass": len(sft), "num_onpolicy_hard_neg": sum(failures.values()),
        "num_pairs": len(pairs), "failure_mode_breakdown": dict(failures),
        "leakage_check_passed": True, "skipped": dict(skipped),
    }
    return sft, pairs, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, action="append", required=True)
    parser.add_argument("--reference-sft", type=Path)
    parser.add_argument("--single-turn-fork", action="store_true",
                        help="Keep only the first differing assistant action on each side.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=Path("training/outputs/onpolicy"))
    args = parser.parse_args(argv)
    rollouts = []
    for path in args.rollouts:
        episodes = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(episodes, list):
            raise ValueError(f"Expected a JSON list from --save-trajectories in {path}")
        rollouts.extend(episodes)
    references = []
    if args.reference_sft:
        references = [json.loads(line) for line in args.reference_sft.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sft, pairs, summary = build_onpolicy_pairs(
        rollouts, manifest, references, single_turn_fork=args.single_turn_fork
    )
    assert summary["leakage_check_passed"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train.jsonl", sft), ("dpo_train.jsonl", pairs)):
        with (args.out_dir / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
