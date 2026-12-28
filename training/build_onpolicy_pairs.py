"""Build train-only RFT and iterative DPO data from local evaluation episodes.

Use --rollouts once per sampling run. Reference PASS rows can supply a chosen
trajectory, but never enter RFT, the rejected pool or on-policy GRPO statistics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import warnings

DEFAULT_MANIFEST = Path(__file__).with_name("unified_18factory_split_manifest.json")
if str(DEFAULT_MANIFEST.parent.parent) not in sys.path:
    sys.path.insert(0, str(DEFAULT_MANIFEST.parent.parent))

from resched_bench.exporter import _format_messages
from verl_env.grpo_reward import GRPORewardShaper, compute_grpo_group_rewards


def _digest(value):
    return value.strip().lower() if isinstance(value, str) else ""


class TrainSplit:
    """Shared evaluator and dataset guard. A custom split can only add exclusions."""

    def __init__(self, manifest=None):
        official = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
        self.factories = set(official["train_factories"])
        self.official = {t["task_id"]: t for t in official["train_tasks"]}
        self.sources = {(t["factory_id"], _digest(t["source_sha256"])) for t in self.official.values()}
        self.held_tasks, self.held_factories, self.held_sources = set(), set(), set()
        for source in (official, manifest or {}):
            for split in ("val", "test", "heldout"):
                self.held_factories.update(source.get(f"{split}_factories", []))
                for task in source.get(f"{split}_tasks", []):
                    self.held_tasks.add(task["task_id"].lower())
                    self.held_factories.add(task["factory_id"])
                    if task.get("source_sha256"):
                        self.held_sources.add(_digest(task["source_sha256"]))
        selection = official if manifest is None else manifest
        selected = set(selection.get("train_factories", self.factories - self.held_factories))
        if selected - self.factories or selected & self.held_factories:
            raise ValueError("Factory leakage in training manifest")
        self.index = {}
        for task in selection.get("train_tasks", []):
            tid = task["task_id"]
            if tid in self.index or task["factory_id"] not in selected:
                raise ValueError(f"Task or factory leakage in manifest: {tid}")
            sha = task.get("source_sha256", self.official.get(tid, {}).get("source_sha256"))
            self.index[tid] = self.validate_identity(tid, task["factory_id"], sha)

    def validate_identity(self, tid, factory, source_sha256, *, require_train_source=True):
        sha = _digest(source_sha256)
        if (not isinstance(tid, str) or not tid.strip() or tid.lower() in self.held_tasks
                or self.held_factories.intersection(re.split("[^a-z0-9]+", tid.lower()))
                or not isinstance(factory, str) or factory not in self.factories or factory in self.held_factories
                or not sha or sha in self.held_sources
                or (require_train_source and (factory, sha) not in self.sources)):
            raise ValueError(f"Potential leakage: invalid Train-10 task, factory or source_sha256 for {tid!r}")
        known = self.official.get(tid)
        if known and (factory != known["factory_id"] or sha != _digest(known["source_sha256"])):
            raise ValueError(f"Potential leakage: conflicting official identity for {tid}")
        return {"task_id": tid, "factory_id": factory, "source_sha256": sha}


def _validate_row(row, split, allow_synthetic_train):
    tid = row.get("task_id")
    if not isinstance(tid, str) or not tid.strip():
        raise ValueError("Potential leakage: missing or invalid task_id")
    infos = (row, row.get("metadata") or {}, row.get("verification") or {})
    if tid not in split.index and allow_synthetic_train:
        factory = next((info[key] for info in infos for key in ("factory_id", "source_factory_id")
                        if key in info), None)
        sha = next((part["source_sha256"] for info in infos for part in (info, info.get("instance") or {})
                    if "source_sha256" in part), None)
        split.index[tid] = split.validate_identity(tid, factory, sha)
    if tid not in split.index:
        raise ValueError(f"Potential leakage: {tid!r} is not a manifest Train-10 task")
    entry = split.index[tid]
    for info in infos:
        if (info.get("task_id", tid) != tid
                or info.get("factory_id", entry["factory_id"]) != entry["factory_id"]
                or info.get("source_factory_id", entry["factory_id"]) != entry["factory_id"]
                or info.get("split", "train") != "train"
                or any(_digest(part["source_sha256"]) != entry["source_sha256"]
                       for part in (info, info.get("instance") or {}) if "source_sha256" in part)):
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


def _reward(shaper, row, num_steps):
    """Use the raw verifier checks when available, with scalar support for older exports."""
    report = row.get("verification") or {}
    steps = row.get("steps") or []
    reason = row.get("termination_reason", "finished")
    truncated = bool(row.get("truncated") or row.get("step_limit_exceeded")
                     or row["verdict"] == "TRUNCATED" or reason == "max_steps_exceeded")
    common = dict(
        truncated=truncated,
        submitted=bool(row.get("submitted", True) and reason == "finished" and not truncated),
        schema_checked=row.get("schema_checked", any(
            s.get("ok") and s.get("action", {}).get("tool") == "check_schema" for s in steps
        )),
        tool_error_count=row.get("tool_error_count", sum(s.get("ok") is False for s in steps)),
        step_count=num_steps,
    )
    clean = row.get("is_clean_control", report.get("is_clean_control"))
    gap = report.get("optimality_gap_pct", row.get("optimality_gap_pct"))
    if gap is not None and not math.isfinite(float(gap)):
        raise ValueError(f"Non-finite optimality gap for {row['task_id']}")
    if report.get("checks"):
        return shaper.score_report(report, is_clean_control=clean, **common)

    # Legacy SFT/episode exports may carry only the terminal verdict. Never use
    # the discrete benchmark score as a proxy for the objective gap.
    metrics = {**row, **report}
    verdict = metrics["verdict"]
    feasible = metrics.get("hard_feasible", verdict in ("PASS", "PARTIAL"))
    feasible = feasible and not (row.get("hard_failed_checks") or row.get("frozen_prefix_violated"))
    valid_log = metrics.get("change_log_valid", verdict == "PASS" or gap is not None)
    return shaper.score_metrics(
        hard_feasible=bool(feasible), optimality_gap_pct=gap, change_log_valid=valid_log,
        is_clean_control=bool(clean), num_moved_ops=metrics.get("num_moved_ops") or 0,
        total_shift=metrics.get("total_shift") or 0, raw_verdict=verdict,
        terminal_schema_clean=metrics.get("terminal_schema_clean", False), **common,
    )


def _rank(item):
    return item["grpo_reward"], -item["num_steps"]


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
    if chosen["source"] == "reference":
        # The SFT exporter and AgentRunner render different opening instructions.
        # Use the policy's prompt, retaining all subsequent observation checks.
        start_good = next(i for i, m in enumerate(good) if m["role"] == "assistant")
        start_bad = next(i for i, m in enumerate(bad) if m["role"] == "assistant")
        if all(m["role"] in {"system", "user"} for m in good[:start_good] + bad[:start_bad]):
            good = bad[:start_bad] + good[start_good:]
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
        "grpo_reward_chosen": chosen["grpo_reward"],
        "grpo_reward_rejected": rejected["grpo_reward"],
        "grpo_advantage_chosen": chosen["grpo_advantage"],
        "grpo_advantage_rejected": rejected["grpo_advantage"],
        "reward_margin": chosen["grpo_reward"] - rejected["grpo_reward"],
    }


def _prepare_item(row, identity, source, shaper, skipped):
    tid = row["task_id"]
    meta = row.get("metadata") or {}
    workspace = row.get("workspace_init_hash") or meta.get("workspace_init_hash")
    if not isinstance(workspace, str) or not workspace.strip():
        skipped["missing_workspace_hash"] += 1
        return None
    steps = row.get("steps") or []
    if (meta.get("workspace_init_hash", workspace) != workspace
            or (steps and steps[0].get("state_hash_before", workspace) != workspace)):
        raise ValueError(f"Conflicting initial workspace hashes for {tid}")
    attribution = row.get("failure_attribution") or {}
    if attribution.get("category") in {"material_missing", "env_or_verifier_fault"}:
        skipped["environment_error"] += 1
        return None
    passed = _verified_pass(row)
    if source == "reference" and not passed:
        skipped["non_pass_reference"] += 1
        return None
    verdict = row.get("verdict")
    if verdict not in {"PASS", "PARTIAL", "FAIL", "TRUNCATED"}:
        raise ValueError(f"Missing or invalid verdict for {tid}")
    messages = _messages(row)
    if not messages or messages[0]["role"] == "assistant":
        skipped["missing_conversation"] += 1
        return None
    score = float(row.get("score") or 0)
    if not math.isfinite(score):
        raise ValueError(f"Non-finite score for {tid}")
    actions = sum(m["role"] == "assistant" for m in messages)
    num_steps = int(row.get("num_steps", meta.get("num_steps", actions)))
    reward = _reward(shaper, row, num_steps)
    if verdict == "PASS" and not (passed and reward.success):
        skipped["unverified_pass"] += 1
        return None
    item = {
        **identity, "workspace_init_hash": workspace, "messages": messages,
        "verdict": verdict, "score": score, "source": source, "num_steps": num_steps,
        "grpo_reward": reward.total_reward,
    }
    if not passed:
        item["failure_mode"] = row.get("failure_mode") or attribution.get("sub_reason") or verdict
    return item


def build_onpolicy_pairs(rollouts, manifest=None, reference_sft=(), *, single_turn_fork=False,
                         allow_synthetic_train=False, min_reward_margin=0.05, max_pairs_per_task=4):
    """Return (RFT rows, DPO rows, summary). Validate every input before filtering."""
    if not math.isfinite(min_reward_margin) or min_reward_margin < 0 or max_pairs_per_task < 0:
        raise ValueError("Reward margin and pair cap must be finite and non-negative")
    split = TrainSplit(manifest)
    rollouts, reference_sft = list(rollouts), list(reference_sft)
    for rows in (rollouts, reference_sft):
        for row in rows:
            _validate_row(row, split, allow_synthetic_train)

    shaper = GRPORewardShaper()
    groups = defaultdict(list)
    references = {}
    skipped = Counter()
    for source, rows in (("onpolicy", rollouts), ("reference", reference_sft)):
        for row in rows:
            item = _prepare_item(row, split.index[row["task_id"]], source, shaper, skipped)
            if item is None:
                continue
            key = item["task_id"], item["workspace_init_hash"]
            if source == "onpolicy":
                groups[key].append(item)
            elif key not in references or _rank(item) > _rank(references[key]):
                references[key] = item

    rft_by_task, pairs = {}, []
    candidates = defaultdict(list)
    failures = Counter()
    rewards = []
    pass_count = 0
    for (tid, workspace), group in groups.items():
        # Repeated samples count toward the policy distribution, even when they
        # would produce duplicate training examples.
        stats = compute_grpo_group_rewards([item["grpo_reward"] for item in group])
        rewards.extend(stats["rewards"])
        for item, advantage in zip(group, stats["advantages"]):
            item["grpo_advantage"] = advantage
        passes = [item for item in group if item["verdict"] == "PASS"]
        pass_count += len(passes)
        if passes:
            best = max(passes, key=_rank)
            if tid not in rft_by_task or _rank(best) > _rank(rft_by_task[tid]):
                rft_by_task[tid] = best
        else:
            best = references.get((tid, workspace))
            if best:
                # Project the reference onto the policy group's scale without
                # including it in the group's mean or standard deviation.
                best["grpo_advantage"] = 0.0
                if not stats["is_degenerate"]:
                    scale = stats["std_reward"] + shaper.config.advantage_eps
                    best["grpo_advantage"] = (best["grpo_reward"] - stats["mean_reward"]) / scale

        seen = set()
        for item in group:
            if item["verdict"] == "PASS":
                if item["grpo_reward"] >= best["grpo_reward"]:
                    continue
                item["failure_mode"] = "suboptimal_pass"
            signature = json.dumps(item["messages"], sort_keys=True, ensure_ascii=False)
            if signature in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(signature)
            failures[item["failure_mode"]] += 1
            if best is None:
                skipped["unmatched_negative"] += 1
                continue
            margin = best["grpo_reward"] - item["grpo_reward"]
            if margin <= 0 or margin < min_reward_margin:
                skipped["insufficient_margin"] += 1
                continue
            pair = _pair(best, item, single_turn_fork=single_turn_fork)
            if pair:
                candidates[tid].append(pair)
            else:
                skipped["unmatched_negative"] += 1

    sft = list(rft_by_task.values())
    for task_pairs in candidates.values():
        task_pairs.sort(key=lambda pair: pair["reward_margin"], reverse=True)
        if single_turn_fork:
            # Later continuations can collapse to the same fork. Retain the
            # largest margin for each distinct rejected decision.
            unique = {}
            for pair in task_pairs:
                fork = (pair["workspace_init_hash"], pair["prompt"], _action_key(pair["rejected"][0]["content"]))
                unique.setdefault(json.dumps(fork, sort_keys=True, ensure_ascii=False), pair)
            if len(unique) < len(task_pairs):
                skipped["duplicate_fork"] += len(task_pairs) - len(unique)
            task_pairs = list(unique.values())
        pairs.extend(task_pairs[:max_pairs_per_task])
        if len(task_pairs) > max_pairs_per_task:
            skipped["pair_cap"] += len(task_pairs) - max_pairs_per_task
    if skipped["missing_workspace_hash"]:
        warnings.warn(f"Skipped {skipped['missing_workspace_hash']} rows without workspace_init_hash")
    overall = compute_grpo_group_rewards(rewards)
    num_ref = sum(p["chosen_source"] == "reference" for p in pairs)
    summary = {
        "onpolicy_pass_rate": pass_count / len(rewards) if rewards else 0.0,
        "grpo_reward_mean": overall["mean_reward"], "grpo_reward_std": overall["std_reward"],
        "num_rft_rows": len(sft), "num_onpolicy_pass": pass_count,
        "num_onpolicy_hard_neg": sum(failures.values()), "num_pairs": len(pairs),
        "num_onpolicy_chosen_pairs": len(pairs) - num_ref, "num_ref_chosen_pairs": num_ref,
        "failure_mode_breakdown": dict(failures), "leakage_check_passed": True,
        "skipped": dict(skipped),
    }
    return sft, pairs, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, action="append", required=True)
    parser.add_argument("--reference-sft", type=Path)
    parser.add_argument("--single-turn-fork", action="store_true",
                        help="Keep only the first differing assistant action on each side.")
    parser.add_argument("--manifest", type=Path, help="Optional task selection within the official Train-10 split.")
    parser.add_argument("--allow-synthetic-train", action="store_true",
                        help="Accept new task IDs with an official Train-10 factory and matching source SHA.")
    parser.add_argument("--min-reward-margin", type=float, default=0.05, help="Minimum positive GRPO reward gap.")
    parser.add_argument("--max-pairs-per-task", type=int, default=4, help="Keep the largest reward gaps per task.")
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
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
    sft, pairs, summary = build_onpolicy_pairs(
        rollouts, manifest, references, single_turn_fork=args.single_turn_fork,
        allow_synthetic_train=args.allow_synthetic_train, min_reward_margin=args.min_reward_margin,
        max_pairs_per_task=args.max_pairs_per_task,
    )
    assert summary["leakage_check_passed"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_rft.jsonl", sft), ("sft_train.jsonl", sft), ("dpo_train.jsonl", pairs)):
        with (args.out_dir / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
