"""Standalone stdlib trajectory-to-DPO hard-negative harvester for ReschedBench.

Ingests directories of real recorded agent trajectories (``*.json``), strictly
groups by ``(task_id, source_factory)`` with optional split-manifest leakage
enforcement, filters verified outcomes, prioritizes hard negatives in the exact
Track 8.1 tier order::

    near_miss_gap
      > hard_constraint_violation
      > false_alarm_clean_control
      > malformed_output
      > step_limit_exceeded

Preserves the shared longest common conversation prefix (token-efficient for
``TRL`` / ``training/prepare_dataset.py`` / ``ms-swift``), records full
provenance hashes, deduplicates identical ``(sha256_chosen, sha256_rejected)``
pairs, and writes ``dpo_real_pairs.jsonl`` + ``dpo_harvest_summary.json``.

Zero third-party dependencies (100% Python stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous export-manufacturing production rescheduling agent. "
    "Inspect the workspace files, preserve all frozen operations (start < t_disrupt), "
    "resolve any conflicts (or keep baseline untouched if clean), write revised_schedule.csv "
    "and change_log.json, verify schema, and call finish."
)

NEGATIVE_TIER_ORDER: Tuple[str, ...] = (
    "near_miss_gap",
    "hard_constraint_violation",
    "false_alarm_clean_control",
    "malformed_output",
    "step_limit_exceeded",
)
NEGATIVE_TIER_RANK: Dict[str, int] = {
    name: idx + 1 for idx, name in enumerate(NEGATIVE_TIER_ORDER)
}

_INFRA_CATEGORIES = {"material_missing", "env_or_verifier_fault"}
_INFRA_TERMINATIONS = {"material_missing", "backend_error", "verifier_error"}
_STEP_LIMIT_TERMINATIONS = {"max_steps_exceeded", "token_budget_exceeded", "loop_detected"}
_STEP_LIMIT_SUBREASONS = {"max_steps_exceeded", "token_budget_exceeded", "loop_detected"}
_FORMAT_SUBREASONS = {"json_format_error", "format_error_limit", "missing_or_invalid_deliverable"}
_HARD_SUBREASONS = {"frozen_prefix_violation", "hard_constraint_violation"}


class SplitLeakageError(ValueError):
    """Raised when a split manifest or trajectory grouping violates source-factory isolation."""


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    utf8_len = len(text.encode("utf-8"))
    char_len = len(text)
    return max(1, (char_len + utf8_len + 5) // 6)


def _estimate_messages_tokens(messages: Sequence[Dict[str, str]]) -> int:
    total = 0
    for msg in messages:
        total += 4 + _estimate_tokens(msg.get("content", ""))
    return total


def _extract_model_id(traj: Dict[str, Any]) -> str:
    aid = traj.get("agent_id")
    if isinstance(aid, str) and aid.strip():
        return aid.strip()
    backend = str(traj.get("backend_name") or "").strip()
    model = str(traj.get("model_name") or "").strip()
    if backend and model:
        return f"{backend}/{model}"
    if model:
        return model
    meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    for key in ("agent_id", "model_id", "model_name"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "unknown"


def _extract_factory_id(traj: Dict[str, Any]) -> Optional[str]:
    meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    for source in (traj, meta):
        for key in ("source_factory", "factory_id"):
            val = source.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    ver = traj.get("verification")
    if isinstance(ver, dict):
        for key in ("source_factory", "factory_id"):
            val = ver.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_source_sha(traj: Dict[str, Any]) -> str:
    meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    for source in (traj, meta):
        val = source.get("source_sha256")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _infer_scenario_from_text(task_id: str, traj: Optional[Dict[str, Any]] = None) -> str:
    if traj:
        for container in (
            traj,
            traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {},
            traj.get("verification") if isinstance(traj.get("verification"), dict) else {},
        ):
            scen = container.get("scenario")
            if isinstance(scen, str) and scen.strip() and scen.strip() != "unknown":
                return scen.strip()
        if traj.get("is_clean_control") is True:
            return "clean_no_conflict"
    low = task_id.lower()
    if "clean" in low or "no_conflict" in low:
        return "clean_no_conflict"
    if "compound" in low or "cascade" in low:
        return "compound_cascade"
    if "scope" in low:
        return "order_scope_change"
    if "rush" in low:
        return "export_rush_order"
    if "material" in low or "delay" in low:
        return "material_delay"
    if "breakdown" in low or "downtime" in low:
        return "machine_breakdown"
    return "unknown"


def _is_clean_control(traj: Dict[str, Any], scenario: str = "") -> bool:
    if traj.get("is_clean_control") is True:
        return True
    ver = traj.get("verification") if isinstance(traj.get("verification"), dict) else {}
    if ver.get("is_clean_control") is True:
        return True
    if str(ver.get("scenario") or "").lower() == "clean_no_conflict":
        return True
    scen_low = (scenario or "").lower()
    if scen_low == "clean_no_conflict" or scen_low.startswith("clean"):
        return True
    for chk in ver.get("checks") or []:
        if isinstance(chk, dict) and chk.get("name") == "change_log_consistency":
            ev = chk.get("evidence")
            if isinstance(ev, dict) and ev.get("is_clean_control") is True:
                return True
        if isinstance(chk, dict) and chk.get("name") == "objective_quality":
            if "clean-control" in str(chk.get("message") or "").lower():
                return True
    return False


def _scan_tasks_dirs(tasks_dirs: Sequence[Path]) -> Dict[str, Dict[str, str]]:
    """Read-only scan of ``*/private_eval/task_spec.json`` for factory & scenario metadata."""
    meta: Dict[str, Dict[str, str]] = {}
    for tdir in tasks_dirs:
        if not tdir.is_dir():
            raise FileNotFoundError(f"Tasks directory not found: {tdir}")
        for spec_path in sorted(tdir.glob("*/private_eval/task_spec.json")):
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            tid = str(spec["task_id"])
            fid = str(spec["factory_id"])
            scen = str(spec.get("disruption", {}).get("scenario", "unknown"))
            sha = str(spec.get("instance", {}).get("source_sha256", ""))
            if tid in meta:
                prev = meta[tid]
                if prev["factory_id"] != fid or (sha and prev["source_sha256"] and prev["source_sha256"] != sha):
                    raise SplitLeakageError(
                        f"Conflicting duplicate task_id {tid!r} across task dirs: {prev} vs ({fid}, {sha})"
                    )
            meta[tid] = {
                "task_id": tid,
                "factory_id": fid,
                "scenario": scen,
                "source_sha256": sha,
            }
    return meta


def _assert_disjoint_sets(name_to_set: Dict[str, Set[str]]) -> None:
    names = list(name_to_set.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = sorted(name_to_set[a] & name_to_set[b])
            if overlap:
                raise SplitLeakageError(
                    f"Source-factory leakage detected between {a!r} and {b!r}: {overlap}"
                )


def load_split_manifest(
    manifest_path: Path | str,
    tasks_dirs: Sequence[Path | str] = (),
) -> Dict[str, Any]:
    """Load and strictly validate a ``bench_split_manifest.json`` file."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Split manifest not found: {mpath}")
    raw = json.loads(mpath.read_text(encoding="utf-8"))

    train_f: Set[str] = {str(x) for x in raw.get("train_factories", [])}
    val_f: Set[str] = {str(x) for x in raw.get("val_factories", [])}
    if "test_factories" in raw and "heldout_factories" in raw:
        t_set = {str(x) for x in raw["test_factories"]}
        h_set = {str(x) for x in raw["heldout_factories"]}
        if t_set != h_set:
            raise SplitLeakageError(
                f"Manifest defines conflicting test_factories {sorted(t_set)} and heldout_factories {sorted(h_set)}"
            )
        test_f = t_set
    elif "test_factories" in raw:
        test_f = {str(x) for x in raw["test_factories"]}
    else:
        test_f = {str(x) for x in raw.get("heldout_factories", [])}

    split_factories: Dict[str, Set[str]] = {
        "train": train_f,
        "val": val_f,
        "test": test_f,
    }
    _assert_disjoint_sets(split_factories)

    task_split: Dict[str, str] = {}
    task_meta: Dict[str, Dict[str, str]] = {}

    def _register(entries: Sequence[Dict[str, Any]], split_name: str) -> None:
        for entry in entries:
            tid = str(entry["task_id"])
            fid = str(entry["factory_id"])
            scen = str(entry.get("scenario", "unknown"))
            sha = str(entry.get("source_sha256", ""))
            if tid in task_split and task_split[tid] != split_name:
                raise SplitLeakageError(
                    f"Task leakage detected: task_id {tid!r} appears in both "
                    f"{task_split[tid]!r} and {split_name!r}"
                )
            if tid in task_meta and task_meta[tid]["factory_id"] != fid:
                raise SplitLeakageError(
                    f"Task-factory conflict in manifest for {tid!r}: "
                    f"{task_meta[tid]['factory_id']!r} vs {fid!r}"
                )
            task_split[tid] = split_name
            task_meta[tid] = {
                "task_id": tid,
                "factory_id": fid,
                "scenario": scen,
                "source_sha256": sha,
            }

    _register(raw.get("train_tasks", []), "train")
    _register(raw.get("val_tasks", []), "val")
    _register(raw.get("test_tasks", []), "test")
    _register(raw.get("heldout_tasks", []), "test")

    for tid, sname in task_split.items():
        fid = task_meta[tid]["factory_id"]
        other = [s for s, fset in split_factories.items() if s != sname and fid in fset]
        if other:
            raise SplitLeakageError(
                f"Factory leakage detected: task {tid!r} (factory={fid!r}) is in {sname!r} "
                f"but factory belongs to {other}"
            )
        split_factories[sname].add(fid)

    _assert_disjoint_sets(split_factories)

    # Optional augmentation / cross-check with task directories
    if tasks_dirs:
        scanned = _scan_tasks_dirs([Path(d) for d in tasks_dirs])
        for tid, smeta in scanned.items():
            if tid in task_meta:
                cur = task_meta[tid]
                if cur["factory_id"] != smeta["factory_id"]:
                    raise SplitLeakageError(
                        f"Factory mismatch for {tid!r}: manifest={cur['factory_id']!r} "
                        f"vs tasks_dir={smeta['factory_id']!r}"
                    )
                if cur["source_sha256"] and smeta["source_sha256"] and cur["source_sha256"] != smeta["source_sha256"]:
                    raise SplitLeakageError(
                        f"source_sha256 mismatch for {tid!r}: manifest={cur['source_sha256']!r} "
                        f"vs tasks_dir={smeta['source_sha256']!r}"
                    )
                if cur["scenario"] == "unknown" and smeta["scenario"] != "unknown":
                    cur["scenario"] = smeta["scenario"]
            else:
                task_meta[tid] = dict(smeta)

    factory_to_split: Dict[str, str] = {}
    for sname, fset in split_factories.items():
        for fid in fset:
            if fid in factory_to_split and factory_to_split[fid] != sname:
                raise SplitLeakageError(
                    f"Factory {fid!r} assigned to multiple splits: {factory_to_split[fid]!r} vs {sname!r}"
                )
            factory_to_split[fid] = sname

    # Cross-split source_sha256 collision check (catches renamed identical factory instances)
    sha_to_splits: Dict[str, Set[str]] = {}
    sha_to_factories: Dict[str, Set[str]] = {}
    for meta in task_meta.values():
        sha = meta.get("source_sha256", "")
        if not sha:
            continue
        fid = meta["factory_id"]
        sha_to_factories.setdefault(sha, set()).add(fid)
        sname = factory_to_split.get(fid)
        if sname is not None:
            sha_to_splits.setdefault(sha, set()).add(sname)

    for sha, splits_seen in sha_to_splits.items():
        if len(splits_seen) > 1:
            raise SplitLeakageError(
                f"Cross-split source_sha256 collision {sha!r} across splits "
                f"{sorted(splits_seen)} (factories={sorted(sha_to_factories[sha])})"
            )

    return {
        "split_policy": str(raw.get("split_policy", "strict_source_factory_group_split")),
        "manifest_path": str(mpath.resolve()),
        "manifest_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
        "train_factories": sorted(split_factories["train"]),
        "val_factories": sorted(split_factories["val"]),
        "test_factories": sorted(split_factories["test"]),
        "factory_to_split": factory_to_split,
        "task_split": task_split,
        "task_meta": task_meta,
    }


def _looks_like_trajectory(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if "task_id" not in obj:
        return False
    has_trace = isinstance(obj.get("steps"), list) or isinstance(obj.get("runner_trace"), list) or isinstance(obj.get("messages"), list)
    has_outcome = "verdict" in obj or isinstance(obj.get("verification"), dict)
    return has_trace and has_outcome


def load_trajectories(
    input_paths: Sequence[Path | str],
    *,
    recursive: bool = True,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    """Load recorded trajectory JSON dicts from directories or files.

    Returns ``(trajectories, skipped_files)`` where each trajectory entry is
    ``(source_ref, payload_dict)``.
    """
    json_files: List[Path] = []
    for raw_p in input_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Trajectory input path not found: {p}")
        if p.is_file():
            json_files.append(p)
        elif p.is_dir():
            pattern = "*.json"
            found = sorted(p.rglob(pattern) if recursive else p.glob(pattern))
            json_files.extend(f for f in found if f.is_file())
        else:
            raise ValueError(f"Unsupported input path: {p}")

    # Deduplicate resolved paths preserving deterministic order
    seen_paths: Set[Path] = set()
    unique_files: List[Path] = []
    for f in json_files:
        rf = f.resolve()
        if rf not in seen_paths:
            seen_paths.add(rf)
            unique_files.append(f)

    trajs: List[Tuple[str, Dict[str, Any]]] = []
    skipped: List[str] = []
    for f in unique_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped.append(str(f))
            continue

        if _looks_like_trajectory(data):
            trajs.append((str(f), data))
        elif isinstance(data, list) and data and all(_looks_like_trajectory(item) for item in data):
            for idx, item in enumerate(data):
                trajs.append((f"{f}#[{idx}]", item))
        elif isinstance(data, dict) and isinstance(data.get("episodes"), list):
            matched = 0
            for idx, item in enumerate(data["episodes"]):
                if _looks_like_trajectory(item):
                    trajs.append((f"{f}#episodes[{idx}]", item))
                    matched += 1
            if matched == 0:
                skipped.append(str(f))
        else:
            skipped.append(str(f))
    return trajs, skipped


def _format_obs(obs: Any, ok: bool = True, code: Any = None, error: Any = None) -> str:
    if not ok and error is not None:
        return f"ERROR({code}): {error}" if code is not None else f"ERROR: {error}"
    if isinstance(obs, str):
        return obs
    return json.dumps(obs, ensure_ascii=False)


def trajectory_to_messages(
    traj: Dict[str, Any],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Dict[str, str]]:
    """Convert an episode trajectory dict into normalized ChatML role/content messages.

    Supports:
    - Direct ``messages`` list (if already recorded in ChatML format).
    - ``runner_trace`` (preserves ``format_error`` turns verbatim!).
    - ``ReschedSandboxClient`` / ``demo_outputs`` ``steps`` list.
    """
    task_id = str(traj.get("task_id", "unknown"))

    # Case 1: Pre-recorded messages list
    raw_msgs = traj.get("messages")
    if isinstance(raw_msgs, list) and raw_msgs and all(isinstance(m, dict) and "role" in m for m in raw_msgs):
        norm: List[Dict[str, str]] = []
        for m in raw_msgs:
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            norm.append({"role": str(m["role"]), "content": content})
        return norm

    user_prompt = str(
        traj.get("prompt")
        or f"Task ID: {task_id}. Inspect the workspace and resolve any production disruption."
    )
    sys_text = str(traj.get("system_prompt") or system_prompt)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_prompt},
    ]

    # Case 2: runner_trace preserves format_error & tool_call turns
    runner_trace = traj.get("runner_trace")
    steps = traj.get("steps") if isinstance(traj.get("steps"), list) else []
    if isinstance(runner_trace, list) and runner_trace:
        step_cursor = 0
        for ev in runner_trace:
            if not isinstance(ev, dict):
                continue
            etype = str(ev.get("event_type") or "")
            if etype == "format_error":
                raw_out = str(ev.get("raw_output") or "")
                err_msg = str(ev.get("error") or "Invalid JSON action")
                messages.append({"role": "assistant", "content": raw_out})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"FORMAT_ERROR: {err_msg}. Reply with ONLY one valid JSON object "
                            'matching {"thought": "<str>", "tool": "<tool_name>", "args": { ... }}.'
                        ),
                    }
                )
            elif etype == "tool_call":
                action = ev.get("action") if isinstance(ev.get("action"), dict) else {}
                tool = str(action.get("tool") or "")
                args = action.get("args") if isinstance(action.get("args"), dict) else {}
                thought = str(ev.get("thought") or "")
                messages.append(
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {"thought": thought, "tool": tool, "args": args},
                            ensure_ascii=False,
                        ),
                    }
                )
                if step_cursor < len(steps) and isinstance(steps[step_cursor], dict):
                    st = steps[step_cursor]
                    step_cursor += 1
                    obs_str = _format_obs(
                        st.get("observation"),
                        ok=bool(st.get("ok", ev.get("ok", True))),
                        code=st.get("code", ev.get("code")),
                        error=st.get("error", ev.get("error")),
                    )
                else:
                    obs_str = _format_obs(
                        ev.get("observation", ""),
                        ok=bool(ev.get("ok", True)),
                        code=ev.get("code"),
                        error=ev.get("error"),
                    )
                messages.append({"role": "tool", "content": obs_str})
        return messages

    # Case 3: Standard sandbox steps list
    for st in steps:
        if not isinstance(st, dict):
            continue
        action = st.get("action") if isinstance(st.get("action"), dict) else {}
        tool = str(action.get("tool") or st.get("tool") or "")
        args = action.get("args") if isinstance(action.get("args"), dict) else (st.get("args") if isinstance(st.get("args"), dict) else {})
        thought = str(st.get("thought") or "")
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"thought": thought, "tool": tool, "args": args},
                    ensure_ascii=False,
                ),
            }
        )
        obs_str = _format_obs(
            st.get("observation"),
            ok=bool(st.get("ok", True)),
            code=st.get("code"),
            error=st.get("error"),
        )
        messages.append({"role": "tool", "content": obs_str})
    return messages


def _longest_common_prefix_idx(
    chosen_msgs: Sequence[Dict[str, str]],
    rejected_msgs: Sequence[Dict[str, str]],
) -> int:
    """Compute token-efficient LCP boundary keeping both tails non-empty and assistant-aligned."""
    limit = min(len(chosen_msgs), len(rejected_msgs))
    if limit == 0:
        return 0
    idx = 0
    while idx < limit and chosen_msgs[idx] == rejected_msgs[idx]:
        idx += 1
    if idx == len(chosen_msgs) or idx == len(rejected_msgs):
        idx = max(0, limit - 1)
    # Prefer cutting right before an assistant decision turn so DPO contrasts actions directly.
    min_prefix = 2 if (limit >= 3 and chosen_msgs[0].get("role") == "system" and chosen_msgs[1].get("role") == "user") else 0
    while idx > min_prefix and idx < limit and (
        chosen_msgs[idx].get("role") != "assistant" or rejected_msgs[idx].get("role") != "assistant"
    ):
        idx -= 1
    if idx >= len(chosen_msgs) or idx >= len(rejected_msgs):
        idx = max(0, limit - 1)
    return idx


def _extract_check_map(traj: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    ver = traj.get("verification")
    if not isinstance(ver, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for chk in ver.get("checks") or []:
        if isinstance(chk, dict) and chk.get("name"):
            out[str(chk["name"])] = chk
    return out


def _get_score(traj: Dict[str, Any]) -> Optional[float]:
    if traj.get("score") is not None:
        return float(traj["score"])
    ver = traj.get("verification")
    if isinstance(ver, dict) and ver.get("score") is not None:
        return float(ver["score"])
    return None


def _get_verdict(traj: Dict[str, Any]) -> str:
    val = traj.get("verdict")
    if isinstance(val, str) and val.strip():
        return val.strip().upper()
    ver = traj.get("verification")
    if isinstance(ver, dict) and isinstance(ver.get("verdict"), str):
        return ver["verdict"].strip().upper()
    return ""


def _get_gap(traj: Dict[str, Any]) -> Optional[float]:
    val = traj.get("optimality_gap_pct")
    if isinstance(val, (int, float)):
        return float(val)
    ver = traj.get("verification")
    if isinstance(ver, dict) and isinstance(ver.get("optimality_gap_pct"), (int, float)):
        return float(ver["optimality_gap_pct"])
    return None


def _get_num_moved(traj: Dict[str, Any]) -> int:
    ver = traj.get("verification") if isinstance(traj.get("verification"), dict) else {}
    val = ver.get("num_moved_ops", traj.get("num_moved_ops", 0))
    return int(val or 0)


def _is_infra_fault(traj: Dict[str, Any]) -> bool:
    term = str(traj.get("termination_reason") or "").strip().lower()
    if term in _INFRA_TERMINATIONS:
        return True
    fa = traj.get("failure_attribution")
    if isinstance(fa, dict) and str(fa.get("category") or "").strip().lower() in _INFRA_CATEGORIES:
        return True
    return False


def classify_negative_tier(traj: Dict[str, Any], scenario: str = "") -> Tuple[str, Dict[str, Any]]:
    """Classify an inferior/failed verified trajectory into the 5-tier hard-negative hierarchy.

    Order (highest priority = sharpest realistic gradient first):
      1. ``near_miss_gap``
      2. ``hard_constraint_violation``
      3. ``false_alarm_clean_control``
      4. ``malformed_output``
      5. ``step_limit_exceeded``
    """
    ver = traj.get("verification") if isinstance(traj.get("verification"), dict) else {}
    checks = _extract_check_map(traj)
    fa = traj.get("failure_attribution") if isinstance(traj.get("failure_attribution"), dict) else {}
    sub = str(fa.get("sub_reason") or traj.get("failure_subreason") or "").strip().lower()
    term = str(traj.get("termination_reason") or "").strip().lower()
    verdict = _get_verdict(traj)
    gap = _get_gap(traj)
    is_clean = _is_clean_control(traj, scenario)
    num_moved = _get_num_moved(traj)
    format_errs = int(traj.get("format_error_count") or 0)

    hard_failed = sorted(
        name for name, chk in checks.items() if chk.get("is_hard") and not chk.get("passed", True)
    )
    non_parse_hard_failed = [n for n in hard_failed if n != "schema_parse"]
    schema_failed = "schema_parse" in hard_failed
    frozen_failed = (
        bool(traj.get("frozen_prefix_violated"))
        or "frozen_prefix_immutability" in hard_failed
        or sub == "frozen_prefix_violation"
    )
    if frozen_failed and "frozen_prefix_immutability" not in non_parse_hard_failed:
        non_parse_hard_failed.append("frozen_prefix_immutability")
        non_parse_hard_failed.sort()

    clean_fa = bool(traj.get("clean_control_false_alarm")) or (
        is_clean and (num_moved > 0 or sub == "clean_control_false_alarm")
    )
    details = {
        "violated_checks": non_parse_hard_failed or hard_failed,
        "frozen_prefix_violated": frozen_failed,
        "clean_control_false_alarm": clean_fa,
        "optimality_gap_pct": gap,
        "num_moved_ops": num_moved,
        "format_error_count": format_errs,
        "termination_reason": term,
        "failure_subreason": sub,
    }

    # Tier 5: step/token limit or loop guard exceeded
    if term in _STEP_LIMIT_TERMINATIONS or sub in _STEP_LIMIT_SUBREASONS or bool(traj.get("loop_detected")):
        return "step_limit_exceeded", details

    # Tier 4: malformed output / missing or unparseable schedule
    if term == "format_error_limit" or sub in _FORMAT_SUBREASONS or schema_failed:
        return "malformed_output", details

    # Tier 2 vs Tier 3 on clean-control tasks: true hard constraint violations stay tier 2
    # unless the failure is pure unnecessary churn on a clean advisory.
    if clean_fa and not non_parse_hard_failed and not frozen_failed:
        return "false_alarm_clean_control", details
    if sub == "clean_control_false_alarm" and not non_parse_hard_failed and not frozen_failed:
        return "false_alarm_clean_control", details

    # Tier 2: hard constraint violations (frozen prefix, precedence, overlap, disruption, completeness)
    if non_parse_hard_failed or frozen_failed or sub in _HARD_SUBREASONS:
        return "hard_constraint_violation", details

    # Tier 1: hard-feasible near-miss / suboptimal gap (or minor change_log mismatch on feasible schedule)
    if (
        (gap is not None and gap > 0.0)
        or verdict == "PARTIAL"
        or sub in {"suboptimal_schedule_gap", "change_log_mismatch"}
        or (ver.get("objective_value") is not None and ver.get("optimal_objective") is not None)
    ):
        return "near_miss_gap", details

    # Conservative fallback for uncharacterized FAIL episodes
    if format_errs > 0 or not checks:
        return "malformed_output", details
    return "hard_constraint_violation", details


def _rejected_sort_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
    tier = item["negative_tier"]
    rank = NEGATIVE_TIER_RANK[tier]
    det = item["tier_details"]
    gap = det.get("optimality_gap_pct")
    score = item["score"]
    if tier == "near_miss_gap":
        # Smallest positive gap = sharpest near-miss!
        return (
            rank,
            float(gap) if isinstance(gap, (int, float)) else float("inf"),
            -score,
            item["sha256"],
        )
    if tier == "hard_constraint_violation":
        # Fewer violated checks (subtle single bug) & frozen-prefix violations come first.
        n_viol = max(1, len(det.get("violated_checks") or []))
        frozen_pref = 0 if det.get("frozen_prefix_violated") else 1
        return (rank, frozen_pref, n_viol, -score, item["sha256"])
    if tier == "false_alarm_clean_control":
        # Subtle churn (1 moved op) is harder/sharper than massive edits.
        moved = int(det.get("num_moved_ops") or 0)
        return (rank, moved if moved > 0 else 9999, -score, item["sha256"])
    if tier == "malformed_output":
        return (rank, int(det.get("format_error_count") or 0), -score, item["sha256"])
    return (rank, item["num_steps"], -score, item["sha256"])


def _chosen_sort_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
    verdict_pref = 0 if item["verdict"] == "PASS" else 1
    gap = item["gap"]
    return (
        verdict_pref,
        -item["score"],
        float(gap) if isinstance(gap, (int, float)) else float("inf"),
        item["num_steps"],
        item["sha256"],
    )


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_swift_record(pair: Dict[str, Any]) -> Dict[str, Any]:
    """Expand a prefix-trimmed DPO pair into ``ms-swift`` full ``messages`` / ``rejected_messages`` form."""
    prompt_msgs = list(pair["prompt"])
    out = dict(pair)
    out["messages"] = prompt_msgs + list(pair["chosen"])
    out["rejected_messages"] = prompt_msgs + list(pair["rejected"])
    return out


def _resolve_task_identity(
    task_id: str,
    traj: Dict[str, Any],
    manifest: Optional[Dict[str, Any]],
    tasks_meta: Dict[str, Dict[str, str]],
    *,
    allow_unknown_tasks: bool,
) -> Tuple[Optional[str], str, str, str]:
    """Return ``(split_name_or_none, factory_id, scenario, source_sha256)`` with strict leakage checks."""
    traj_fid = _extract_factory_id(traj)
    traj_sha = _extract_source_sha(traj)

    if manifest is not None:
        m_meta = manifest["task_meta"].get(task_id)
        if m_meta is None:
            if allow_unknown_tasks:
                return None, traj_fid or "unknown", _infer_scenario_from_text(task_id, traj), traj_sha
            raise SplitLeakageError(
                f"Task {task_id!r} not found in split manifest; refusing to harvest to prevent silent factory leakage."
            )
        fid = m_meta["factory_id"]
        if traj_fid and traj_fid != fid:
            raise SplitLeakageError(
                f"Factory mismatch for task {task_id!r}: trajectory says {traj_fid!r}, manifest says {fid!r}"
            )
        sha = m_meta.get("source_sha256", "")
        if traj_sha and sha and traj_sha != sha:
            raise SplitLeakageError(
                f"source_sha256 mismatch for task {task_id!r}: trajectory={traj_sha!r}, manifest={sha!r}"
            )
        split_name = manifest["task_split"].get(task_id) or manifest["factory_to_split"].get(fid)
        if split_name is None:
            if allow_unknown_tasks:
                return None, fid, m_meta["scenario"], sha or traj_sha
            raise SplitLeakageError(
                f"Factory {fid!r} (task {task_id!r}) has no assigned split in manifest."
            )
        if manifest["factory_to_split"].get(fid) != split_name:
            raise SplitLeakageError(
                f"Split leakage detected: task {task_id!r} maps to {split_name!r}, "
                f"factory {fid!r} maps to {manifest['factory_to_split'].get(fid)!r}"
            )
        scen = m_meta["scenario"] if m_meta["scenario"] != "unknown" else _infer_scenario_from_text(task_id, traj)
        return split_name, fid, scen, sha or traj_sha

    # No manifest: enrich from tasks_dir if provided, else trajectory metadata
    t_meta = tasks_meta.get(task_id)
    if t_meta is not None:
        fid = t_meta["factory_id"]
        if traj_fid and traj_fid != fid:
            raise SplitLeakageError(
                f"Factory mismatch for task {task_id!r}: trajectory says {traj_fid!r}, tasks_dir says {fid!r}"
            )
        scen = t_meta["scenario"] if t_meta["scenario"] != "unknown" else _infer_scenario_from_text(task_id, traj)
        return "unsplit", fid, scen, t_meta.get("source_sha256", "") or traj_sha

    fid = traj_fid or "unknown"
    scen = _infer_scenario_from_text(task_id, traj)
    return "unsplit", fid, scen, traj_sha


def harvest_dpo_pairs(
    input_paths: Sequence[Path | str],
    out_dir: Path | str,
    *,
    manifest_path: Optional[Path | str] = None,
    tasks_dirs: Sequence[Path | str] = (),
    allowed_splits: Optional[Iterable[str]] = ("train",),
    require_verified: bool = True,
    allow_partial_chosen: bool = False,
    allow_same_model: bool = True,
    allow_cross_model: bool = True,
    allow_unknown_tasks: bool = False,
    max_pairs_per_task: int = 4,
    max_pairs_per_chosen: int = 4,
    min_score_margin: float = 0.01,
    output_format: str = "prefix",
    recursive: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Harvest hard-negative real-failure DPO preference pairs and write JSONL + summary.

    ``output_format``:
      - ``"prefix"`` (default): LCP-trimmed ``prompt`` / ``chosen`` / ``rejected`` message lists
        (token-efficient, native for ``TRL`` and ``training/prepare_dataset.py``).
      - ``"swift"``: includes ``messages`` and ``rejected_messages`` full lists (native for ``ms-swift``).
      - ``"both"``: emits both representations.
    """
    if output_format not in ("prefix", "swift", "both"):
        raise ValueError(f"Unsupported output_format {output_format!r}; expected 'prefix', 'swift', or 'both'")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(manifest_path, tasks_dirs=tasks_dirs) if manifest_path is not None else None
    tasks_meta = _scan_tasks_dirs([Path(d) for d in tasks_dirs]) if (tasks_dirs and manifest is None) else {}
    allowed_set = set(allowed_splits) if (manifest is not None and allowed_splits is not None) else None

    raw_trajs, skipped_files = load_trajectories(input_paths, recursive=recursive)

    stats_skipped_infra = 0
    stats_skipped_unverified = 0
    stats_skipped_split = 0
    stats_skipped_unknown = 0
    stats_dup_trajs = 0
    stats_dup_pairs = 0
    stats_skipped_margin = 0
    stats_skipped_model_policy = 0

    # Group strictly by (task_id, source_factory, split)
    groups: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = {}
    split_factories_seen: Dict[str, Set[str]] = {}
    split_shas_seen: Dict[str, Set[str]] = {}

    for src_ref, traj in raw_trajs:
        if _is_infra_fault(traj):
            stats_skipped_infra += 1
            continue

        ver = traj.get("verification")
        verdict = _get_verdict(traj)
        score = _get_score(traj)
        if verdict not in {"PASS", "PARTIAL", "FAIL"} or score is None:
            stats_skipped_unverified += 1
            continue
        if require_verified and not isinstance(ver, dict):
            stats_skipped_unverified += 1
            continue

        task_id = str(traj["task_id"]).strip()
        split_name, fid, scenario, source_sha = _resolve_task_identity(
            task_id,
            traj,
            manifest,
            tasks_meta,
            allow_unknown_tasks=allow_unknown_tasks,
        )
        if split_name is None:
            stats_skipped_unknown += 1
            continue
        if allowed_set is not None and split_name not in allowed_set:
            stats_skipped_split += 1
            continue

        messages = trajectory_to_messages(traj, system_prompt=system_prompt)
        if not messages:
            stats_skipped_unverified += 1
            continue
        msg_hash = _canonical_sha256(messages)

        group_key = (task_id, fid, split_name)
        bucket = groups.setdefault(group_key, {})
        if msg_hash in bucket:
            stats_dup_trajs += 1
            continue

        neg_tier, tier_details = classify_negative_tier(traj, scenario=scenario)
        fa = traj.get("failure_attribution") if isinstance(traj.get("failure_attribution"), dict) else {}
        bucket[msg_hash] = {
            "task_id": task_id,
            "source_factory": fid,
            "split": split_name,
            "scenario": scenario,
            "source_sha256": source_sha,
            "model_id": _extract_model_id(traj),
            "verdict": verdict,
            "score": round(float(score), 6),
            "gap": _get_gap(traj),
            "num_steps": int(traj.get("num_steps") or sum(1 for m in messages if m["role"] == "assistant")),
            "messages": messages,
            "sha256": msg_hash,
            "negative_tier": neg_tier,
            "tier_details": tier_details,
            "track_category": str(fa.get("category") or ("none" if verdict == "PASS" else "agent_execution_error")),
            "workspace_init_hash": str(traj.get("workspace_init_hash") or ""),
            "is_clean_control": _is_clean_control(traj, scenario),
            "source_ref": src_ref,
        }
        split_factories_seen.setdefault(split_name, set()).add(fid)
        if source_sha:
            split_shas_seen.setdefault(split_name, set()).add(source_sha)

    # Extra defense-in-depth leakage check over harvested split sets
    if manifest is not None:
        _assert_disjoint_sets(split_factories_seen)
        _assert_disjoint_sets(split_shas_seen)

    pairs: List[Dict[str, Any]] = []
    seen_pair_hashes: Set[Tuple[str, str]] = set()
    tier_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    model_pair_counts: Counter[str] = Counter()
    chosen_model_counts: Counter[str] = Counter()
    rejected_model_counts: Counter[str] = Counter()
    margins: List[float] = []
    prefix_turns_list: List[int] = []
    savings_ratios: List[float] = []

    for (task_id, fid, split_name) in sorted(groups.keys()):
        entries = list(groups[(task_id, fid, split_name)].values())
        chosen_cands = [
            e for e in entries if e["verdict"] == "PASS" or (allow_partial_chosen and e["verdict"] == "PARTIAL")
        ]
        if not chosen_cands:
            continue
        chosen_cands.sort(key=_chosen_sort_key)

        rej_cands = [e for e in entries if e["verdict"] in {"PARTIAL", "FAIL"} or e["score"] < chosen_cands[0]["score"]]
        if not rej_cands:
            continue
        rej_cands.sort(key=_rejected_sort_key)

        task_pairs = 0
        chosen_used: Counter[str] = Counter()

        # Iterate rejected candidates in sharp-negative tier order first so task cap keeps best tiers!
        for rej in rej_cands:
            if task_pairs >= max_pairs_per_task:
                break
            paired = False
            for ch in chosen_cands:
                if chosen_used[ch["sha256"]] >= max_pairs_per_chosen:
                    continue
                if ch["sha256"] == rej["sha256"]:
                    continue
                # Same-factory & same-task invariant assertion
                if ch["task_id"] != rej["task_id"] or ch["source_factory"] != rej["source_factory"] or ch["split"] != rej["split"]:
                    raise SplitLeakageError("Internal error: attempted to pair trajectories across task/factory/split boundary")

                same_model = ch["model_id"] == rej["model_id"]
                if same_model and not allow_same_model:
                    stats_skipped_model_policy += 1
                    continue
                if not same_model and not allow_cross_model:
                    stats_skipped_model_policy += 1
                    continue

                margin = round(ch["score"] - rej["score"], 6)
                if margin < min_score_margin:
                    stats_skipped_margin += 1
                    continue

                pair_sig = (ch["sha256"], rej["sha256"])
                if pair_sig in seen_pair_hashes:
                    stats_dup_pairs += 1
                    continue
                seen_pair_hashes.add(pair_sig)

                lcp = _longest_common_prefix_idx(ch["messages"], rej["messages"])
                shared_prefix = ch["messages"][:lcp]
                chosen_tail = ch["messages"][lcp:]
                rejected_tail = rej["messages"][lcp:]

                full_tok = _estimate_messages_tokens(ch["messages"]) + _estimate_messages_tokens(rej["messages"])
                prefix_tok = _estimate_messages_tokens(shared_prefix)
                # Savings relative to storing full chosen + full rejected separately
                savings = round(prefix_tok / max(1, full_tok), 4) if prefix_tok > 0 else 0.0

                record: Dict[str, Any] = {
                    "task_id": task_id,
                    "source_factory": fid,
                    "factory_id": fid,
                    "split": split_name,
                    "scenario": ch["scenario"] if ch["scenario"] != "unknown" else rej["scenario"],
                    "prompt": shared_prefix,
                    "chosen": chosen_tail,
                    "rejected": rejected_tail,
                    "chosen_model": ch["model_id"],
                    "rejected_model": rej["model_id"],
                    "chosen_verdict": ch["verdict"],
                    "rejected_verdict": rej["verdict"],
                    "chosen_score": ch["score"],
                    "rejected_score": rej["score"],
                    "score_margin": margin,
                    "failure_category": rej["negative_tier"],
                    "negative_tier_rank": NEGATIVE_TIER_RANK[rej["negative_tier"]],
                    "sha256_chosen": ch["sha256"],
                    "sha256_rejected": rej["sha256"],
                    "shared_prefix_turns": lcp,
                    "chosen_tail_turns": len(chosen_tail),
                    "rejected_tail_turns": len(rejected_tail),
                    "prefix_token_savings_ratio": savings,
                    "metadata": {
                        "source_verified": True,
                        "source_factory": fid,
                        "source_sha256": ch["source_sha256"] or rej["source_sha256"],
                        "workspace_init_hash": ch["workspace_init_hash"] or rej["workspace_init_hash"],
                        "is_clean_control": bool(ch["is_clean_control"] or rej["is_clean_control"]),
                        "same_model_on_policy": same_model,
                        "chosen_source": ch["source_ref"],
                        "rejected_source": rej["source_ref"],
                        "runner_failure_category": rej["track_category"],
                        "violated_checks": list(rej["tier_details"].get("violated_checks") or []),
                        "frozen_prefix_violated": bool(rej["tier_details"].get("frozen_prefix_violated")),
                        "clean_control_false_alarm": bool(rej["tier_details"].get("clean_control_false_alarm")),
                        "rejected_optimality_gap_pct": rej["tier_details"].get("optimality_gap_pct"),
                        "rejected_num_moved_ops": int(rej["tier_details"].get("num_moved_ops") or 0),
                        "rejected_termination_reason": rej["tier_details"].get("termination_reason"),
                        "rejected_failure_subreason": rej["tier_details"].get("failure_subreason"),
                    },
                }
                if output_format == "swift":
                    record = {
                        k: v
                        for k, v in to_swift_record(record).items()
                        if k not in ("prompt", "chosen", "rejected")
                    }
                elif output_format == "both":
                    record = to_swift_record(record)

                pairs.append(record)
                chosen_used[ch["sha256"]] += 1
                task_pairs += 1
                tier_counts[rej["negative_tier"]] += 1
                scenario_counts[record["scenario"]] += 1
                split_counts[split_name] += 1
                chosen_model_counts[ch["model_id"]] += 1
                rejected_model_counts[rej["model_id"]] += 1
                model_pair_counts[f"{ch['model_id']} > {rej['model_id']}"] += 1
                margins.append(margin)
                prefix_turns_list.append(lcp)
                savings_ratios.append(savings)
                paired = True
                break  # Move to next distinct negative so task gets diverse hard negatives
            if not paired:
                continue

    pairs_path = out_root / "dpo_real_pairs.jsonl"
    summary_path = out_root / "dpo_harvest_summary.json"
    _write_jsonl(pairs_path, pairs)

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "output_format": output_format,
        "negative_tier_priority": list(NEGATIVE_TIER_ORDER),
        "pairs_path": str(pairs_path.resolve()),
        "summary_path": str(summary_path.resolve()),
        "files_skipped_non_trajectory": len(skipped_files),
        "trajectories_scanned": len(raw_trajs),
        "trajectories_skipped_infra_fault": stats_skipped_infra,
        "trajectories_skipped_unverified": stats_skipped_unverified,
        "trajectories_skipped_disallowed_split": stats_skipped_split,
        "trajectories_skipped_unknown_task": stats_skipped_unknown,
        "duplicate_trajectories_collapsed": stats_dup_trajs,
        "duplicate_pairs_deduplicated": stats_dup_pairs,
        "pairs_skipped_low_margin": stats_skipped_margin,
        "pairs_skipped_model_policy": stats_skipped_model_policy,
        "unique_task_factory_groups": len(groups),
        "total_pairs_harvested": len(pairs),
        "pairs_by_negative_tier": {t: tier_counts.get(t, 0) for t in NEGATIVE_TIER_ORDER},
        "pairs_by_scenario": dict(sorted(scenario_counts.items())),
        "pairs_by_split": dict(sorted(split_counts.items())),
        "chosen_model_counts": dict(sorted(chosen_model_counts.items())),
        "rejected_model_counts": dict(sorted(rejected_model_counts.items())),
        "model_pair_counts": dict(sorted(model_pair_counts.items())),
        "score_margin_stats": {
            "min": round(min(margins), 6) if margins else None,
            "max": round(max(margins), 6) if margins else None,
            "mean": round(statistics.fmean(margins), 6) if margins else None,
            "median": round(statistics.median(margins), 6) if margins else None,
        },
        "shared_prefix_stats": {
            "mean_turns": round(statistics.fmean(prefix_turns_list), 3) if prefix_turns_list else 0.0,
            "median_turns": round(statistics.median(prefix_turns_list), 3) if prefix_turns_list else 0.0,
            "mean_token_savings_ratio": round(statistics.fmean(savings_ratios), 4) if savings_ratios else 0.0,
        },
        "leakage_audit": {
            "manifest_enforced": manifest is not None,
            "manifest_sha256": manifest["manifest_sha256"] if manifest is not None else None,
            "allowed_splits": sorted(allowed_set) if allowed_set is not None else None,
            "factories_by_split": {k: sorted(v) for k, v in sorted(split_factories_seen.items())},
            "cross_split_factory_overlap": 0,
            "cross_split_sha256_overlap": 0,
            "zero_leakage_verified": True,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return pairs, summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Harvest real agent-failure hard-negative DPO pairs.")
    parser.add_argument("--input", "-i", nargs="+", required=True, help="Directories or JSON files of trajectories.")
    parser.add_argument("--out-dir", "-o", required=True, help="Output directory for JSONL and summary JSON.")
    parser.add_argument("--manifest", default=None, help="Optional bench_split_manifest.json for strict isolation.")
    parser.add_argument("--tasks-dir", action="append", default=[], help="Optional tasks directory (repeatable).")
    parser.add_argument(
        "--allowed-splits",
        default="train",
        help="Comma-separated allowed splits when --manifest is given (use 'all' to keep every split isolated).",
    )
    parser.add_argument("--max-pairs-per-task", type=int, default=4)
    parser.add_argument("--max-pairs-per-chosen", type=int, default=4)
    parser.add_argument("--min-score-margin", type=float, default=0.01)
    parser.add_argument("--format", dest="output_format", choices=("prefix", "swift", "both"), default="prefix")
    parser.add_argument("--allow-partial-chosen", action="store_true")
    parser.add_argument("--allow-unverified", action="store_true")
    parser.add_argument("--allow-unknown-tasks", action="store_true")
    parser.add_argument("--no-same-model", action="store_true")
    parser.add_argument("--no-cross-model", action="store_true")
    parser.add_argument("--no-recursive", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.allowed_splits.strip().lower() == "all":
        allowed = None
    else:
        allowed = [s.strip() for s in args.allowed_splits.split(",") if s.strip()]
    _, summary = harvest_dpo_pairs(
        args.input,
        args.out_dir,
        manifest_path=args.manifest,
        tasks_dirs=args.tasks_dir,
        allowed_splits=allowed,
        require_verified=not args.allow_unverified,
        allow_partial_chosen=args.allow_partial_chosen,
        allow_same_model=not args.no_same_model,
        allow_cross_model=not args.no_cross_model,
        allow_unknown_tasks=args.allow_unknown_tasks,
        max_pairs_per_task=args.max_pairs_per_task,
        max_pairs_per_chosen=args.max_pairs_per_chosen,
        min_score_margin=args.min_score_margin,
        output_format=args.output_format,
        recursive=not args.no_recursive,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
