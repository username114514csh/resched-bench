"""Standalone stdlib dataset preparation & leakage-audit CLI for ReschedBench.

Reads:
  - ``sft_dataset.jsonl`` (one or more files)
  - ``dpo_pairs.jsonl`` (one or more files)
  - ``bench_split_manifest.json`` (strict source-factory group split)
  - optional ``--tasks-dir`` (e.g. ``tasks/`` or ``tasks_v03/`` containing
    ``*/private_eval/task_spec.json``)

Enforces strict source-factory & source-SHA-256 split isolation:
  - ``train_factories.isdisjoint(val_factories)``
  - ``train_factories.isdisjoint(test_factories)``
  - ``val_factories.isdisjoint(test_factories)``
  - Zero cross-split ``source_sha256`` collisions
  - Zero task-to-factory mismatch against manifest or ``tasks_dir``

Exports ready-to-train JSONL files for:
  - ``ms-swift`` (native multi-turn ChatML SFT & ``messages``/``rejected_messages`` DPO)
  - ``LLaMA-Factory`` (OpenAI-style ``messages`` SFT + ShareGPT prefix/tail DPO + ``dataset_info.json``)
  - ``TRL`` (conversational ``messages`` SFT + LCP-trimmed ``prompt``/``chosen``/``rejected`` DPO)

Writes ``dataset_stats.json`` and ``split_audit_manifest.json``.
Zero third-party dependencies (100% Python stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous export-manufacturing production rescheduling agent. "
    "Inspect the workspace files, preserve all frozen operations (start < t_disrupt), "
    "resolve any conflicts (or keep baseline untouched if clean), write revised_schedule.csv "
    "and change_log.json, verify schema, and call finish."
)

SPLITS: Tuple[str, ...] = ("train", "val", "test")
_SHAREGPT_ROLE_MAP = {
    "system": "system",
    "user": "human",
    "assistant": "gpt",
    "tool": "observation",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    utf8_len = len(text.encode("utf-8"))
    char_len = len(text)
    return max(1, int(math.ceil((char_len + utf8_len) / 6.0)))


def _estimate_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        total += _estimate_tokens(content)
    return total


def _portable_path_label(path: Path) -> str:
    """Return a portable POSIX relative path without leaking local home/user directories."""
    resolved = path.resolve()
    repo_root = Path(__file__).resolve().parent.parent
    for base in (Path.cwd().resolve(), repo_root):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.name


def _read_jsonl(paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    rows: List[Dict[str, Any]] = []
    hashes: Dict[str, str] = {}
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"JSONL input file not found: {p}")
        hashes[_portable_path_label(p)] = _sha256_file(p)
        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {p}:{lineno}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object at {p}:{lineno}, got {type(obj).__name__}")
                rows.append(obj)
    return rows, hashes


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_tasks_dir(tasks_dir: Path) -> Dict[str, Dict[str, str]]:
    """Scan ``*/private_eval/task_spec.json`` strictly read-only for factory/scenario metadata."""
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Tasks directory does not exist: {tasks_dir}")
    meta: Dict[str, Dict[str, str]] = {}
    for spec_path in sorted(tasks_dir.glob("*/private_eval/task_spec.json")):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        task_id = str(spec["task_id"])
        factory_id = str(spec["factory_id"])
        scenario = str(spec.get("disruption", {}).get("scenario", "unknown"))
        source_sha = str(spec.get("instance", {}).get("source_sha256", ""))
        if task_id in meta:
            prev = meta[task_id]
            if prev["factory_id"] != factory_id or (source_sha and prev["source_sha256"] != source_sha):
                raise ValueError(
                    f"Conflicting duplicate task_id {task_id!r} in {tasks_dir}: {prev} vs ({factory_id}, {source_sha})"
                )
        meta[task_id] = {
            "task_id": task_id,
            "factory_id": factory_id,
            "scenario": scenario,
            "source_sha256": source_sha,
        }
    return meta


def _parse_csv_set(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _load_and_validate_manifest(
    manifest_path: Path,
    tasks_dirs: Sequence[Path],
    val_factories_override: Set[str],
) -> Dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_factories: Set[str] = {str(x) for x in raw.get("train_factories", [])}
    val_factories: Set[str] = {str(x) for x in raw.get("val_factories", [])}
    has_test = "test_factories" in raw
    has_heldout = "heldout_factories" in raw
    if has_test and has_heldout:
        t_set = {str(x) for x in raw["test_factories"]}
        h_set = {str(x) for x in raw["heldout_factories"]}
        if t_set != h_set:
            raise ValueError(
                f"Manifest defines conflicting test_factories ({sorted(t_set)}) and heldout_factories ({sorted(h_set)})"
            )
        test_factories = t_set
    elif has_test:
        test_factories = {str(x) for x in raw["test_factories"]}
    else:
        test_factories = {str(x) for x in raw.get("heldout_factories", [])}

    # Combine task entries from manifest
    manifest_task_split: Dict[str, str] = {}
    task_meta: Dict[str, Dict[str, str]] = {}

    def _register_task_list(entries: Sequence[Dict[str, Any]], split_name: str) -> None:
        for entry in entries:
            tid = str(entry["task_id"])
            fid = str(entry["factory_id"])
            scen = str(entry.get("scenario", "unknown"))
            sha = str(entry.get("source_sha256", ""))
            if tid in manifest_task_split and manifest_task_split[tid] != split_name:
                raise ValueError(
                    f"Factory/task leakage detected: task_id {tid!r} assigned to both "
                    f"{manifest_task_split[tid]!r} and {split_name!r}"
                )
            manifest_task_split[tid] = split_name
            task_meta[tid] = {
                "task_id": tid,
                "factory_id": fid,
                "scenario": scen,
                "source_sha256": sha,
            }

    _register_task_list(raw.get("train_tasks", []), "train")
    _register_task_list(raw.get("val_tasks", []), "val")
    _register_task_list(raw.get("test_tasks", []), "test")
    _register_task_list(raw.get("heldout_tasks", []), "test")

    # Apply optional --val-factories override safely
    if val_factories_override:
        if val_factories and val_factories != val_factories_override:
            raise ValueError(
                f"--val-factories {sorted(val_factories_override)} conflicts with manifest "
                f"val_factories {sorted(val_factories)}"
            )
        overlap_test = val_factories_override & test_factories
        if overlap_test:
            raise ValueError(
                f"Factory leakage detected: --val-factories overlaps test/heldout_factories: {sorted(overlap_test)}"
            )
        val_factories = set(val_factories_override)
        # If carving from train_factories, reassign matching tasks to val
        train_factories -= val_factories
        for tid, meta in task_meta.items():
            if meta["factory_id"] in val_factories:
                manifest_task_split[tid] = "val"

    # First strict disjointness check over declared factory sets
    _assert_disjoint_factories(train_factories, val_factories, test_factories)

    # Also verify every manifest task's factory_id agrees with its split factory set
    factory_sets = {"train": train_factories, "val": val_factories, "test": test_factories}
    for tid, split_name in manifest_task_split.items():
        fid = task_meta[tid]["factory_id"]
        if fid not in factory_sets[split_name]:
            # Check if it leaks into another split or was simply omitted from header list
            other = [s for s, fset in factory_sets.items() if s != split_name and fid in fset]
            if other:
                raise ValueError(
                    f"Factory leakage detected: task {tid!r} (factory={fid!r}) is in {split_name}_tasks "
                    f"but factory {fid!r} belongs to {other}"
                )
            factory_sets[split_name].add(fid)

    _assert_disjoint_factories(train_factories, val_factories, test_factories)

    # Augment from optional tasks_dir(s) and check cross-consistency
    augmented_count = 0
    for tdir in tasks_dirs:
        scanned = _load_tasks_dir(tdir)
        for tid, smeta in scanned.items():
            if tid in task_meta:
                existing = task_meta[tid]
                if existing["factory_id"] != smeta["factory_id"]:
                    raise ValueError(
                        f"Factory mismatch for task {tid!r}: manifest={existing['factory_id']!r} "
                        f"vs {tdir}={smeta['factory_id']!r}"
                    )
                if existing["source_sha256"] and smeta["source_sha256"] and existing["source_sha256"] != smeta["source_sha256"]:
                    raise ValueError(
                        f"source_sha256 mismatch for task {tid!r}: manifest={existing['source_sha256']!r} "
                        f"vs {tdir}={smeta['source_sha256']!r}"
                    )
                if existing["scenario"] == "unknown" and smeta["scenario"] != "unknown":
                    existing["scenario"] = smeta["scenario"]
            else:
                task_meta[tid] = dict(smeta)
                augmented_count += 1

    # Check source_sha256 uniqueness across splits (catches renamed identical factory instances)
    sha_to_splits: Dict[str, Set[str]] = {}
    sha_to_factories: Dict[str, Set[str]] = {}
    factory_to_split: Dict[str, str] = {}
    for split_name, fset in factory_sets.items():
        for fid in fset:
            if fid in factory_to_split and factory_to_split[fid] != split_name:
                raise ValueError(
                    f"Factory leakage detected: {fid!r} in both {factory_to_split[fid]} and {split_name}"
                )
            factory_to_split[fid] = split_name

    for meta in task_meta.values():
        sha = meta.get("source_sha256", "")
        fid = meta["factory_id"]
        if not sha:
            continue
        sha_to_factories.setdefault(sha, set()).add(fid)
        split_name = factory_to_split.get(fid)
        if split_name is not None:
            sha_to_splits.setdefault(sha, set()).add(split_name)

    for sha, splits_seen in sha_to_splits.items():
        if len(splits_seen) > 1:
            raise ValueError(
                f"Factory leakage detected via identical source_sha256 {sha!r} across splits "
                f"{sorted(splits_seen)} (factories={sorted(sha_to_factories[sha])})"
            )

    return {
        "split_policy": raw.get("split_policy", "strict_source_factory_group_split"),
        "manifest_path": _portable_path_label(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "train_factories": sorted(train_factories),
        "val_factories": sorted(val_factories),
        "test_factories": sorted(test_factories),
        "factory_to_split": factory_to_split,
        "task_meta": task_meta,
        "manifest_task_split": manifest_task_split,
        "tasks_dir_augmented_count": augmented_count,
    }


def _assert_disjoint_factories(train_f: Set[str], val_f: Set[str], test_f: Set[str]) -> None:
    tv = train_f & val_f
    tt = train_f & test_f
    vt = val_f & test_f
    if tv or tt or vt:
        parts = []
        if tv:
            parts.append(f"train&val={sorted(tv)}")
        if tt:
            parts.append(f"train&test={sorted(tt)}")
        if vt:
            parts.append(f"val&test={sorted(vt)}")
        raise ValueError(f"Factory leakage detected: {', '.join(parts)}")


def _normalize_messages(messages: Sequence[Dict[str, Any]], tool_role: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for msg in messages:
        role = str(msg["role"])
        if role == "tool" and tool_role != "tool":
            role = tool_role
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        out.append({"role": role, "content": content})
    return out


def _longest_common_prefix(
    chosen_msgs: Sequence[Dict[str, str]],
    rejected_msgs: Sequence[Dict[str, str]],
) -> int:
    limit = min(len(chosen_msgs), len(rejected_msgs))
    idx = 0
    while idx < limit and chosen_msgs[idx] == rejected_msgs[idx]:
        idx += 1
    # Keep at least 1 message in each suffix if possible so DPO tails stay non-empty.
    if idx == len(chosen_msgs) or idx == len(rejected_msgs):
        idx = max(0, idx - 1)
    return idx


def _render_multiturn_transcript(messages: Sequence[Dict[str, str]]) -> str:
    """Serialize a multi-turn divergent tail losslessly for ShareGPT single-dict DPO fallback."""
    if len(messages) == 1:
        return messages[0]["content"]
    blocks = []
    for msg in messages:
        blocks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    return "\n".join(blocks)


def _to_sharegpt_messages(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for msg in messages:
        out.append(
            {
                "from": _SHAREGPT_ROLE_MAP.get(msg["role"], msg["role"]),
                "value": msg["content"],
            }
        )
    return out


def _is_clean_control(scenario: str) -> bool:
    s = scenario.strip().lower()
    return s == "clean_no_conflict" or s.startswith("clean")


def _numeric_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
        }
    return {
        "count": len(values),
        "min": round(float(min(values)), 6),
        "max": round(float(max(values)), 6),
        "mean": round(float(statistics.fmean(values)), 6),
        "median": round(float(statistics.median(values)), 6),
        "std": round(float(statistics.pstdev(values)), 6) if len(values) > 1 else 0.0,
    }


def _resolve_record_split(
    task_id: str,
    info: Dict[str, Any],
    *,
    allow_unknown_tasks: bool,
) -> Tuple[Optional[str], Dict[str, str]]:
    meta = info["task_meta"].get(task_id)
    if meta is None:
        if allow_unknown_tasks:
            return None, {"task_id": task_id, "factory_id": "unknown", "scenario": "unknown", "source_sha256": ""}
        raise ValueError(
            f"Unknown task_id {task_id!r} not present in split manifest or --tasks-dir; "
            "refusing to route to avoid silent factory leakage."
        )
    fid = meta["factory_id"]
    split_name = info["manifest_task_split"].get(task_id) or info["factory_to_split"].get(fid)
    if split_name is None:
        if allow_unknown_tasks:
            return None, meta
        raise ValueError(
            f"Factory {fid!r} (task {task_id!r}) is not assigned to train, val, or test/heldout in manifest."
        )
    # Cross-check task's declared split vs factory's split
    if info["factory_to_split"].get(fid) != split_name:
        raise ValueError(
            f"Factory leakage detected: task {task_id!r} mapped to {split_name!r}, "
            f"but factory {fid!r} maps to {info['factory_to_split'].get(fid)!r}"
        )
    return split_name, meta


def _build_full_dpo_messages(
    pair: Dict[str, Any],
    side_key: str,
    tool_role: str,
) -> List[Dict[str, str]]:
    side = pair.get(side_key)
    if not isinstance(side, list) or not side:
        raise ValueError(f"DPO pair for task {pair.get('task_id')!r} missing non-empty {side_key!r} list")
    side_norm = _normalize_messages(side, tool_role=tool_role)
    # Some exporters include full system+user in side; demo_outputs strips them and keeps prompt string.
    if side_norm[0]["role"] in ("system", "user"):
        return side_norm
    prompt_val = pair.get("prompt", "")
    if isinstance(prompt_val, list):
        prefix = _normalize_messages(prompt_val, tool_role=tool_role)
    else:
        prefix = [
            {"role": "system", "content": str(pair.get("system") or DEFAULT_SYSTEM_PROMPT)},
            {"role": "user", "content": str(prompt_val or f"Task ID: {pair['task_id']}.")},
        ]
    return prefix + side_norm


def _write_llamafactory_dataset_info(out_dir: Path) -> None:
    info: Dict[str, Any] = {}
    for split_name in SPLITS:
        info[f"reschedbench_sft_{split_name}"] = {
            "file_name": f"sft_{split_name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
                "observation_tag": "tool",
            },
        }
        info[f"reschedbench_dpo_{split_name}"] = {
            "file_name": f"dpo_{split_name}.jsonl",
            "ranking": True,
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "chosen": "chosen",
                "rejected": "rejected",
            },
        }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def prepare_dataset(
    *,
    manifest_path: Path | str,
    out_dir: Path | str,
    sft_paths: Sequence[Path | str] = (),
    dpo_paths: Sequence[Path | str] = (),
    tasks_dirs: Sequence[Path | str] = (),
    val_factories: Optional[Set[str]] = None,
    require_pass_sft: bool = True,
    dedup_sft: bool = True,
    tool_role: str = "tool",
    allow_unknown_tasks: bool = False,
) -> Dict[str, Any]:
    """Validate splits, audit data, and export ms-swift / LLaMA-Factory / TRL JSONL files."""
    if tool_role not in ("tool", "user"):
        raise ValueError(f"tool_role must be 'tool' or 'user', got {tool_role!r}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    split_info = _load_and_validate_manifest(
        Path(manifest_path),
        [Path(d) for d in tasks_dirs],
        val_factories or set(),
    )

    sft_rows, sft_hashes = _read_jsonl([Path(p) for p in sft_paths]) if sft_paths else ([], {})
    dpo_rows, dpo_hashes = _read_jsonl([Path(p) for p in dpo_paths]) if dpo_paths else ([], {})

    swift_sft: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    lf_sft: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    trl_sft: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}

    swift_dpo: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    lf_dpo: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}
    trl_dpo: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}

    sft_seen_keys: Set[str] = set()
    sft_filtered_verdict = 0
    sft_filtered_dup = 0
    sft_skipped_unknown = 0
    sft_scenario_total: Counter[str] = Counter()
    sft_scenario_by_split: Dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    sft_turn_counts: List[int] = []
    sft_assistant_turns: List[int] = []
    sft_token_ests: List[int] = []
    sft_clean_count = 0
    sft_exported_factories: Dict[str, Set[str]] = {s: set() for s in SPLITS}

    for row in sft_rows:
        tid = str(row["task_id"])
        verdict = str(row.get("verdict", ""))
        if require_pass_sft and verdict != "PASS":
            sft_filtered_verdict += 1
            continue
        split_name, meta = _resolve_record_split(tid, split_info, allow_unknown_tasks=allow_unknown_tasks)
        if split_name is None:
            sft_skipped_unknown += 1
            continue
        messages = _normalize_messages(row["messages"], tool_role=tool_role)
        dedup_sig = hashlib.sha256(
            json.dumps({"task_id": tid, "messages": messages}, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if dedup_sft and dedup_sig in sft_seen_keys:
            sft_filtered_dup += 1
            continue
        sft_seen_keys.add(dedup_sig)

        fid = meta["factory_id"]
        scen = meta["scenario"]
        score = row.get("score")
        sft_exported_factories[split_name].add(fid)
        sft_scenario_total[scen] += 1
        sft_scenario_by_split[split_name][scen] += 1
        if _is_clean_control(scen):
            sft_clean_count += 1

        asst_turns = sum(1 for m in messages if m["role"] == "assistant")
        sft_turn_counts.append(len(messages))
        sft_assistant_turns.append(asst_turns)
        sft_token_ests.append(_estimate_messages_tokens(messages))

        base_meta = {
            "task_id": tid,
            "factory_id": fid,
            "scenario": scen,
            "verdict": verdict,
            "score": score,
        }
        swift_sft[split_name].append({"messages": messages, **base_meta})
        lf_sft[split_name].append({"messages": messages, **base_meta})
        trl_sft[split_name].append({"messages": messages, **base_meta})

    dpo_skipped_unknown = 0
    dpo_scenario_total: Counter[str] = Counter()
    dpo_scenario_by_split: Dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    dpo_verdict_pairs: Counter[str] = Counter()
    dpo_chosen_turns: List[int] = []
    dpo_rejected_turns: List[int] = []
    dpo_prefix_turns: List[int] = []
    dpo_margins: List[float] = []
    dpo_positive_margins = 0
    dpo_non_positive_margins = 0
    dpo_clean_count = 0
    dpo_exported_factories: Dict[str, Set[str]] = {s: set() for s in SPLITS}

    for pair in dpo_rows:
        tid = str(pair["task_id"])
        split_name, meta = _resolve_record_split(tid, split_info, allow_unknown_tasks=allow_unknown_tasks)
        if split_name is None:
            dpo_skipped_unknown += 1
            continue
        chosen_full = _build_full_dpo_messages(pair, "chosen", tool_role=tool_role)
        rejected_full = _build_full_dpo_messages(pair, "rejected", tool_role=tool_role)
        lcp_len = _longest_common_prefix(chosen_full, rejected_full)
        prompt_msgs = chosen_full[:lcp_len]
        chosen_tail = chosen_full[lcp_len:]
        rejected_tail = rejected_full[lcp_len:]

        fid = meta["factory_id"]
        scen = meta["scenario"]
        c_verdict = str(pair.get("chosen_verdict", "PASS"))
        r_verdict = str(pair.get("rejected_verdict", "FAIL"))
        c_score = float(pair["chosen_score"]) if pair.get("chosen_score") is not None else None
        r_score = float(pair["rejected_score"]) if pair.get("rejected_score") is not None else None
        margin = round(c_score - r_score, 6) if (c_score is not None and r_score is not None) else None

        if margin is not None:
            dpo_margins.append(margin)
            if margin > 0:
                dpo_positive_margins += 1
            else:
                dpo_non_positive_margins += 1

        dpo_exported_factories[split_name].add(fid)
        dpo_scenario_total[scen] += 1
        dpo_scenario_by_split[split_name][scen] += 1
        dpo_verdict_pairs[f"{c_verdict}_vs_{r_verdict}"] += 1
        if _is_clean_control(scen):
            dpo_clean_count += 1

        dpo_chosen_turns.append(len(chosen_full))
        dpo_rejected_turns.append(len(rejected_full))
        dpo_prefix_turns.append(lcp_len)

        common = {
            "task_id": tid,
            "factory_id": fid,
            "scenario": scen,
            "chosen_verdict": c_verdict,
            "rejected_verdict": r_verdict,
            "chosen_score": c_score,
            "rejected_score": r_score,
            "score_margin": margin,
            "prompt_turn_count": lcp_len,
        }
        swift_dpo[split_name].append(
            {
                "messages": chosen_full,
                "rejected_messages": rejected_full,
                **common,
            }
        )
        trl_dpo[split_name].append(
            {
                "prompt": prompt_msgs,
                "chosen": chosen_tail,
                "rejected": rejected_tail,
                **common,
            }
        )
        lf_dpo[split_name].append(
            {
                "conversations": _to_sharegpt_messages(prompt_msgs),
                "chosen": {"from": "gpt", "value": _render_multiturn_transcript(chosen_tail)},
                "rejected": {"from": "gpt", "value": _render_multiturn_transcript(rejected_tail)},
                "is_multiturn_tail": len(chosen_tail) > 1 or len(rejected_tail) > 1,
                "divergent_chosen_turns": len(chosen_tail),
                "divergent_rejected_turns": len(rejected_tail),
                **common,
            }
        )

    # Final post-export anti-leakage assertions over actual routed records
    _assert_disjoint_factories(
        sft_exported_factories["train"],
        sft_exported_factories["val"],
        sft_exported_factories["test"],
    )
    _assert_disjoint_factories(
        dpo_exported_factories["train"],
        dpo_exported_factories["val"],
        dpo_exported_factories["test"],
    )

    for split_name in SPLITS:
        _write_jsonl(out_root / "ms_swift" / f"sft_{split_name}.jsonl", swift_sft[split_name])
        _write_jsonl(out_root / "ms_swift" / f"dpo_{split_name}.jsonl", swift_dpo[split_name])
        _write_jsonl(out_root / "llamafactory" / f"sft_{split_name}.jsonl", lf_sft[split_name])
        _write_jsonl(out_root / "llamafactory" / f"dpo_{split_name}.jsonl", lf_dpo[split_name])
        _write_jsonl(out_root / "trl" / f"sft_{split_name}.jsonl", trl_sft[split_name])
        _write_jsonl(out_root / "trl" / f"dpo_{split_name}.jsonl", trl_dpo[split_name])

    _write_llamafactory_dataset_info(out_root / "llamafactory")

    sft_kept = sum(len(v) for v in swift_sft.values())
    dpo_kept = sum(len(v) for v in swift_dpo.values())

    split_audit = {
        "split_policy": split_info["split_policy"],
        "leakage_check_passed": True,
        "train_factories": split_info["train_factories"],
        "val_factories": split_info["val_factories"],
        "test_factories": split_info["test_factories"],
        "exported_sft_factories": {s: sorted(v) for s, v in sft_exported_factories.items()},
        "exported_dpo_factories": {s: sorted(v) for s, v in dpo_exported_factories.items()},
        "source_manifest_path": split_info["manifest_path"],
        "source_manifest_sha256": split_info["manifest_sha256"],
        "tasks_dir_augmented_count": split_info["tasks_dir_augmented_count"],
    }
    (out_root / "split_audit_manifest.json").write_text(
        json.dumps(split_audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    stats = {
        "split_policy": split_info["split_policy"],
        "leakage_check_passed": True,
        "tool_role": tool_role,
        "train_factories": split_info["train_factories"],
        "val_factories": split_info["val_factories"],
        "test_factories": split_info["test_factories"],
        "sft": {
            "total_input_rows": len(sft_rows),
            "kept_rows": sft_kept,
            "filtered_non_pass": sft_filtered_verdict,
            "filtered_duplicates": sft_filtered_dup,
            "skipped_unknown_tasks": sft_skipped_unknown,
            "counts_by_split": {s: len(swift_sft[s]) for s in SPLITS},
            "counts_by_scenario": dict(sorted(sft_scenario_total.items())),
            "counts_by_split_and_scenario": {
                s: dict(sorted(sft_scenario_by_split[s].items())) for s in SPLITS
            },
            "clean_control_count": sft_clean_count,
            "clean_control_ratio": round(sft_clean_count / sft_kept, 4) if sft_kept else 0.0,
            "avg_turns": round(statistics.fmean(sft_turn_counts), 3) if sft_turn_counts else 0.0,
            "avg_assistant_turns": round(statistics.fmean(sft_assistant_turns), 3) if sft_assistant_turns else 0.0,
            "min_turns": min(sft_turn_counts) if sft_turn_counts else 0,
            "max_turns": max(sft_turn_counts) if sft_turn_counts else 0,
            "avg_tokens_est": round(statistics.fmean(sft_token_ests), 1) if sft_token_ests else 0.0,
            "max_tokens_est": max(sft_token_ests) if sft_token_ests else 0,
        },
        "dpo": {
            "total_input_pairs": len(dpo_rows),
            "kept_pairs": dpo_kept,
            "skipped_unknown_tasks": dpo_skipped_unknown,
            "counts_by_split": {s: len(swift_dpo[s]) for s in SPLITS},
            "counts_by_scenario": dict(sorted(dpo_scenario_total.items())),
            "counts_by_split_and_scenario": {
                s: dict(sorted(dpo_scenario_by_split[s].items())) for s in SPLITS
            },
            "clean_control_count": dpo_clean_count,
            "clean_control_ratio": round(dpo_clean_count / dpo_kept, 4) if dpo_kept else 0.0,
            "verdict_pairs": dict(sorted(dpo_verdict_pairs.items())),
            "avg_chosen_turns": round(statistics.fmean(dpo_chosen_turns), 3) if dpo_chosen_turns else 0.0,
            "avg_rejected_turns": round(statistics.fmean(dpo_rejected_turns), 3) if dpo_rejected_turns else 0.0,
            "avg_common_prefix_turns": round(statistics.fmean(dpo_prefix_turns), 3) if dpo_prefix_turns else 0.0,
            "margin_stats": {
                **_numeric_summary(dpo_margins),
                "positive_margin_count": dpo_positive_margins,
                "non_positive_margin_count": dpo_non_positive_margins,
            },
        },
        "source_inputs": {
            "manifest_sha256": split_info["manifest_sha256"],
            "sft_sha256": sft_hashes,
            "dpo_sha256": dpo_hashes,
        },
        "source_manifest_summary": {
            "known_tasks": len(split_info["task_meta"]),
            "tasks_dir_augmented_count": split_info["tasks_dir_augmented_count"],
            "factory_counts": {
                "train": len(split_info["train_factories"]),
                "val": len(split_info["val_factories"]),
                "test": len(split_info["test_factories"]),
            },
        },
    }
    (out_root / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare factory-isolated SFT/DPO datasets for ms-swift, LLaMA-Factory, and TRL."
    )
    parser.add_argument("--sft", action="append", default=[], help="Path to sft_dataset.jsonl (repeatable).")
    parser.add_argument("--dpo", action="append", default=[], help="Path to dpo_pairs.jsonl (repeatable).")
    parser.add_argument("--manifest", required=True, help="Path to bench_split_manifest.json.")
    parser.add_argument(
        "--tasks-dir",
        action="append",
        default=[],
        help="Optional tasks directory (e.g. tasks_v03) with */private_eval/task_spec.json.",
    )
    parser.add_argument(
        "--val-factories",
        default=None,
        help="Optional comma-separated validation factory IDs to carve out of train_factories.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for exported JSONL & audit files.")
    parser.add_argument(
        "--include-non-pass-sft",
        action="store_true",
        help="Keep non-PASS rows in SFT export (disabled by default).",
    )
    parser.add_argument("--no-dedup", action="store_true", help="Disable SFT trajectory deduplication.")
    parser.add_argument(
        "--tool-role",
        choices=("tool", "user"),
        default="tool",
        help="Role tag for tool observations (use 'user' for templates lacking 'tool').",
    )
    parser.add_argument(
        "--allow-unknown-tasks",
        action="store_true",
        help="Skip unmapped task_ids instead of raising ValueError (never routed to train).",
    )
    args = parser.parse_args(argv)

    stats = prepare_dataset(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        sft_paths=args.sft,
        dpo_paths=args.dpo,
        tasks_dirs=args.tasks_dir,
        val_factories=_parse_csv_set(args.val_factories),
        require_pass_sft=not args.include_non_pass_sft,
        dedup_sft=not args.no_dedup,
        tool_role=args.tool_role,
        allow_unknown_tasks=args.allow_unknown_tasks,
    )
    print(json.dumps(
        {
            "out_dir": str(Path(args.out_dir).resolve()),
            "leakage_check_passed": stats["leakage_check_passed"],
            "sft_kept": stats["sft"]["kept_rows"],
            "sft_by_split": stats["sft"]["counts_by_split"],
            "dpo_kept": stats["dpo"]["kept_pairs"],
            "dpo_by_split": stats["dpo"]["counts_by_split"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
