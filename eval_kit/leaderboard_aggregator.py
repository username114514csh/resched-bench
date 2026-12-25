"""Cross-model leaderboard aggregator & Track 8.1 error-taxonomy reporter.

Aggregates multiple per-model leaderboard JSON files (compatible with
``demo_outputs/benchmark_heuristic_leaderboard.json``), raw episode arrays, or
directories of episode JSONs into:
  - Unified Cross-Model Mastery Matrix
  - Per-scenario breakdown across all 6 ReschedBench disruption scenarios
  - Exact Track 8.1 3-category failure attribution:
    ``perception/parsing``, ``constraint/planning``, ``tool/format``
  - Pairwise head-to-head win/tie/loss matrix over shared tasks
  - ``master_leaderboard.{json,md,csv}`` exports

Zero third-party dependencies (100% Python stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

CANONICAL_SCENARIOS: Tuple[str, ...] = (
    "machine_breakdown",
    "material_delay",
    "export_rush_order",
    "compound_cascade",
    "order_scope_change",
    "clean_no_conflict",
)

TRACK81_ERROR_CATEGORIES: Tuple[str, ...] = (
    "perception/parsing",
    "constraint/planning",
    "tool/format",
)

_VERDICT_RANK = {"FAIL": 0, "PARTIAL": 1, "PASS": 2}
_RUNNER_CATEGORIES = ("none", "material_missing", "env_or_verifier_fault", "agent_execution_error")


def _quantile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return round(s[0], 4)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(s[lo], 4)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 4)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _fmt_gap(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val:.2f}%"


def infer_scenario(
    task_id: str,
    *,
    explicit_scenario: Optional[str] = None,
    is_clean_control: bool = False,
    task_meta: Optional[Dict[str, Dict[str, str]]] = None,
) -> str:
    """Resolve canonical ReschedBench scenario label for a task."""
    if explicit_scenario and explicit_scenario.strip() in CANONICAL_SCENARIOS:
        return explicit_scenario.strip()
    if task_meta and task_id in task_meta:
        scen = task_meta[task_id].get("scenario", "")
        if scen in CANONICAL_SCENARIOS:
            return scen
    if is_clean_control:
        return "clean_no_conflict"
    low = task_id.lower()
    if "clean" in low or "no_conflict" in low:
        return "clean_no_conflict"
    if "compound" in low or "cascade" in low:
        return "compound_cascade"
    if "scope" in low or "cancel" in low or "order_scope" in low:
        return "order_scope_change"
    if "rush" in low or "export_rush" in low:
        return "export_rush_order"
    if "material" in low or "delay" in low or "eta" in low:
        return "material_delay"
    if "breakdown" in low or "downtime" in low or "maintenance" in low:
        return "machine_breakdown"
    return "unknown"


def map_track81_error_category(record: Dict[str, Any]) -> Optional[str]:
    """Map a non-PASS episode/per_task record to one of the 3 Track 8.1 error categories.

    Returns ``None`` for ``PASS`` records.
    """
    verdict = str(record.get("verdict") or "FAIL").upper()
    if verdict == "PASS":
        return None

    explicit = str(record.get("track81_error_category") or record.get("error_taxonomy") or "").strip().lower()
    if explicit in TRACK81_ERROR_CATEGORIES:
        return explicit

    sub = str(record.get("failure_subreason") or "").strip().lower()
    cat = str(record.get("failure_category") or "").strip().lower()
    term = str(record.get("termination_reason") or "").strip().lower()

    # Check nested failure_attribution (raw episode format)
    fa = record.get("failure_attribution")
    if isinstance(fa, dict):
        if not sub:
            sub = str(fa.get("sub_reason") or "").strip().lower()
        if not cat:
            cat = str(fa.get("category") or "").strip().lower()

    # 1. Perception / parsing (clean-control misread, notice misinterpretation, missing/corrupt input)
    if (
        sub in {
            "clean_control_false_alarm",
            "missing_or_corrupt_task_material",
            "notice_parse_error",
            "disruption_misread",
            "no_conflict_missed",
        }
        or cat == "material_missing"
        or (bool(record.get("clean_control_false_alarm")) and not bool(record.get("frozen_prefix_violated")))
    ):
        return "perception/parsing"

    # 2. Tool / format (JSON format, schema parse, change_log diff, loop, budget, step limit, infra/tool errors)
    if (
        sub in {
            "json_format_error",
            "format_error_limit",
            "change_log_mismatch",
            "missing_or_invalid_deliverable",
            "loop_detected",
            "sandbox_escape_attempt",
            "max_steps_exceeded",
            "token_budget_exceeded",
            "backend_infra_error",
            "verifier_exception",
            "sandbox_internal_error",
            "schema_parse",
        }
        or term in {
            "format_error_limit",
            "loop_detected",
            "max_steps_exceeded",
            "token_budget_exceeded",
            "backend_error",
            "verifier_error",
        }
        or cat == "env_or_verifier_fault"
    ):
        return "tool/format"

    # 3. Constraint / planning (frozen prefix, precedence, overlap, downtime, completeness, suboptimal gap)
    if (
        bool(record.get("frozen_prefix_violated"))
        or sub in {
            "frozen_prefix_violation",
            "hard_constraint_violation",
            "suboptimal_schedule_gap",
            "job_precedence",
            "machine_no_overlap",
            "disruption_constraints",
            "completeness_and_durations",
        }
    ):
        return "constraint/planning"

    # Fallback inspection of verification checks if present
    ver = record.get("verification")
    if isinstance(ver, dict):
        for chk in ver.get("checks") or []:
            if isinstance(chk, dict) and not chk.get("passed", True):
                name = str(chk.get("name") or "")
                if name in {"schema_parse", "change_log_consistency"}:
                    return "tool/format"
                if name in {
                    "frozen_prefix_immutability",
                    "job_precedence",
                    "machine_no_overlap",
                    "disruption_constraints",
                    "completeness_and_durations",
                }:
                    return "constraint/planning"

    return "constraint/planning"


def _load_task_meta_from_dirs_and_manifest(
    tasks_dirs: Sequence[Path | str] = (),
    manifest_path: Optional[Path | str] = None,
) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    if manifest_path is not None:
        mpath = Path(manifest_path)
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        for key in ("train_tasks", "val_tasks", "test_tasks", "heldout_tasks"):
            for entry in raw.get(key, []):
                tid = str(entry["task_id"])
                meta[tid] = {
                    "factory_id": str(entry.get("factory_id", "unknown")),
                    "scenario": str(entry.get("scenario", "unknown")),
                }
    for tdir in tasks_dirs:
        p = Path(tdir)
        if not p.is_dir():
            continue
        for spec_path in sorted(p.glob("*/private_eval/task_spec.json")):
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            tid = str(spec["task_id"])
            meta[tid] = {
                "factory_id": str(spec.get("factory_id", "unknown")),
                "scenario": str(spec.get("disruption", {}).get("scenario", "unknown")),
            }
    return meta


def _extract_cost(rec: Dict[str, Any]) -> Optional[float]:
    for key in ("cost_usd", "estimated_cost_usd", "total_cost_usd"):
        val = rec.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _extract_latency(rec: Dict[str, Any]) -> Optional[float]:
    for key in ("total_elapsed_ms", "latency_ms", "elapsed_ms"):
        val = rec.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _normalize_per_task_record(
    rec: Dict[str, Any],
    ranking_lookup: Dict[str, Dict[str, Any]],
    task_meta: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    agent_id = str(
        rec.get("agent_id")
        or f"{rec.get('backend_name', 'unknown')}/{rec.get('model_name', 'default')}"
    )
    r_info = ranking_lookup.get(agent_id, {})
    backend = str(rec.get("backend_name") or r_info.get("backend_name") or (agent_id.split("/", 1)[0] if "/" in agent_id else "unknown"))
    model = str(rec.get("model_name") or r_info.get("model_name") or (agent_id.split("/", 1)[1] if "/" in agent_id else agent_id))
    task_id = str(rec.get("task_id") or "")
    verdict = str(rec.get("verdict") or "FAIL").upper()

    ver = rec.get("verification") if isinstance(rec.get("verification"), dict) else {}
    gap_raw = rec.get("optimality_gap_pct", ver.get("optimality_gap_pct"))
    gap = float(gap_raw) if isinstance(gap_raw, (int, float)) else None

    obj_val = rec.get("objective_value", ver.get("objective_value"))
    opt_obj = rec.get("optimal_objective", ver.get("optimal_objective"))

    is_clean = bool(rec.get("is_clean_control") or ver.get("is_clean_control"))
    explicit_scen = rec.get("scenario") or ver.get("scenario")
    scenario = infer_scenario(task_id, explicit_scenario=explicit_scen, is_clean_control=is_clean, task_meta=task_meta)
    if scenario == "clean_no_conflict":
        is_clean = True

    fa = rec.get("failure_attribution") if isinstance(rec.get("failure_attribution"), dict) else {}
    runner_cat = str(rec.get("failure_category") or fa.get("category") or ("none" if verdict == "PASS" else "agent_execution_error"))
    runner_sub = str(rec.get("failure_subreason") or fa.get("sub_reason") or ("passed" if verdict == "PASS" else "unknown"))

    # Determine hard feasibility (gap is present OR no hard check failed)
    hard_feasible_explicit = rec.get("hard_feasible")
    if hard_feasible_explicit is not None:
        hard_feasible = bool(hard_feasible_explicit)
    elif ver.get("checks"):
        hard_feasible = all(
            c.get("passed", True) for c in ver["checks"] if isinstance(c, dict) and c.get("is_hard")
        )
    else:
        hard_feasible = gap is not None

    norm = {
        "agent_id": agent_id,
        "backend_name": backend,
        "model_name": model,
        "task_id": task_id,
        "factory_id": str(rec.get("factory_id") or (task_meta.get(task_id) or {}).get("factory_id", "unknown")),
        "scenario": scenario,
        "verdict": verdict,
        "score": float(rec.get("score") if rec.get("score") is not None else ver.get("score", 0.0)),
        "objective_value": obj_val,
        "optimal_objective": opt_obj,
        "optimality_gap_pct": gap,
        "hard_feasible": hard_feasible,
        "num_steps": int(rec.get("num_steps") or 0),
        "total_elapsed_ms": _extract_latency(rec),
        "total_tokens_est": int(rec.get("total_tokens_est") or 0),
        "cost_usd": _extract_cost(rec),
        "frozen_prefix_violated": bool(rec.get("frozen_prefix_violated")),
        "is_clean_control": is_clean,
        "clean_control_false_alarm": bool(rec.get("clean_control_false_alarm")),
        "termination_reason": str(rec.get("termination_reason") or ""),
        "failure_category": runner_cat,
        "failure_subreason": runner_sub,
    }
    norm["track81_error_category"] = map_track81_error_category({**rec, **norm})
    return norm


def _load_input_records(
    input_paths: Sequence[Path | str],
    task_meta: Dict[str, Dict[str, str]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return ``(normalized_per_task_records, summary_only_rankings)``."""
    files: List[Path] = []
    for raw_p in input_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Leaderboard input not found: {p}")
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.json")))

    records: List[Dict[str, Any]] = []
    summary_only: List[Dict[str, Any]] = []

    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict) and ("per_task" in data or "rankings" in data):
            ranking_lookup = {
                str(r["agent_id"]): r
                for r in data.get("rankings") or []
                if isinstance(r, dict) and r.get("agent_id")
            }
            pt_list = data.get("per_task") or []
            if pt_list:
                for item in pt_list:
                    if isinstance(item, dict) and item.get("task_id"):
                        records.append(_normalize_per_task_record(item, ranking_lookup, task_meta))
            else:
                for r in ranking_lookup.values():
                    summary_only.append(r)
        elif isinstance(data, dict) and data.get("task_id") and ("verdict" in data or "verification" in data):
            records.append(_normalize_per_task_record(data, {}, task_meta))
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("task_id") and ("verdict" in item or "verification" in item):
                    records.append(_normalize_per_task_record(item, {}, task_meta))
        elif isinstance(data, dict) and isinstance(data.get("episodes"), list):
            for item in data["episodes"]:
                if isinstance(item, dict) and item.get("task_id"):
                    records.append(_normalize_per_task_record(item, {}, task_meta))

    return records, summary_only


def _summarize_group(eps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    pass_cnt = sum(1 for e in eps if e["verdict"] == "PASS")
    partial_cnt = sum(1 for e in eps if e["verdict"] == "PARTIAL")
    fail_cnt = n - pass_cnt - partial_cnt
    feasible_cnt = sum(1 for e in eps if e["hard_feasible"])
    frozen_cnt = sum(1 for e in eps if e["frozen_prefix_violated"])
    clean_eps = [e for e in eps if e["is_clean_control"]]
    clean_cnt = len(clean_eps)
    clean_fa_cnt = sum(1 for e in clean_eps if e["clean_control_false_alarm"])
    gaps = [e["optimality_gap_pct"] for e in eps if isinstance(e["optimality_gap_pct"], (int, float))]
    latencies = [e["total_elapsed_ms"] for e in eps if isinstance(e["total_elapsed_ms"], (int, float))]
    costs = [e["cost_usd"] for e in eps if isinstance(e["cost_usd"], (int, float))]

    t81_counts: Dict[str, int] = {cat: 0 for cat in TRACK81_ERROR_CATEGORIES}
    runner_counts: Dict[str, int] = {cat: 0 for cat in _RUNNER_CATEGORIES}
    for e in eps:
        tc = e.get("track81_error_category")
        if tc is not None:
            t81_counts[tc] = t81_counts.get(tc, 0) + 1
        rc = e.get("failure_category", "none")
        runner_counts[rc] = runner_counts.get(rc, 0) + 1

    return {
        "num_tasks": n,
        "pass_count": pass_cnt,
        "partial_count": partial_cnt,
        "fail_count": fail_cnt,
        "pass_rate": round(pass_cnt / n, 4) if n else 0.0,
        "partial_rate": round(partial_cnt / n, 4) if n else 0.0,
        "fail_rate": round(fail_cnt / n, 4) if n else 0.0,
        "feasible_count": feasible_cnt,
        "hard_feasibility_rate": round(feasible_cnt / n, 4) if n else 0.0,
        "feasible_rate": round(feasible_cnt / n, 4) if n else 0.0,
        "frozen_violation_count": frozen_cnt,
        "frozen_violation_rate": round(frozen_cnt / n, 4) if n else 0.0,
        "clean_control_count": clean_cnt,
        "clean_control_false_alarm_count": clean_fa_cnt,
        "clean_control_false_alarm_rate": round(clean_fa_cnt / clean_cnt, 4) if clean_cnt else None,
        "mean_score": round(statistics.fmean(e["score"] for e in eps), 4) if n else 0.0,
        "avg_score": round(statistics.fmean(e["score"] for e in eps), 4) if n else 0.0,
        "mean_optimality_gap_pct": round(statistics.fmean(gaps), 4) if gaps else None,
        "median_optimality_gap_pct": _quantile(gaps, 0.50),
        "p90_optimality_gap_pct": _quantile(gaps, 0.90),
        "avg_steps": round(statistics.fmean(e["num_steps"] for e in eps), 2) if n else 0.0,
        "avg_latency_ms": round(statistics.fmean(latencies), 2) if latencies else None,
        "avg_tokens_est": round(statistics.fmean(e["total_tokens_est"] for e in eps), 1) if n else 0.0,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "avg_cost_usd": round(statistics.fmean(costs), 6) if costs else None,
        "track81_error_attribution": t81_counts,
        "runner_failure_attribution": runner_counts,
    }


def _compare_pair(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Return +1 if a beats b, -1 if b beats a, 0 for tie."""
    ra = _VERDICT_RANK.get(a["verdict"], 0)
    rb = _VERDICT_RANK.get(b["verdict"], 0)
    if ra != rb:
        return 1 if ra > rb else -1
    sa = float(a["score"])
    sb = float(b["score"])
    if abs(sa - sb) > 1e-6:
        return 1 if sa > sb else -1
    ga = a["optimality_gap_pct"]
    gb = b["optimality_gap_pct"]
    if isinstance(ga, (int, float)) and isinstance(gb, (int, float)) and abs(ga - gb) > 1e-4:
        return 1 if ga < gb else -1
    return 0


def aggregate_leaderboards(
    input_paths: Sequence[Path | str],
    *,
    tasks_dirs: Sequence[Path | str] = (),
    manifest_path: Optional[Path | str] = None,
    strict_unique: bool = False,
) -> Dict[str, Any]:
    """Aggregate multiple per-model leaderboards/episode JSONs into a master benchmark report."""
    task_meta = _load_task_meta_from_dirs_and_manifest(tasks_dirs, manifest_path)
    raw_records, summary_only = _load_input_records(input_paths, task_meta)

    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dup_collisions = 0
    for rec in raw_records:
        key = (rec["agent_id"], rec["task_id"])
        if key in dedup:
            dup_collisions += 1
            if strict_unique:
                raise ValueError(f"Duplicate (agent_id, task_id) record encountered: {key}")
        dedup[key] = rec

    by_model: Dict[str, List[Dict[str, Any]]] = {}
    by_model_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (aid, tid), rec in sorted(dedup.items()):
        by_model.setdefault(aid, []).append(rec)
        by_model_task.setdefault(aid, {})[tid] = rec

    mastery_matrix: List[Dict[str, Any]] = []
    per_scenario_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    error_taxonomy_by_model: Dict[str, Dict[str, int]] = {}
    all_scenarios_seen: Set[str] = set()

    for aid, eps in by_model.items():
        stats = _summarize_group(eps)
        first = eps[0]
        row = {
            "agent_id": aid,
            "backend_name": first["backend_name"],
            "model_name": first["model_name"],
            **stats,
        }
        mastery_matrix.append(row)
        error_taxonomy_by_model[aid] = dict(stats["track81_error_attribution"])

        scen_groups: Dict[str, List[Dict[str, Any]]] = {}
        for e in eps:
            scen_groups.setdefault(e["scenario"], []).append(e)
            all_scenarios_seen.add(e["scenario"])
        per_scenario_by_model[aid] = {
            scen: _summarize_group(scen_groups[scen])
            for scen in sorted(scen_groups.keys())
        }

    # Include summary-only entries if any leaderboard lacked per_task rows
    for sr in summary_only:
        aid = str(sr["agent_id"])
        if aid in by_model:
            continue
        mastery_matrix.append(
            {
                "agent_id": aid,
                "backend_name": str(sr.get("backend_name", "unknown")),
                "model_name": str(sr.get("model_name", "default")),
                "num_tasks": int(sr.get("num_tasks", 0)),
                "pass_count": int(sr.get("pass_count", 0)),
                "partial_count": int(sr.get("partial_count", 0)),
                "fail_count": int(sr.get("fail_count", 0)),
                "pass_rate": float(sr.get("pass_rate", 0.0)),
                "partial_rate": float(sr.get("partial_rate", 0.0)),
                "fail_rate": float(sr.get("fail_rate", 0.0)),
                "feasible_count": int(sr.get("feasible_count", 0)),
                "hard_feasibility_rate": float(sr.get("feasible_rate", 0.0)),
                "feasible_rate": float(sr.get("feasible_rate", 0.0)),
                "frozen_violation_count": int(sr.get("frozen_prefix_violation_count", 0)),
                "frozen_violation_rate": float(sr.get("frozen_prefix_violation_rate", 0.0)),
                "clean_control_count": int(sr.get("clean_control_count", 0)),
                "clean_control_false_alarm_count": int(sr.get("clean_control_false_alarm_count", 0)),
                "clean_control_false_alarm_rate": sr.get("clean_control_false_alarm_rate"),
                "mean_score": float(sr.get("avg_score", 0.0)),
                "avg_score": float(sr.get("avg_score", 0.0)),
                "mean_optimality_gap_pct": sr.get("avg_optimality_gap_pct"),
                "median_optimality_gap_pct": sr.get("median_optimality_gap_pct"),
                "p90_optimality_gap_pct": sr.get("p90_optimality_gap_pct"),
                "avg_steps": float(sr.get("avg_steps", 0.0)),
                "avg_latency_ms": sr.get("avg_elapsed_ms"),
                "avg_tokens_est": float(sr.get("avg_tokens_est", 0.0)),
                "total_cost_usd": sr.get("total_cost_usd"),
                "avg_cost_usd": sr.get("avg_cost_usd"),
                "track81_error_attribution": {cat: 0 for cat in TRACK81_ERROR_CATEGORIES},
                "runner_failure_attribution": dict(sr.get("failure_attribution", {})),
            }
        )

    mastery_matrix.sort(
        key=lambda r: (
            -r["pass_rate"],
            -r["mean_score"],
            -r["hard_feasibility_rate"],
            r["median_optimality_gap_pct"] if r["median_optimality_gap_pct"] is not None else float("inf"),
            r["avg_steps"],
            r["agent_id"],
        )
    )
    for idx, row in enumerate(mastery_matrix, start=1):
        row["rank"] = idx

    ordered_models = [r["agent_id"] for r in mastery_matrix]

    # Pairwise head-to-head win/tie/loss matrix over shared task_ids
    pairwise_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in ordered_models}
    for ma in ordered_models:
        ta_map = by_model_task.get(ma, {})
        for mb in ordered_models:
            tb_map = by_model_task.get(mb, {})
            shared = sorted(set(ta_map.keys()) & set(tb_map.keys()))
            wins = ties = losses = 0
            for tid in shared:
                if ma == mb:
                    ties += 1
                    continue
                cmp_res = _compare_pair(ta_map[tid], tb_map[tid])
                if cmp_res > 0:
                    wins += 1
                elif cmp_res < 0:
                    losses += 1
                else:
                    ties += 1
            n_shared = len(shared)
            pairwise_matrix[ma][mb] = {
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "shared_tasks": n_shared,
                "win_rate": round(wins / n_shared, 4) if n_shared else None,
            }

    overall_t81: Dict[str, int] = {cat: 0 for cat in TRACK81_ERROR_CATEGORIES}
    overall_runner: Dict[str, int] = {cat: 0 for cat in _RUNNER_CATEGORIES}
    for row in mastery_matrix:
        for cat, cnt in row["track81_error_attribution"].items():
            overall_t81[cat] = overall_t81.get(cat, 0) + cnt
        for cat, cnt in row["runner_failure_attribution"].items():
            overall_runner[cat] = overall_runner.get(cat, 0) + cnt

    scenarios_ordered = [s for s in CANONICAL_SCENARIOS if s in all_scenarios_seen] + sorted(
        s for s in all_scenarios_seen if s not in CANONICAL_SCENARIOS
    )

    return {
        "benchmark": "ReschedBench",
        "schema_version": "1.0",
        "num_models": len(mastery_matrix),
        "num_records": len(dedup),
        "duplicate_collisions_overwritten": dup_collisions,
        "scenarios": scenarios_ordered,
        "track81_error_categories": list(TRACK81_ERROR_CATEGORIES),
        "overall_track81_error_attribution": overall_t81,
        "overall_runner_failure_attribution": overall_runner,
        "mastery_matrix": mastery_matrix,
        "per_scenario": per_scenario_by_model,
        "error_taxonomy_by_model": error_taxonomy_by_model,
        "pairwise_matrix": pairwise_matrix,
        "per_task": [dedup[k] for k in sorted(dedup.keys())],
    }


def render_master_markdown(report: Dict[str, Any]) -> str:
    """Render clean Markdown master leaderboard report."""
    lines: List[str] = [
        "# ReschedBench Master Multi-Model Leaderboard",
        "",
        f"- **Models**: {report['num_models']} | **Evaluated (model, task) Records**: {report['num_records']}",
        (
            "- **Track 8.1 Error Taxonomy Totals**: "
            + ", ".join(
                f"`{c}`={report['overall_track81_error_attribution'].get(c, 0)}"
                for c in TRACK81_ERROR_CATEGORIES
            )
        ),
        "",
        "## 1. Cross-Model Mastery Matrix",
        "",
        "| Rank | Agent / Model | Tasks | PASS | PARTIAL | FAIL | Hard Feas | Frozen Viol | Clean FA | Mean Score | Med Gap | P90 Gap | Avg Steps | Avg Latency (ms) | Total Cost ($) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["mastery_matrix"]:
        lat = f"{r['avg_latency_ms']:.1f}" if isinstance(r["avg_latency_ms"], (int, float)) else "N/A"
        cost = f"{r['total_cost_usd']:.4f}" if isinstance(r["total_cost_usd"], (int, float)) else "N/A"
        lines.append(
            f"| {r['rank']} | `{r['agent_id']}` | {r['num_tasks']} | "
            f"{r['pass_count']} ({_fmt_pct(r['pass_rate'])}) | "
            f"{r['partial_count']} ({_fmt_pct(r['partial_rate'])}) | "
            f"{r['fail_count']} ({_fmt_pct(r['fail_rate'])}) | "
            f"{_fmt_pct(r['hard_feasibility_rate'])} | "
            f"{_fmt_pct(r['frozen_violation_rate'])} | "
            f"{_fmt_pct(r['clean_control_false_alarm_rate'])} | "
            f"{r['mean_score']:.4f} | "
            f"{_fmt_gap(r['median_optimality_gap_pct'])} | "
            f"{_fmt_gap(r['p90_optimality_gap_pct'])} | "
            f"{r['avg_steps']:.2f} | {lat} | {cost} |"
        )

    scenarios = report["scenarios"]
    if scenarios:
        lines.extend(["", "## 2. Per-Scenario Breakdown (Pass Rate / Mean Score)", ""])
        header = "| Agent / Model | " + " | ".join(scenarios) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in scenarios) + " |"
        lines.extend([header, sep])
        for r in report["mastery_matrix"]:
            aid = r["agent_id"]
            smap = report["per_scenario"].get(aid, {})
            cells = []
            for s in scenarios:
                st = smap.get(s)
                if not st:
                    cells.append("-")
                else:
                    cells.append(f"{_fmt_pct(st['pass_rate'])} ({st['mean_score']:.2f}, n={st['num_tasks']})")
            lines.append(f"| `{aid}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 3. Track 8.1 3-Category Error Attribution",
            "",
            "| Agent / Model | Non-PASS Total | perception/parsing | constraint/planning | tool/format |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["mastery_matrix"]:
        t81 = r["track81_error_attribution"]
        tot = sum(t81.values())
        lines.append(
            f"| `{r['agent_id']}` | {tot} | {t81.get('perception/parsing', 0)} | "
            f"{t81.get('constraint/planning', 0)} | {t81.get('tool/format', 0)} |"
        )

    models = [r["agent_id"] for r in report["mastery_matrix"]]
    if len(models) >= 1:
        lines.extend(["", "## 4. Head-to-Head Pairwise Matrix (Win-Tie-Loss on Shared Tasks)", ""])
        header = "| Row vs Col | " + " | ".join(f"`{m}`" for m in models) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in models) + " |"
        lines.extend([header, sep])
        pm = report["pairwise_matrix"]
        for ma in models:
            cells = []
            for mb in models:
                if ma == mb:
                    cells.append("—")
                else:
                    cell = pm[ma][mb]
                    cells.append(f"{cell['wins']}-{cell['ties']}-{cell['losses']} (n={cell['shared_tasks']})")
            lines.append(f"| `{ma}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, report: Dict[str, Any]) -> None:
    scenarios = list(CANONICAL_SCENARIOS)
    fieldnames = [
        "rank",
        "agent_id",
        "backend_name",
        "model_name",
        "num_tasks",
        "pass_count",
        "partial_count",
        "fail_count",
        "pass_rate",
        "partial_rate",
        "fail_rate",
        "hard_feasibility_rate",
        "frozen_violation_rate",
        "clean_control_count",
        "clean_control_false_alarm_rate",
        "mean_score",
        "mean_optimality_gap_pct",
        "median_optimality_gap_pct",
        "p90_optimality_gap_pct",
        "avg_steps",
        "avg_latency_ms",
        "avg_tokens_est",
        "total_cost_usd",
        "avg_cost_usd",
        "err_perception_parsing",
        "err_constraint_planning",
        "err_tool_format",
    ] + [f"scen_{s}_pass_rate" for s in scenarios]

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in report["mastery_matrix"]:
            t81 = r["track81_error_attribution"]
            smap = report["per_scenario"].get(r["agent_id"], {})
            row: Dict[str, Any] = {
                "rank": r["rank"],
                "agent_id": r["agent_id"],
                "backend_name": r["backend_name"],
                "model_name": r["model_name"],
                "num_tasks": r["num_tasks"],
                "pass_count": r["pass_count"],
                "partial_count": r["partial_count"],
                "fail_count": r["fail_count"],
                "pass_rate": r["pass_rate"],
                "partial_rate": r["partial_rate"],
                "fail_rate": r["fail_rate"],
                "hard_feasibility_rate": r["hard_feasibility_rate"],
                "frozen_violation_rate": r["frozen_violation_rate"],
                "clean_control_count": r["clean_control_count"],
                "clean_control_false_alarm_rate": "" if r["clean_control_false_alarm_rate"] is None else r["clean_control_false_alarm_rate"],
                "mean_score": r["mean_score"],
                "mean_optimality_gap_pct": "" if r["mean_optimality_gap_pct"] is None else r["mean_optimality_gap_pct"],
                "median_optimality_gap_pct": "" if r["median_optimality_gap_pct"] is None else r["median_optimality_gap_pct"],
                "p90_optimality_gap_pct": "" if r["p90_optimality_gap_pct"] is None else r["p90_optimality_gap_pct"],
                "avg_steps": r["avg_steps"],
                "avg_latency_ms": "" if r["avg_latency_ms"] is None else r["avg_latency_ms"],
                "avg_tokens_est": r["avg_tokens_est"],
                "total_cost_usd": "" if r["total_cost_usd"] is None else r["total_cost_usd"],
                "avg_cost_usd": "" if r["avg_cost_usd"] is None else r["avg_cost_usd"],
                "err_perception_parsing": t81.get("perception/parsing", 0),
                "err_constraint_planning": t81.get("constraint/planning", 0),
                "err_tool_format": t81.get("tool/format", 0),
            }
            for s in scenarios:
                row[f"scen_{s}_pass_rate"] = smap[s]["pass_rate"] if s in smap else ""
            writer.writerow(row)


def export_master_leaderboard(report: Dict[str, Any], out_dir: Path | str) -> Dict[str, Path]:
    """Write ``master_leaderboard.{json,md,csv}`` into ``out_dir``."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "master_leaderboard.json"
    md_path = out_root / "master_leaderboard.md"
    csv_path = out_root / "master_leaderboard.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(render_master_markdown(report), encoding="utf-8", newline="\n")
    _write_csv(csv_path, report)
    return {"json": json_path, "md": md_path, "csv": csv_path}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate multi-model ReschedBench leaderboards.")
    parser.add_argument("--inputs", "-i", nargs="+", required=True, help="Leaderboard JSONs, episode JSONs, or dirs.")
    parser.add_argument("--out-dir", "-o", required=True, help="Directory to write master_leaderboard.{json,md,csv}.")
    parser.add_argument("--tasks-dir", action="append", default=[], help="Optional task directory (repeatable).")
    parser.add_argument("--manifest", default=None, help="Optional bench_split_manifest.json.")
    parser.add_argument("--strict-unique", action="store_true", help="Fail if duplicate (agent_id, task_id) entries occur.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = aggregate_leaderboards(
        args.inputs,
        tasks_dirs=args.tasks_dir,
        manifest_path=args.manifest,
        strict_unique=args.strict_unique,
    )
    paths = export_master_leaderboard(report, args.out_dir)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
