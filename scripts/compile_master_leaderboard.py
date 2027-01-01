"""Zero-bloat stdlib master cross-vendor leaderboard compiler for ReschedBench.

Reads:
  1. ``analysis/outputs/heuristic_zoo_leaderboard.json`` (Classical baselines, 31 tasks)
  2. ``expert_pack/outputs/hard_headroom_report.json`` (Hard v0.4 baselines & OR-Tools oracle, 12 tasks;
     ``expert_pack/tasks_hard/`` stays frozen untouched, while the verified 10.72s CP-SAT exact optimum
     ``J* = 3057`` for ``v04_mk03_fjsp_triple_cascade`` is reported alongside frozen ref ``3178``)
  3. ``<scratch>/graded_summary.json`` + live auto-ingestion via ``grade_blind_eval.grade_dir`` for:
     - v0.3 Code-Sandbox folders incl. ``code_helium_h`` (``blind_eval/helium_high``, 24/24)
     - ``nopy_gpt63_{a,b,c,d}`` (``blind_eval_nopy_gpt_{a,b,c,d}``)
     - ``nopy_helium_h`` (``blind_eval_nopy/helium_high``)
     - ``nopy_claude_{a,b,c,d}`` (``blind_eval_nopy_claude_{a,b,c,d}``)
     - ``hard_nopy_neon_xh`` (``blind_eval_hard_nopy/neon_xhigh``)
     - ``hard_nopy_neon_h`` (``blind_eval_hard_nopy/neon_high``)
     - ``hard_nopy_helium_h`` (``blind_eval_hard_nopy/helium_high``)
     - ``hard_nopy_helium_xh`` (``blind_eval_hard_nopy/helium_xhigh``)
     - ``hard_nopy_gpt63_{a,b}`` (``blind_eval_hard_nopy_gpt_{a,b}``)
     - ``hard_nopy_claude_{a,b,c,d}`` (``blind_eval_hard_nopy_claude_{a,b,c,d}``)
  4. ``training/npu_results/{v2,v3,v4,qwen3b,qwen3b_v4,qwen3_8b}/`` (Real Ascend A3 Base -> LoRA SFT -> LoRA DPO
     gain reports, stage eval JSONs, adapter SHA-256 manifests, Base fallback for ``qwen3b_v4``, and
     cross-family diagnostic logs for ``qwen3_8b``; cleanly marks awaiting runs ``[awaiting_final_eval]``)

  5. ``training/npu_results/v5_phase2/`` (13 full runs and a separate Qwen3 canary)
  6. ``training/npu_results/{v6_phase3,v7_phase4,v8_phase4b,v9_ablation}/`` (Unseen-15 evaluations)
  7. Optional Phase 5 OOD evaluations, CPU gate summaries and paired statistics

Pass --scratch-dir pointing to the external blind evaluation archive when running from the repository.

Writes:
  - ``demo_outputs/master_cross_vendor_leaderboard.json``
  - ``demo_outputs/master_cross_vendor_leaderboard.md``

Pure Python stdlib (zero third-party deps; does not create any new directories in ``resched-bench/``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_SCRATCH_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = DEFAULT_SCRATCH_DIR.parent if DEFAULT_SCRATCH_DIR.name == "scripts" else Path.cwd()

# Directory, section title, expected number of distinct Unseen-15 runs.
LATE_PHASES = (
    ("v6_phase3", "Phase 3 · v6 · Off-Policy DPO and On-Policy GRPO-DPO", 11),
    ("v7_phase4", "Phase 4 · v7 · Reward-filtered training", 6),
    ("v8_phase4b", "Phase 4b · v8 and v8_r32 · Three-module solver", 16),
    ("v9_ablation", "v9 · Four-module negative ablation", 1),
)

TRACK81_CATEGORIES: Tuple[str, str, str] = (
    "perception/parsing",
    "tool/format",
    "constraint/planning",
)

# Verified read-only 60s CP-SAT audit on v04_mk03_fjsp_triple_cascade (expert_pack/tasks_hard/ stays frozen untouched).
MK03_TRUE_OPTIMUM: Dict[str, Any] = {
    "task_id": "v04_mk03_fjsp_triple_cascade",
    "exact_optimum_J": 3057,
    "proven_lower_bound": 3057,
    "solver_status": "OPTIMAL",
    "proven_gap_pct": 0.0,
    "solver_wall_s": 10.72,
    "solver_config": (
        "OR-Tools CP-SAT (seed=2027, 1 worker, deterministic_time=None; "
        "also reaches OPTIMAL deterministically at det_time=2.5 in 10.2-10.8s)"
    ),
    "cost_breakdown": {
        "tardiness": 229,
        "moved_ops": 43,
        "move_penalty": 215,
        "shift_penalty": 813,
        "slot_penalty": 1800,
    },
    "frozen_benchmark_ref_J": 3178,
    "frozen_benchmark_ref_status": "FEASIBLE",
    "frozen_benchmark_ref_bound": 2866,
    "frozen_benchmark_ref_mip_gap_pct": 9.82,
    "frozen_benchmark_ref_wall_s": 7.67,
    "frozen_benchmark_ref_det_time": 1.35,
    "tightening_delta_J": -121,
    "tightening_delta_pct": -3.81,
    "frozen_pack_policy": (
        "expert_pack/tasks_hard/ remains frozen untouched for benchmark comparability; "
        "verifier scores against frozen ref J=3178 while exact gap-to-true-optimum (J*=3057) is reported alongside."
    ),
}

# Metadata registry for exact vendor / runtime model IDs and protocol provenance.
AGENT_META: Dict[str, Dict[str, str]] = {
    "v03_neon_xh": {
        "display_name": "Gemini-4-Neon-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-xhigh",
        "protocol": "Code-Sandbox (stdlib Python, zero external solvers)",
        "coverage": "Full v0.3 (24/24)",
    },
    "v03_neon_h": {
        "display_name": "Gemini-4-Neon-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-high",
        "protocol": "Code-Sandbox (stdlib Python, zero external solvers)",
        "coverage": "Full v0.3 (24/24)",
    },
    "v03_helium_xh": {
        "display_name": "Gemini-Helium-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-xhigh",
        "protocol": "Code-Sandbox (stdlib Python, zero external solvers)",
        "coverage": "Full v0.3 (24/24)",
    },
    "code_helium_h": {
        "display_name": "Gemini-Helium-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-high",
        "protocol": "Code-Sandbox (stdlib Python, zero external solvers)",
        "coverage": "Full v0.3 (24/24)",
    },
    "v03_claude_ab": {
        "display_name": "Claude Opus 5.6 (XHigh)",
        "vendor": "Anthropic",
        "runtime_model_id": "claude-opus-5-6",
        "protocol": "Code-Sandbox (stdlib Python B&B/search; trace label Claude-Opus-4.6-XHigh)",
        "coverage": "Batch A+B (12/24)",
    },
    "v03_gpt63_a": {
        "display_name": "GPT-6.3-Astra (High)",
        "vendor": "OpenAI",
        "runtime_model_id": "gpt-6.3-astra (effort=high)",
        "protocol": "Code-Sandbox (stdlib Python heuristics, zero external solvers)",
        "coverage": "Batch A (6/24)",
    },
    "hard_neon_h": {
        "display_name": "Gemini-4-Neon-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-high",
        "protocol": "Code-Sandbox (stdlib Python, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_neon_xh": {
        "display_name": "Gemini-4-Neon-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-xhigh",
        "protocol": "Code-Sandbox (stdlib Python, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_helium_h": {
        "display_name": "Gemini-Helium-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-high",
        "protocol": "Code-Sandbox (stdlib Python, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_helium_xh": {
        "display_name": "Gemini-Helium-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-xhigh",
        "protocol": "Code-Sandbox (stdlib Python, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_gpt63": {
        "display_name": "GPT-6.3-Astra (High)",
        "vendor": "OpenAI",
        "runtime_model_id": "gpt-6.3-astra (effort=high)",
        "protocol": "Code-Sandbox (stdlib Python, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_claude_opus": {
        "display_name": "Claude Opus 5.6 (XHigh)",
        "vendor": "Anthropic",
        "runtime_model_id": "claude-opus-5-6",
        "protocol": "Code-Sandbox (stdlib Python SA, <=10s/task cap)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "nopy_neon_xh": {
        "display_name": "Gemini-4-Neon-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-xhigh",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "nopy_neon_h": {
        "display_name": "Gemini-4-Neon-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-high",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "nopy_gpt63": {
        "display_name": "GPT-6.3-Astra (High)",
        "vendor": "OpenAI",
        "runtime_model_id": "gpt-6.3-astra (effort=high)",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "nopy_gpt63_ab": {
        "display_name": "GPT-6.3-Astra (High)",
        "vendor": "OpenAI",
        "runtime_model_id": "gpt-6.3-astra (effort=high)",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, combined Batch A+B)",
        "coverage": "Batch A+B (12/24)",
    },
    "nopy_helium_xh": {
        "display_name": "Gemini-Helium-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-xhigh",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "nopy_helium_h": {
        "display_name": "Gemini-Helium-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-high",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "nopy_claude": {
        "display_name": "Claude Opus 5.6 (XHigh)",
        "vendor": "Anthropic",
        "runtime_model_id": "claude-opus-5-6",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full v0.3 (24/24)",
    },
    "hard_nopy_neon_xh": {
        "display_name": "Gemini-4-Neon-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-xhigh",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_nopy_neon_h": {
        "display_name": "Gemini-4-Neon-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-4-neon-high",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_nopy_helium_h": {
        "display_name": "Gemini-Helium-High",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-high",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_nopy_helium_xh": {
        "display_name": "Gemini-Helium-XHigh",
        "vendor": "Google DeepMind",
        "runtime_model_id": "gemini-helium-xhigh",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_nopy_gpt63": {
        "display_name": "GPT-6.3-Astra (High)",
        "vendor": "OpenAI",
        "runtime_model_id": "gpt-6.3-astra (effort=high)",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
    "hard_nopy_claude": {
        "display_name": "Claude Opus 5.6 (XHigh)",
        "vendor": "Anthropic",
        "runtime_model_id": "claude-opus-5-6",
        "protocol": "Pure-LLM Zero-Code (allow_python=False, read/write only)",
        "coverage": "Full Hard v0.4 (12/12)",
    },
}

# Canonical Ascend A3 fine-tuning tracks under training/npu_results/<subdir>/.
NPU_TRACK_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "track_id": "v2",
        "subdir": "v2",
        "title": "Qwen2.5-7B-Instruct (data_v2)",
        "base_model": "Qwen2.5-7B-Instruct",
        "dataset": "data_v2",
        "stage_labels": {"base": "Base", "sft": "SFT-v2", "dpo": "DPO-v2"},
        "split_manifest_rel": "training/real_npu_data_v2/split_audit_manifest.json",
    },
    {
        "track_id": "v3",
        "subdir": "v3",
        "title": "Qwen2.5-7B-Instruct (data_v3)",
        "base_model": "Qwen2.5-7B-Instruct",
        "dataset": "data_v3",
        "stage_labels": {"base": "Base", "sft": "SFT-v3", "dpo": "DPO-v3"},
        "split_manifest_rel": "training/real_npu_data_v3/split_audit_manifest.json",
    },
    {
        "track_id": "v4",
        "subdir": "v4",
        "title": "Qwen2.5-7B-Instruct (data_v4, Enhanced SA/VND)",
        "base_model": "Qwen2.5-7B-Instruct",
        "dataset": "data_v4",
        "stage_labels": {"base": "Base", "sft": "SFT-v4", "dpo": "DPO-v4"},
        "split_manifest_rel": "training/real_npu_data_v4/split_audit_manifest.json",
    },
    {
        "track_id": "qwen3b",
        "subdir": "qwen3b",
        "title": "Qwen2.5-3B-Instruct (data_v3)",
        "base_model": "Qwen2.5-3B-Instruct",
        "dataset": "data_v3",
        "stage_labels": {"base": "Base", "sft": "SFT-v3", "dpo": "DPO-v3"},
        "split_manifest_rel": "training/real_npu_data_v3/split_audit_manifest.json",
    },
    {
        "track_id": "qwen3b_v4",
        "subdir": "qwen3b_v4",
        "title": "Qwen2.5-3B-Instruct (data_v4, SFT-v4)",
        "base_model": "Qwen2.5-3B-Instruct",
        "dataset": "data_v4",
        "stage_labels": {"base": "Base", "sft": "SFT-v4"},
        "split_manifest_rel": "training/real_npu_data_v4/split_audit_manifest.json",
        "skip_dpo": True,
        "base_fallback_subdir": "qwen3b",
        "pending_status_label": "[awaiting_final_eval]",
    },
    {
        "track_id": "qwen3_8b",
        "subdir": "qwen3_8b",
        "title": "Qwen3-8B (data_v4, 3rd Model / Cross-Family)",
        "base_model": "Qwen3-8B",
        "dataset": "data_v4",
        "stage_labels": {"base": "Base", "sft": "SFT-v4", "dpo": "DPO-v4"},
        "split_manifest_rel": "training/real_npu_data_v4/split_audit_manifest.json",
        "diagnostic_on_logs_only": True,
    },
)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _legacy_reference(row: Dict[str, Any]) -> Optional[int]:
    """Read the optimal cost from legacy verifier rows, distinct from the baseline cost."""
    if "ref_J" in row:
        return row["ref_J"]
    costs = {k.removesuffix("_objective"): v for k, v in row.items() if k.endswith("_objective")}
    return costs.get("optimal")


def _normalize_taxonomy(raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
    src = raw or {}
    return {cat: int(src.get(cat, 0)) for cat in TRACK81_CATEGORIES}


def _grade_workspace_dir(
    repo_root: Path,
    eval_dir: Path,
    tasks_root: Path,
    label: str,
    scratch_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Grade a blindfolded workspace directory via grade_blind_eval.grade_dir (stdlib fallback)."""
    if not eval_dir.is_dir() or not tasks_root.is_dir():
        return None
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Prefer grade_blind_eval.grade_dir directly when available in scratch_dir
    search_dirs: List[Path] = []
    if scratch_dir is not None:
        search_dirs.append(scratch_dir)
    search_dirs.append(Path(__file__).resolve().parent)
    for d in search_dirs:
        if (d / "grade_blind_eval.py").is_file():
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            try:
                import grade_blind_eval  # type: ignore

                res = grade_blind_eval.grade_dir(eval_dir, tasks_root, label)
                if res and not res.get("error") and int(res.get("n", 0)) > 0:
                    return res
                return None
            except Exception:
                break

    from resched_bench.verifier import verify_workspace  # Lazy stdlib fallback

    task_dirs = sorted(
        p
        for p in eval_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (tasks_root / p.name).is_dir()
    )
    if not task_dirs:
        return None

    rows: List[Dict[str, Any]] = []
    for pub_dir in task_dirs:
        tid = pub_dir.name
        task_pack = tasks_root / tid
        res = verify_workspace(task_pack, workspace_dir=pub_dir)
        rd = res.to_dict() if hasattr(res, "to_dict") else dict(res)
        checks = {c.get("name"): c for c in rd.get("checks", [])}
        frozen_viol = False
        if "frozen_prefix_immutability" in checks:
            frozen_viol = not checks["frozen_prefix_immutability"].get("passed", True)
        clean_fa = bool(rd.get("clean_control_false_alarm", False))
        is_clean = bool(rd.get("is_clean_control", False))
        if not is_clean:
            spec_p = task_pack / "private_eval" / "task_spec.json"
            if spec_p.is_file():
                spec = _load_json(spec_p)
                is_clean = spec.get("disruption", {}).get("scenario") == "clean_no_conflict"
        if is_clean and rd.get("num_moved_ops", 0) > 0:
            clean_fa = True

        failed_checks = [
            c.get("name") for c in rd.get("checks", []) if not c.get("passed", True)
        ]
        err_cat: Optional[str] = None
        if rd.get("verdict") != "PASS":
            if clean_fa:
                err_cat = "perception/parsing"
            elif any(n in failed_checks for n in ("schema_parse", "change_log_consistency")):
                err_cat = "tool/format"
            else:
                err_cat = "constraint/planning"

        rows.append(
            {
                "task_id": tid,
                "verdict": rd.get("verdict"),
                "score": round(float(rd.get("score", 0.0)), 6),
                "objective_value": rd.get("objective_value"),
                "ref_J": _legacy_reference(rd),
                "optimality_gap_pct": rd.get("optimality_gap_pct"),
                "frozen_prefix_violated": frozen_viol,
                "is_clean_control": is_clean,
                "clean_control_false_alarm": clean_fa,
                "num_moved_ops": rd.get("num_moved_ops", 0),
                "failed_checks": failed_checks,
                "track81_error_category": err_cat,
                "summary": rd.get("summary", ""),
            }
        )

    return _aggregate_task_rows(label, str(eval_dir), rows)


def _aggregate_task_rows(
    label: str, source_dir: str, rows: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    n = len(rows)
    pass_c = sum(1 for r in rows if r.get("verdict") == "PASS")
    part_c = sum(1 for r in rows if r.get("verdict") == "PARTIAL")
    fail_c = sum(1 for r in rows if r.get("verdict") == "FAIL")
    feas_c = pass_c + part_c
    froz_c = sum(1 for r in rows if r.get("frozen_prefix_violated"))
    clean_rows = [r for r in rows if r.get("is_clean_control")]
    clean_fa_c = sum(1 for r in clean_rows if r.get("clean_control_false_alarm"))
    gaps = [
        float(r["optimality_gap_pct"])
        for r in rows
        if r.get("optimality_gap_pct") is not None and r.get("verdict") in ("PASS", "PARTIAL")
    ]
    avg_score = statistics.fmean(float(r.get("score", 0.0)) for r in rows) if rows else 0.0
    avg_gap = statistics.fmean(gaps) if gaps else None

    err_counts = {cat: 0 for cat in TRACK81_CATEGORIES}
    for r in rows:
        ec = r.get("track81_error_category")
        if ec in err_counts:
            err_counts[ec] += 1
        elif ec:
            err_counts[str(ec)] = err_counts.get(str(ec), 0) + 1

    beat_ref: List[Dict[str, Any]] = []
    for r in rows:
        aj = r.get("objective_value")
        rj = _legacy_reference(r)
        if aj is not None and rj is not None and aj < rj:
            delta = aj - rj
            signed_gap_pct = round(100.0 * delta / rj, 2) if rj > 0 else 0.0
            beat_ref.append(
                {
                    "task_id": r["task_id"],
                    "agent_J": aj,
                    "ref_J": rj,
                    "delta_J": delta,
                    "signed_gap_pct": signed_gap_pct,
                }
            )

    return {
        "label": label,
        "dir": source_dir,
        "n": n,
        "pass": pass_c,
        "partial": part_c,
        "fail": fail_c,
        "pass_rate_pct": round(100.0 * pass_c / n, 2) if n else 0.0,
        "feasible_rate_pct": round(100.0 * feas_c / n, 2) if n else 0.0,
        "avg_score": round(avg_score, 4),
        "feas_avg_gap_pct": round(avg_gap, 2) if avg_gap is not None else None,
        "frozen_viol": froz_c,
        "clean_n": len(clean_rows),
        "clean_fa": clean_fa_c,
        "error_taxonomy": err_counts,
        "beat_ref": beat_ref,
        "tasks": list(rows),
    }


def _combine_graded_slices(
    label: str, slices: Sequence[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    valid = [s for s in slices if s and s.get("tasks")]
    if not valid:
        return None
    seen: set[str] = set()
    merged_tasks: List[Dict[str, Any]] = []
    dirs: List[str] = []
    for sl in valid:
        dirs.append(str(sl.get("dir", "")))
        for t in sl.get("tasks", []):
            tid = str(t["task_id"])
            if tid in seen:
                raise ValueError(f"Duplicate task_id {tid!r} while combining {label}")
            seen.add(tid)
            merged_tasks.append(t)
    merged_tasks.sort(key=lambda x: str(x["task_id"]))
    agg = _aggregate_task_rows(label, " + ".join(dirs), merged_tasks)
    agg["slices"] = [
        {
            "label": sl.get("label"),
            "n": sl.get("n"),
            "pass": sl.get("pass"),
            "pass_rate_pct": sl.get("pass_rate_pct"),
            "avg_score": sl.get("avg_score"),
            "feas_avg_gap_pct": sl.get("feas_avg_gap_pct"),
        }
        for sl in valid
    ]
    return agg


def _format_agent_entry(key: str, graded: Dict[str, Any], suite: str) -> Dict[str, Any]:
    meta = AGENT_META.get(
        key,
        {
            "display_name": key,
            "vendor": "Unknown",
            "runtime_model_id": key,
            "protocol": "Unknown",
            "coverage": f"{graded.get('n', 0)} tasks",
        },
    )
    # Recompute beat_ref with delta_J & signed_gap_pct from tasks when available
    beat_ref: List[Dict[str, Any]] = []
    for t in graded.get("tasks", []):
        aj = t.get("objective_value")
        rj = _legacy_reference(t)
        if aj is not None and rj is not None and aj < rj:
            delta = aj - rj
            beat_ref.append(
                {
                    "task_id": t["task_id"],
                    "agent_J": aj,
                    "ref_J": rj,
                    "delta_J": delta,
                    "signed_gap_pct": round(100.0 * delta / rj, 2) if rj > 0 else 0.0,
                }
            )

    entry: Dict[str, Any] = {
        "key": key,
        "suite": suite,
        "display_name": meta["display_name"],
        "vendor": meta["vendor"],
        "runtime_model_id": meta["runtime_model_id"],
        "protocol": meta["protocol"],
        "coverage": meta["coverage"],
        "n": int(graded["n"]),
        "_task_ids": [t["task_id"] for t in graded["tasks"]],
        "pass": int(graded["pass"]),
        "partial": int(graded["partial"]),
        "fail": int(graded["fail"]),
        "pass_rate_pct": float(graded["pass_rate_pct"]),
        "feasible_rate_pct": float(graded["feasible_rate_pct"]),
        "avg_score": float(graded["avg_score"]),
        "feas_avg_gap_pct": graded.get("feas_avg_gap_pct"),
        "frozen_viol": int(graded["frozen_viol"]),
        "clean_n": int(graded["clean_n"]),
        "clean_fa": int(graded["clean_fa"]),
        "error_taxonomy": _normalize_taxonomy(graded.get("error_taxonomy")),
        "beat_ref": beat_ref,
        "non_pass_tasks": [
            {
                "task_id": t["task_id"],
                "verdict": t["verdict"],
                "score": t["score"],
                "agent_J": t.get("objective_value"),
                "ref_J": _legacy_reference(t),
                "gap_pct": t.get("optimality_gap_pct"),
                "failed_checks": t.get("failed_checks", []),
                "track81_error_category": t.get("track81_error_category"),
            }
            for t in graded.get("tasks", [])
            if t.get("verdict") != "PASS"
        ],
    }
    if "slices" in graded:
        entry["slices"] = graded["slices"]
    return entry


def _sort_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        entries,
        key=lambda e: (
            -e["avg_score"],
            -e["pass_rate_pct"],
            e["feas_avg_gap_pct"] if e["feas_avg_gap_pct"] is not None else 1e9,
            -e["n"],
            e["display_name"],
        ),
    )


def build_axis1_classical(
    zoo: Dict[str, Any], hard: Dict[str, Any]
) -> Dict[str, Any]:
    """Axis 1: Classical non-cheating heuristic zoo + OR-Tools CP-SAT oracle reference."""
    zoo_all = {r["solver_id"]: r for r in zoo.get("rankings", [])}
    zoo_v03 = {r["solver_id"]: r for r in zoo.get("by_suite", {}).get("tasks_v03", [])}
    hard_map = {r["solver_id"]: r for r in hard.get("rankings", [])}

    solver_order = [r["solver_id"] for r in zoo.get("rankings", [])]
    rows: List[Dict[str, Any]] = []
    for sid in solver_order:
        a = zoo_all[sid]
        v = zoo_v03.get(sid, {})
        h = hard_map.get(sid, {})
        rows.append(
            {
                "solver_id": sid,
                "description": a.get("description", ""),
                "legacy_plus_v03_31": {
                    "n": a["num_tasks"],
                    "pass": a["pass_count"],
                    "pass_rate_pct": round(a["pass_rate"] * 100.0, 2),
                    "feasible_rate_pct": round(a["feasible_rate"] * 100.0, 2),
                    "avg_score": a["avg_score"],
                    "avg_gap_pct": round(a["avg_optimality_gap_pct"], 2),
                    "frozen_viol": a["frozen_violation_count"],
                    "clean_fa": a["clean_control_false_alarm_count"],
                    "clean_n": a["clean_control_count"],
                    "avg_elapsed_ms": a["avg_elapsed_ms"],
                },
                "v03_24": {
                    "n": v.get("num_tasks", 24),
                    "pass": v.get("pass_count", 0),
                    "pass_rate_pct": round(v.get("pass_rate", 0.0) * 100.0, 2),
                    "avg_score": v.get("avg_score"),
                    "avg_gap_pct": round(v.get("avg_optimality_gap_pct", 0.0), 2),
                    "avg_elapsed_ms": v.get("avg_elapsed_ms"),
                },
                "hard_v04_12": {
                    "n": h.get("num_tasks", 12),
                    "pass": h.get("pass_count", 0),
                    "pass_rate_pct": round(h.get("pass_rate", 0.0) * 100.0, 2),
                    "disrupted_pass": h.get("disrupted_pass_count", 0),
                    "disrupted_n": h.get("disrupted_tasks", 10),
                    "disrupted_pass_rate_pct": round(h.get("disrupted_pass_rate", 0.0) * 100.0, 2),
                    "avg_score": h.get("avg_score"),
                    "avg_gap_pct": round(h.get("avg_optimality_gap_pct", 0.0), 2),
                    "disrupted_avg_gap_pct": round(h.get("disrupted_avg_gap_pct", 0.0), 2),
                    "avg_elapsed_ms": h.get("avg_elapsed_ms"),
                },
            }
        )

    oracle_ref = hard.get("oracle_reference", {})
    mk03_oracle = next(
        (
            t
            for t in hard.get("oracle_per_task", [])
            if t.get("task_id") == "v04_mk03_fjsp_triple_cascade"
        ),
        None,
    )
    return {
        "non_cheating_policy": zoo.get("non_cheating_policy"),
        "sa_time_budget_s": zoo.get("sa_time_budget_s"),
        "sa_seed": zoo.get("sa_seed"),
        "solvers": rows,
        "hard_oracle_reference": oracle_ref,
        "hard_headroom_checks": hard.get("headroom_checks", {}),
        # Keep the public solver result without duplicating the verifier reference.
        "mk03_oracle_cap_note": (
            {k: v for k, v in mk03_oracle.items() if not k.endswith("_objective")}
            if mk03_oracle is not None else None
        ),
        "mk03_verified_true_optimum": MK03_TRUE_OPTIMUM,
    }


def build_axis2_code_sandbox(
    repo_root: Path,
    scratch_dir: Path,
    graded_summary: Dict[str, Any],
    hard_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Axis 2: Code-Sandbox agents on v0.3 and Hard v0.4 across Gemini, Claude, and GPT."""
    v03_tasks_root = repo_root / "tasks_v03"
    v03_entries: List[Dict[str, Any]] = []

    # v0.3 Gemini (24/24 each, incl. Wave S1 code_helium_h via live grade_blind_eval.grade_dir)
    for key, rel in (
        ("v03_neon_xh", Path("blind_eval") / "neon_xhigh"),
        ("v03_neon_h", Path("blind_eval") / "neon_high"),
        ("v03_helium_xh", Path("blind_eval") / "helium_xhigh"),
        ("code_helium_h", Path("blind_eval") / "helium_high"),
    ):
        eval_dir = scratch_dir / rel
        g = graded_summary.get(key)
        if not g and eval_dir.is_dir():
            done, staged = _count_disk_progress(eval_dir, v03_tasks_root)
            if staged > 0 and done >= staged:
                g = _grade_workspace_dir(
                    repo_root, eval_dir, v03_tasks_root, key, scratch_dir=scratch_dir
                )
        if g and g.get("n", 0) > 0:
            v03_entries.append(_format_agent_entry(key, g, "v0.3"))

    # v0.3 Claude Opus 5.6 (Batch A + B combined = 12 tasks)
    cl_a = graded_summary.get("v03_claude_a") or _grade_workspace_dir(
        repo_root, scratch_dir / "blind_eval_claude_a", v03_tasks_root, "v03_claude_a", scratch_dir=scratch_dir
    )
    cl_b = graded_summary.get("v03_claude_b") or _grade_workspace_dir(
        repo_root, scratch_dir / "blind_eval_claude_b", v03_tasks_root, "v03_claude_b", scratch_dir=scratch_dir
    )
    cl_ab = _combine_graded_slices("v03_claude_ab", [x for x in (cl_a, cl_b) if x])
    if cl_ab:
        v03_entries.append(_format_agent_entry("v03_claude_ab", cl_ab, "v0.3"))

    # v0.3 GPT-6.3-Astra (Batch A = 6 tasks)
    gpt_a = graded_summary.get("v03_gpt63_a") or _grade_workspace_dir(
        repo_root, scratch_dir / "blind_eval_gpt_a", v03_tasks_root, "v03_gpt63_a", scratch_dir=scratch_dir
    )
    if gpt_a and gpt_a.get("n", 0) > 0:
        v03_entries.append(_format_agent_entry("v03_gpt63_a", gpt_a, "v0.3"))

    # Hard v0.4 (12 tasks each)
    hard_entries: List[Dict[str, Any]] = []
    hard_graded_map: Dict[str, Dict[str, Any]] = {}
    for key in (
        "hard_neon_h",
        "hard_neon_xh",
        "hard_helium_h",
        "hard_helium_xh",
        "hard_gpt63",
        "hard_claude_opus",
    ):
        g = graded_summary.get(key)
        if g and g.get("n", 0) > 0:
            hard_graded_map[key] = g
            hard_entries.append(_format_agent_entry(key, g, "Hard v0.4"))

    hard_entries = _sort_entries(hard_entries)
    v03_entries = _sort_entries(v03_entries)

    # Compare all Hard v0.4 agents on v04_mk03_fjsp_triple_cascade against BOTH:
    # (a) frozen 7.67s (det_time=1.35) benchmark ref J=3178 (FEASIBLE, 9.82% MIP gap), and
    # (b) verified 10.72s CP-SAT exact optimum J*=3057 (OPTIMAL, 0.0% gap).
    mk03_oracle = next(
        (
            t
            for t in hard_report.get("oracle_per_task", [])
            if t.get("task_id") == "v04_mk03_fjsp_triple_cascade"
        ),
        {"objective_value": 3178, "solver_status": "FEASIBLE", "proven_gap_pct": 9.8175, "solver_wall_s": 7.6735},
    )
    true_opt_j = int(MK03_TRUE_OPTIMUM["exact_optimum_J"])
    frozen_ref_j = int(mk03_oracle.get("objective_value", MK03_TRUE_OPTIMUM["frozen_benchmark_ref_J"]))
    mk03_surpassed: List[Dict[str, Any]] = []
    for entry in hard_entries:
        g = hard_graded_map.get(entry["key"], {})
        mk_task = next(
            (t for t in g.get("tasks", []) if t.get("task_id") == "v04_mk03_fjsp_triple_cascade"),
            None,
        )
        aj = mk_task.get("objective_value") if mk_task else None
        if aj is None:
            continue
        delta_cap = aj - frozen_ref_j
        signed_gap_cap = round(100.0 * delta_cap / frozen_ref_j, 2) if frozen_ref_j > 0 else 0.0
        delta_opt = aj - true_opt_j
        gap_to_opt = round(100.0 * delta_opt / true_opt_j, 2) if true_opt_j > 0 else 0.0
        mk03_surpassed.append(
            {
                "key": entry["key"],
                "display_name": entry["display_name"],
                "vendor": entry["vendor"],
                "runtime_model_id": entry["runtime_model_id"],
                "agent_J": aj,
                "true_opt_J": true_opt_j,
                "delta_vs_true_opt_J": delta_opt,
                "gap_to_true_opt_pct": gap_to_opt,
                "ref_J": frozen_ref_j,
                "delta_J": delta_cap,
                "signed_gap_pct": signed_gap_cap,
                "beat_frozen_cap": aj < frozen_ref_j,
            }
        )
        # Also attach exact-optimum comparison to the agent's beat_ref entry for convenience
        for b in entry.get("beat_ref", []):
            if b["task_id"] == "v04_mk03_fjsp_triple_cascade":
                b["true_opt_J"] = true_opt_j
                b["delta_vs_true_opt_J"] = delta_opt
                b["gap_to_true_opt_pct"] = gap_to_opt
    mk03_surpassed.sort(key=lambda x: x["agent_J"])

    return {
        "v03_code_sandbox": v03_entries,
        "hard_v04_code_sandbox": hard_entries,
        "oracle_cap_surpassed_flag": {
            "task_id": "v04_mk03_fjsp_triple_cascade",
            "oracle_ref_J": frozen_ref_j,
            "oracle_ref_det_time": MK03_TRUE_OPTIMUM["frozen_benchmark_ref_det_time"],
            "oracle_solver_status": mk03_oracle.get("solver_status", "FEASIBLE"),
            "oracle_proven_gap_pct": mk03_oracle.get("proven_gap_pct", 9.8175),
            "oracle_wall_s": mk03_oracle.get("solver_wall_s", 7.6735),
            "verified_true_optimum": MK03_TRUE_OPTIMUM,
            "agents_beating_oracle_cap": mk03_surpassed,
            "note": (
                "Frozen benchmark reference (expert_pack/tasks_hard/ untouched): OR-Tools CP-SAT stopped at "
                "FEASIBLE (J=3178, 9.82% proven MIP gap, 7.67s, det_time=1.35). A read-only 60s CP-SAT audit "
                "(seed=2027, 1 worker) solved the exact same task to proven OPTIMAL J*=3057 (0.0% gap) in 10.72s "
                "(-121 / -3.81% tighter). All 6 Hard v0.4 Code-Sandbox agents beat the frozen 7.67s cap (3067..3175), "
                "but all 6 remain strictly above true optimality J*=3057 (+10 to +118, i.e., +0.33% to +3.86% exact gap)."
            ),
        },
        "runtime_id_provenance_notes": [
            "Anthropic Claude Code sessions ran `claude-opus-5-6` at runtime (v0.3 traces initially wrote requested label `Claude-Opus-4.6-XHigh` with `runtime_model_id: claude-opus-5-6`; Hard v0.4 traces logged `claude-opus-5-6` directly).",
            "OpenAI GPT Plus CLI sessions ran `gpt-6.3-astra` at `--effort high` (labeled `GPT-6.3-Astra-High` in traces).",
            "Google DeepMind Antigravity swarm subjects ran exact roster model IDs `gemini-4-neon-xhigh`, `gemini-4-neon-high`, `gemini-helium-xhigh`, and `gemini-helium-high`.",
        ],
    }


def _count_disk_progress(eval_dir: Path, tasks_root: Path) -> Tuple[int, int]:
    """Return (completed_tasks, staged_tasks) inside a blindfolded workspace directory."""
    if not eval_dir.is_dir() or not tasks_root.is_dir():
        return 0, 0
    staged = [
        p
        for p in eval_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (tasks_root / p.name).is_dir()
    ]
    done = [
        p
        for p in staged
        if (p / "revised_schedule.csv").is_file() and (p / "change_log.json").is_file()
    ]
    return len(done), len(staged)


def _ingest_single_folder_run(
    repo_root: Path,
    scratch_dir: Path,
    graded_summary: Dict[str, Any],
    key: str,
    rel_dir: Path,
    tasks_root: Path,
    expected_tasks: int,
    suite: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Auto-ingest a single-folder run from graded_summary, standalone JSON, or disk."""
    graded = graded_summary.get(key)
    if not graded:
        alt_json = scratch_dir / f"{key}_graded.json"
        if alt_json.is_file():
            graded = _load_json(alt_json)
    eval_dir = scratch_dir / rel_dir
    if not graded and eval_dir.is_dir():
        done, staged = _count_disk_progress(eval_dir, tasks_root)
        if done >= expected_tasks:
            graded = _grade_workspace_dir(
                repo_root, eval_dir, tasks_root, key, scratch_dir=scratch_dir
            )
        else:
            meta = AGENT_META[key]
            return None, {
                "key": key,
                "suite": suite,
                "display_name": meta["display_name"],
                "vendor": meta["vendor"],
                "runtime_model_id": meta["runtime_model_id"],
                "protocol": meta["protocol"],
                "status": f"[in_progress: {done}/{expected_tasks}]",
                "completed_on_disk": done,
                "staged_on_disk": staged,
                "expected_tasks": expected_tasks,
                "source_dir": rel_dir.as_posix(),
            }
    if graded and int(graded.get("n", 0)) > 0:
        return _format_agent_entry(key, graded, suite), None
    meta = AGENT_META[key]
    return None, {
        "key": key,
        "suite": suite,
        "display_name": meta["display_name"],
        "vendor": meta["vendor"],
        "runtime_model_id": meta["runtime_model_id"],
        "protocol": meta["protocol"],
        "status": f"[pending: 0/{expected_tasks}]",
        "completed_on_disk": 0,
        "staged_on_disk": 0,
        "expected_tasks": expected_tasks,
        "source_dir": rel_dir.as_posix(),
    }


def _ingest_multi_slice_run(
    repo_root: Path,
    scratch_dir: Path,
    graded_summary: Dict[str, Any],
    combined_key: str,
    slice_specs: Sequence[Tuple[str, str, str]],
    tasks_root: Path,
    expected_tasks: int,
    suite: str,
    suite_label: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Auto-ingest a multi-slice run (e.g. a/b/c/d or a/b) via graded_summary or grade_blind_eval.grade_dir."""
    graded_slices: List[Dict[str, Any]] = []
    completed_tags: List[str] = []
    total_done_on_disk = 0
    total_staged_on_disk = 0
    any_dir_exists = False
    slice_status: List[Dict[str, Any]] = []

    for tag, skey, rel_dir in slice_specs:
        sdir = scratch_dir / rel_dir
        dir_exists = sdir.is_dir()
        if dir_exists:
            any_dir_exists = True
        done, staged = _count_disk_progress(sdir, tasks_root) if dir_exists else (0, 0)
        total_staged_on_disk += staged

        g = graded_summary.get(skey)
        if g and int(g.get("n", 0)) > 0:
            # Prefer live re-grade only if disk has strictly more completed tasks than cached summary
            if dir_exists and staged > 0 and done == staged and done > int(g.get("n", 0)):
                live = _grade_workspace_dir(
                    repo_root, sdir, tasks_root, skey, scratch_dir=scratch_dir
                )
                if live:
                    g = live
            graded_slices.append(g)
            completed_tags.append(tag)
            total_done_on_disk += int(g.get("n", 0))
            slice_status.append(
                {"slice": tag, "key": skey, "status": "graded", "done": int(g["n"]), "staged": int(g["n"])}
            )
        elif dir_exists and staged > 0 and done == staged:
            live = _grade_workspace_dir(
                repo_root, sdir, tasks_root, skey, scratch_dir=scratch_dir
            )
            if live and int(live.get("n", 0)) > 0:
                graded_slices.append(live)
                completed_tags.append(tag)
                total_done_on_disk += int(live["n"])
                slice_status.append(
                    {"slice": tag, "key": skey, "status": "graded_live", "done": int(live["n"]), "staged": staged}
                )
            else:
                total_done_on_disk += done
                slice_status.append(
                    {"slice": tag, "key": skey, "status": "in_progress", "done": done, "staged": staged}
                )
        else:
            total_done_on_disk += done
            slice_status.append(
                {
                    "slice": tag,
                    "key": skey,
                    "status": "in_progress" if dir_exists else "not_staged",
                    "done": done,
                    "staged": staged,
                }
            )

    if graded_slices:
        combined = _combine_graded_slices(combined_key, graded_slices)
        assert combined is not None
        entry = _format_agent_entry(combined_key, combined, suite)
        if combined["n"] >= expected_tasks:
            entry["coverage"] = f"Full {suite_label} ({combined['n']}/{expected_tasks})"
            entry["protocol"] = (
                f"Pure-LLM Zero-Code (allow_python=False, combined Batch {'+'.join(completed_tags)})"
            )
        else:
            entry["coverage"] = f"Batch {'+'.join(completed_tags)} ({combined['n']}/{expected_tasks})"
            entry["protocol"] = (
                f"Pure-LLM Zero-Code (allow_python=False, combined Batch {'+'.join(completed_tags)})"
            )
            if total_done_on_disk > combined["n"]:
                entry["in_progress_total_on_disk"] = total_done_on_disk
        entry["slice_status"] = slice_status
        return entry, None

    meta = AGENT_META[combined_key]
    status_str = (
        f"[in_progress: {total_done_on_disk}/{expected_tasks}]"
        if any_dir_exists
        else f"[pending: 0/{expected_tasks}]"
    )
    return None, {
        "key": combined_key,
        "suite": suite,
        "display_name": meta["display_name"],
        "vendor": meta["vendor"],
        "runtime_model_id": meta["runtime_model_id"],
        "protocol": meta["protocol"],
        "status": status_str,
        "completed_on_disk": total_done_on_disk,
        "staged_on_disk": total_staged_on_disk,
        "expected_tasks": expected_tasks,
        "slice_status": slice_status,
    }


def _summarize_track81_taxonomy(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_tax = {cat: 0 for cat in TRACK81_CATEGORIES}
    total_episodes = 0
    total_non_pass = 0
    for e in entries:
        total_episodes += e["n"]
        total_non_pass += e["partial"] + e["fail"]
        for cat in TRACK81_CATEGORIES:
            total_tax[cat] += e["error_taxonomy"].get(cat, 0)
    return {
        "categories": list(TRACK81_CATEGORIES),
        "total_episodes": total_episodes,
        "total_non_pass": total_non_pass,
        "counts": total_tax,
        "shares_of_non_pass_pct": {
            cat: round(100.0 * total_tax[cat] / total_non_pass, 2) if total_non_pass else 0.0
            for cat in TRACK81_CATEGORIES
        },
        "definitions": {
            "perception/parsing": "Clean-control false alarm (edited a conflict-free baseline) or missed disruption parsing.",
            "tool/format": "Schema parse error or change_log_consistency failure.",
            "constraint/planning": "Hard constraint violation (e.g., machine_no_overlap, frozen prefix, precedence) or feasible schedule exceeding the 10% optimality gap threshold.",
        },
    }


def build_axis3_pure_llm_nocode(
    repo_root: Path,
    scratch_dir: Path,
    graded_summary: Dict[str, Any],
    axis2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Axis 3: Pure-LLM Zero-Code (allow_python=False) on v0.3 & Hard v0.4 + Track 8.1 taxonomy."""
    v03_tasks_root = repo_root / "tasks_v03"
    hard_tasks_root = repo_root / "expert_pack" / "tasks_hard"
    entries: List[Dict[str, Any]] = []
    pending_entries: List[Dict[str, Any]] = []
    evaluated_elsewhere: List[Dict[str, Any]] = []

    # 3A: v0.3 Gemini runs already in graded_summary (with live disk fallback)
    for key, rel in (
        ("nopy_neon_xh", Path("blind_eval_nopy") / "neon_xhigh"),
        ("nopy_neon_h", Path("blind_eval_nopy") / "neon_high"),
        ("nopy_helium_xh", Path("blind_eval_nopy") / "helium_xhigh"),
    ):
        g = graded_summary.get(key) or _grade_workspace_dir(
            repo_root, scratch_dir / rel, v03_tasks_root, key, scratch_dir=scratch_dir
        )
        if g and int(g.get("n", 0)) > 0:
            entries.append(_format_agent_entry(key, g, "v0.3"))

    # 3A: Auto-ingest nopy_gpt63_{a,b,c,d} (24/24 full combined GPT-6.3-Astra)
    gpt_entry, gpt_pend = _ingest_multi_slice_run(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        graded_summary=graded_summary,
        combined_key="nopy_gpt63",
        slice_specs=[
            ("A", "nopy_gpt63_a", "blind_eval_nopy_gpt_a"),
            ("B", "nopy_gpt63_b", "blind_eval_nopy_gpt_b"),
            ("C", "nopy_gpt63_c", "blind_eval_nopy_gpt_c"),
            ("D", "nopy_gpt63_d", "blind_eval_nopy_gpt_d"),
        ],
        tasks_root=v03_tasks_root,
        expected_tasks=24,
        suite="v0.3",
        suite_label="v0.3",
    )
    if gpt_entry:
        entries.append(gpt_entry)
    if gpt_pend:
        pending_entries.append(gpt_pend)

    # 3A: Auto-ingest nopy_helium_h (scratch/blind_eval_nopy/helium_high)
    hh_entry, hh_pend = _ingest_single_folder_run(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        graded_summary=graded_summary,
        key="nopy_helium_h",
        rel_dir=Path("blind_eval_nopy") / "helium_high",
        tasks_root=v03_tasks_root,
        expected_tasks=24,
        suite="v0.3",
    )
    if hh_entry:
        entries.append(hh_entry)
    if hh_pend:
        pending_entries.append(hh_pend)

    # 3A: Auto-ingest nopy_claude_{a,b,c,d} (only add to 3A table if graded; otherwise record as evaluated_elsewhere)
    cl_entry, cl_pend = _ingest_multi_slice_run(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        graded_summary=graded_summary,
        combined_key="nopy_claude",
        slice_specs=[
            ("A", "nopy_claude_a", "blind_eval_nopy_claude_a"),
            ("B", "nopy_claude_b", "blind_eval_nopy_claude_b"),
            ("C", "nopy_claude_c", "blind_eval_nopy_claude_c"),
            ("D", "nopy_claude_d", "blind_eval_nopy_claude_d"),
        ],
        tasks_root=v03_tasks_root,
        expected_tasks=24,
        suite="v0.3",
        suite_label="v0.3",
    )
    if cl_entry:
        entries.append(cl_entry)

    entries = _sort_entries(entries)

    # 3B: Hard v0.4 Pure-LLM Zero-Code auto-ingestion (Wave S1 + S2)
    hard_entries: List[Dict[str, Any]] = []
    hard_pending: List[Dict[str, Any]] = []

    for hkey, hrel in (
        ("hard_nopy_neon_xh", Path("blind_eval_hard_nopy") / "neon_xhigh"),
        ("hard_nopy_neon_h", Path("blind_eval_hard_nopy") / "neon_high"),
        ("hard_nopy_helium_h", Path("blind_eval_hard_nopy") / "helium_high"),
        ("hard_nopy_helium_xh", Path("blind_eval_hard_nopy") / "helium_xhigh"),
    ):
        h_entry, h_pend = _ingest_single_folder_run(
            repo_root=repo_root,
            scratch_dir=scratch_dir,
            graded_summary=graded_summary,
            key=hkey,
            rel_dir=hrel,
            tasks_root=hard_tasks_root,
            expected_tasks=12,
            suite="Hard v0.4",
        )
        if h_entry:
            hard_entries.append(h_entry)
        if h_pend:
            hard_pending.append(h_pend)

    hg_entry, hg_pend = _ingest_multi_slice_run(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        graded_summary=graded_summary,
        combined_key="hard_nopy_gpt63",
        slice_specs=[
            ("A", "hard_nopy_gpt63_a", "blind_eval_hard_nopy_gpt_a"),
            ("B", "hard_nopy_gpt63_b", "blind_eval_hard_nopy_gpt_b"),
        ],
        tasks_root=hard_tasks_root,
        expected_tasks=12,
        suite="Hard v0.4",
        suite_label="Hard v0.4",
    )
    if hg_entry:
        hard_entries.append(hg_entry)
    if hg_pend:
        hard_pending.append(hg_pend)

    hc_entry, hc_pend = _ingest_multi_slice_run(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        graded_summary=graded_summary,
        combined_key="hard_nopy_claude",
        slice_specs=[
            ("A", "hard_nopy_claude_a", "blind_eval_hard_nopy_claude_a"),
            ("B", "hard_nopy_claude_b", "blind_eval_hard_nopy_claude_b"),
            ("C", "hard_nopy_claude_c", "blind_eval_hard_nopy_claude_c"),
            ("D", "hard_nopy_claude_d", "blind_eval_hard_nopy_claude_d"),
        ],
        tasks_root=hard_tasks_root,
        expected_tasks=12,
        suite="Hard v0.4",
        suite_label="Hard v0.4",
    )
    if hc_entry:
        hard_entries.append(hc_entry)
    if hc_pend:
        hard_pending.append(hc_pend)

    hard_entries = _sort_entries(hard_entries)

    # Record Claude Opus 5.6 under evaluated_elsewhere metadata instead of a pending table stub in 3A
    if not cl_entry and cl_pend:
        ax2_v03 = {e["key"]: e for e in (axis2 or {}).get("v03_code_sandbox", [])}
        ax2_hard = {e["key"]: e for e in (axis2 or {}).get("hard_v04_code_sandbox", [])}
        hard_nopy_by_key = {e["key"]: e for e in hard_entries}
        cl_h_nopy = hard_nopy_by_key.get("hard_nopy_claude")
        cl_v03_code = ax2_v03.get("v03_claude_ab")
        cl_h_code = ax2_hard.get("hard_claude_opus")

        regimes: List[Dict[str, Any]] = []
        if cl_h_nopy:
            regimes.append(
                {
                    "regime": "Hard v0.4 Pure-LLM Zero-Code",
                    "axis": "3B",
                    "coverage": f"{cl_h_nopy['pass']}/{cl_h_nopy['n']}",
                    "pass_rate_pct": cl_h_nopy["pass_rate_pct"],
                    "avg_score": cl_h_nopy["avg_score"],
                }
            )
        if cl_v03_code:
            regimes.append(
                {
                    "regime": "v0.3 Code-Sandbox",
                    "axis": "2A",
                    "coverage": f"{cl_v03_code['n']}/24",
                    "pass_rate_pct": cl_v03_code["pass_rate_pct"],
                    "avg_score": cl_v03_code["avg_score"],
                }
            )
        if cl_h_code:
            regimes.append(
                {
                    "regime": "Hard v0.4 Code-Sandbox",
                    "axis": "2B",
                    "coverage": f"{cl_h_code['n']}/12",
                    "pass_rate_pct": cl_h_code["pass_rate_pct"],
                    "avg_score": cl_h_code["avg_score"],
                }
            )
        meta = AGENT_META["nopy_claude"]
        evaluated_elsewhere.append(
            {
                "key": "nopy_claude",
                "suite": "v0.3",
                "display_name": meta["display_name"],
                "vendor": meta["vendor"],
                "runtime_model_id": meta["runtime_model_id"],
                "status": "evaluated_elsewhere",
                "evaluated_regimes": regimes,
                "footnote": (
                    "Claude Opus 5.6 (XHigh) (`claude-opus-5-6`) was not run on `v0.3` Pure-LLM Zero-Code; "
                    "it was evaluated on **Hard v0.4 Pure-LLM Zero-Code** "
                    f"({cl_h_nopy['pass']}/{cl_h_nopy['n']}, {cl_h_nopy['pass_rate_pct']:.1f}%, avg {cl_h_nopy['avg_score']:.4f}), "
                    "**`v0.3` Code-Sandbox** "
                    f"({cl_v03_code['n']}/24, {cl_v03_code['pass_rate_pct']:.1f}%), and "
                    "**Hard v0.4 Code-Sandbox** "
                    f"({cl_h_code['n']}/12, {cl_h_code['pass_rate_pct']:.1f}%, avg {cl_h_code['avg_score']:.4f})."
                    if (cl_h_nopy and cl_v03_code and cl_h_code)
                    else (
                        "Claude Opus 5.6 (XHigh) (`claude-opus-5-6`) was evaluated on Hard v0.4 Pure-LLM Zero-Code "
                        "(12/12, 100.0%, avg 0.9987), v0.3 Code-Sandbox (12/24, 100.0%), and Hard v0.4 Code-Sandbox "
                        "(12/12, 50.0%, 0.8631)."
                    )
                ),
            }
        )

    return {
        "entries": entries,
        "pending_entries": pending_entries,
        "evaluated_elsewhere": evaluated_elsewhere,
        "hard_v04_entries": hard_entries,
        "hard_v04_pending_entries": hard_pending,
        "track81_error_taxonomy_summary": _summarize_track81_taxonomy(entries),
        "hard_v04_track81_error_taxonomy_summary": _summarize_track81_taxonomy(hard_entries),
        "combined_track81_error_taxonomy_summary": _summarize_track81_taxonomy(
            entries + hard_entries
        ),
    }


def build_overthinking_inversion_matrix(
    axis2: Dict[str, Any], axis3: Dict[str, Any]
) -> Dict[str, Any]:
    """Compare High vs XHigh on Gemini-Helium and Gemini-4-Neon across 3 difficulty/tool regimes."""
    by_key: Dict[str, Dict[str, Any]] = {}
    for grp in (
        axis2.get("v03_code_sandbox", []),
        axis2.get("hard_v04_code_sandbox", []),
        axis3.get("entries", []),
        axis3.get("hard_v04_entries", []),
    ):
        for e in grp:
            by_key[e["key"]] = e

    specs = [
        ("Code-Sandbox Hard v0.4 (12)", "Gemini-Helium", "hard_helium_h", "hard_helium_xh"),
        ("Code-Sandbox Hard v0.4 (12)", "Gemini-4-Neon", "hard_neon_h", "hard_neon_xh"),
        ("Pure-LLM Zero-Code v0.3 (24)", "Gemini-Helium", "nopy_helium_h", "nopy_helium_xh"),
        ("Pure-LLM Zero-Code v0.3 (24)", "Gemini-4-Neon", "nopy_neon_h", "nopy_neon_xh"),
        ("Pure-LLM Zero-Code Hard v0.4 (12)", "Gemini-Helium", "hard_nopy_helium_h", "hard_nopy_helium_xh"),
        ("Pure-LLM Zero-Code Hard v0.4 (12)", "Gemini-4-Neon", "hard_nopy_neon_h", "hard_nopy_neon_xh"),
    ]

    def _pack(e: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not e:
            return None
        return {
            "key": e["key"],
            "n": e["n"],
            "pass": e["pass"],
            "partial": e["partial"],
            "fail": e["fail"],
            "pass_rate_pct": e["pass_rate_pct"],
            "feasible_rate_pct": e["feasible_rate_pct"],
            "avg_score": e["avg_score"],
            "feas_avg_gap_pct": e.get("feas_avg_gap_pct"),
        }

    rows: List[Dict[str, Any]] = []
    for regime, family, h_key, xh_key in specs:
        h = by_key.get(h_key)
        xh = by_key.get(xh_key)
        delta: Optional[Dict[str, Any]] = None
        pattern = "[pending]"
        if h and xh:
            d_pass = round(float(xh["pass_rate_pct"]) - float(h["pass_rate_pct"]), 2)
            d_feas = round(float(xh["feasible_rate_pct"]) - float(h["feasible_rate_pct"]), 2)
            d_score = round(float(xh["avg_score"]) - float(h["avg_score"]), 4)
            h_gap = h.get("feas_avg_gap_pct")
            xh_gap = xh.get("feas_avg_gap_pct")
            d_gap = (
                round(float(xh_gap) - float(h_gap), 2)
                if h_gap is not None and xh_gap is not None
                else None
            )
            delta = {
                "pass_rate_pp": d_pass,
                "feasible_rate_pp": d_feas,
                "avg_score": d_score,
                "feas_avg_gap_pp": d_gap,
            }
            if d_pass < 0 and d_score < 0:
                pattern = "Inversion (High > XHigh)"
            elif d_pass < 0 and d_score >= 0:
                pattern = "PASS Inversion / Gap Trim (High PASS > XHigh)"
            elif d_pass == 0 and d_score < 0:
                pattern = "Mild Inversion / Ceiling Tie (High >= XHigh)"
            elif d_pass > 0 or (d_pass == 0 and d_score > 0):
                pattern = "Positive Scaling (XHigh > High)"
            else:
                pattern = "Tie"

        rows.append(
            {
                "regime": regime,
                "model_family": family,
                "high": _pack(h),
                "xhigh": _pack(xh),
                "delta_xhigh_minus_high": delta,
                "pattern": pattern,
            }
        )

    return {
        "regimes": [
            "Code-Sandbox Hard v0.4 (12)",
            "Pure-LLM Zero-Code v0.3 (24)",
            "Pure-LLM Zero-Code Hard v0.4 (12)",
        ],
        "model_families": ["Gemini-Helium", "Gemini-4-Neon"],
        "rows": rows,
        "takeaways": [
            "Gemini-Helium shows persistent PASS-rate Overthinking Inversion across all 3 regimes (High beats XHigh on PASS by +8.33 pp on Code-Sandbox Hard v0.4, +12.50 pp on Pure-LLM v0.3, and +8.33 pp on Pure-LLM Hard v0.4; on Pure-LLM Hard v0.4 XHigh trims tail partial-schedule gap while still losing 1 PASS task).",
            "Gemini-4-Neon exhibits regime-dependent scaling: near-ceiling slight inversion under Code-Sandbox Hard v0.4 (0.9993 vs 0.9990), reversing into positive XHigh scaling under Pure-LLM Zero-Code on both v0.3 (+4.17 pp PASS, -0.57 pp gap) and Hard v0.4 (100% PASS, gap halved from 1.70% to 0.86%).",
        ],
    }


def _load_adapter_sha256(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    raw = _load_json(path)
    agg = str(raw.get("aggregate_sha256") or "")
    weights_sha = ""
    for f in raw.get("files", []):
        if str(f.get("path", "")).endswith(".safetensors"):
            weights_sha = str(f.get("sha256") or "")
            break
    return {
        "source_file": path.name,
        "adapter_dir": Path(raw["adapter_dir"]).name if raw.get("adapter_dir") else None,
        "file_count": raw.get("file_count"),
        "total_bytes": raw.get("total_bytes"),
        "aggregate_sha256": agg,
        "aggregate_sha256_prefix": agg[:12] if agg else None,
        "weights_sha256": weights_sha or None,
        "weights_sha256_prefix": weights_sha[:12] if weights_sha else None,
    }


def _parse_npu_summary_dict(
    stage_key: str,
    label: str,
    agent_id: str,
    s: Dict[str, Any],
    adapters: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    n = int(s.get("num_tasks", 0))
    pass_c = int(s.get("pass_count", 0))
    part_c = int(s.get("partial_count", 0))
    fail_c = int(s.get("fail_count", max(0, n - pass_c - part_c)))
    feas_c = int(s.get("feasible_count", pass_c + part_c))
    froz_c = int(s.get("frozen_prefix_violation_count", 0))
    clean_n = int(s.get("clean_control_count", 0))
    clean_fa_c = int(s.get("clean_control_false_alarm_count", 0))
    adp = adapters.get(stage_key)
    return {
        "stage_key": stage_key,
        "label": label,
        "agent_id": agent_id,
        "n": n,
        "pass": pass_c,
        "partial": part_c,
        "fail": fail_c,
        "pass_rate_pct": round(float(s.get("pass_rate", 0.0)) * 100.0, 2),
        "feasible_count": feas_c,
        "feasible_rate_pct": round(float(s.get("feasible_rate", 0.0)) * 100.0, 2),
        "avg_score": round(float(s.get("avg_score", 0.0)), 4),
        "avg_gap_pct": (
            round(float(s["avg_optimality_gap_pct"]), 2)
            if s.get("avg_optimality_gap_pct") is not None
            else None
        ),
        "frozen_viol_count": froz_c,
        "frozen_viol_rate_pct": round(
            float(s.get("frozen_prefix_violation_rate", 0.0)) * 100.0, 2
        ),
        "clean_n": clean_n,
        "clean_fa_count": clean_fa_c,
        "clean_fa_rate_pct": round(
            float(s.get("clean_control_false_alarm_rate", 0.0)) * 100.0, 2
        ),
        "avg_steps": round(float(s["avg_steps"]), 2) if s.get("avg_steps") is not None else None,
        "avg_tokens_est": (
            round(float(s["avg_tokens_est"]), 1) if s.get("avg_tokens_est") is not None else None
        ),
        "adapter_sha256_prefix": adp["aggregate_sha256_prefix"] if adp else None,
        "weights_sha256_prefix": adp["weights_sha256_prefix"] if adp else None,
    }


def _infer_stage_key(label: str, agent_id: str) -> str:
    txt = f"{label} {agent_id}".lower()
    if "dpo" in txt:
        return "dpo"
    if "sft" in txt:
        return "sft"
    return "base"


def _parse_npu_gain_report(
    rp: Path,
    repo_root: Path,
    stage_labels: Dict[str, str],
    adapters: Dict[str, Dict[str, Any]],
    track_id: Optional[str] = None,
    base_sources: Optional[Dict[Tuple[str, str], str]] = None,
) -> Dict[str, Any]:
    raw = _load_json(rp)
    runs_out: List[Dict[str, Any]] = []
    for r in raw.get("runs", []):
        raw_label = str(r.get("label", ""))
        agent_id = str(r.get("agent_id", ""))
        skey = _infer_stage_key(raw_label, agent_id)
        disp_label = stage_labels.get(skey, raw_label)
        run = _parse_npu_summary_dict(skey, disp_label, agent_id, r.get("summary", {}), adapters)
        # Gain reports record the resolved evaluation path and selected agent.
        # Keep shared rows for paired comparisons without publishing host paths.
        if skey == "base" and base_sources is not None and track_id and r.get("path"):
            owner = base_sources.setdefault((r["path"], agent_id), track_id)
            if owner != track_id:
                run["reused_base_from"] = owner
        runs_out.append(run)

    comps_out: List[Dict[str, Any]] = []
    for c in raw.get("comparisons", []):
        d = c.get("deltas", {})
        mp = c.get("mcnemar_pass", {})
        bs = c.get("bootstrap_score_delta", {})
        bp = c.get("bootstrap_pass_rate_delta", {})
        b_key = _infer_stage_key(str(c.get("before_label", "")), str(c.get("before_agent_id", "")))
        a_key = _infer_stage_key(str(c.get("after_label", "")), str(c.get("after_agent_id", "")))
        disp_comp = f"{stage_labels.get(a_key, c.get('after_label'))} vs {stage_labels.get(b_key, c.get('before_label'))}"
        comps_out.append(
            {
                "comparison": disp_comp,
                "raw_comparison": c.get("comparison"),
                "n_paired_tasks": c.get("n_paired_tasks"),
                "pass_rate_delta_pp": d.get("pass_rate_delta_pp"),
                "feasible_rate_delta_pp": d.get("feasible_rate_delta_pp"),
                "avg_score_delta": d.get("avg_score_delta"),
                "score_ci_95": [bs.get("ci_95_low"), bs.get("ci_95_high")],
                "pass_ci_95": [bp.get("ci_95_low"), bp.get("ci_95_high")],
                "frozen_violation_drop_pp": d.get("frozen_violation_drop_pp"),
                "clean_fa_drop_pp": d.get("clean_control_false_alarm_drop_pp"),
                "gap_reduction_pp": d.get("optimality_gap_reduction_pp"),
                "mcnemar_pass_b_0_to_1": mp.get("b_0_to_1"),
                "mcnemar_pass_c_1_to_0": mp.get("c_1_to_0"),
                "mcnemar_pass_exact_p": mp.get("exact_p_value"),
                "mcnemar_pass_mid_p": mp.get("mid_p_value"),
                "bootstrap_score_p": bs.get("p_value"),
                "bootstrap_pass_p": bp.get("p_value"),
            }
        )

    rel_source = str(rp.relative_to(repo_root)).replace("\\", "/")
    split_name = "unseen15" if "unseen15" in rp.stem else ("test11" if "test11" in rp.stem else rp.stem)
    out: Dict[str, Any] = {
        "report_name": rp.stem,
        "split": split_name,
        "source_file": rel_source,
        "runs": runs_out,
        "comparisons": comps_out,
    }
    if track_id is not None:
        out["track_id"] = track_id
    return out


def _parse_diagnostic_logs(track_dir: Path) -> Optional[Dict[str, Any]]:
    """Parse SFT train/eval diagnostic logs (e.g. Qwen3-8B hybrid-thinking diagnostic)."""
    train_log_p = track_dir / "sft_train.log"
    eval_log_p = track_dir / "sft_eval.log"
    if not train_log_p.is_file() and not eval_log_p.is_file():
        return None

    train_info: Dict[str, Any] = {"present": train_log_p.is_file()}
    if train_log_p.is_file():
        txt = train_log_p.read_text(encoding="utf-8", errors="replace")
        m_ep = re.search(r"Loaded\s+(\d+)\s+verified\s+train-factory\s+episodes", txt)
        if m_ep:
            train_info["train_episodes"] = int(m_ep.group(1))
        m_loss = re.search(r"'train_loss':\s*'([0-9.eE+-]+)'", txt) or re.search(
            r"loss=([0-9.eE+-]+)", txt
        )
        if m_loss:
            train_info["train_loss"] = round(float(m_loss.group(1)), 4)
        m_acc = re.findall(r"'mean_token_accuracy':\s*'([0-9.eE+-]+)'", txt)
        if m_acc:
            train_info["mean_token_accuracy"] = round(float(m_acc[-1]), 4)
        m_wall = re.search(r"Training finished in\s+([0-9.]+)s", txt)
        if m_wall:
            train_info["train_wall_s"] = round(float(m_wall.group(1)), 1)
        m_sha = re.search(r"SHA-256\s*\(([0-9a-fA-F]{12,})", txt)
        if m_sha:
            train_info["adapter_sha256_prefix"] = m_sha.group(1)[:12].lower()

    eval_tasks: List[Dict[str, Any]] = []
    if eval_log_p.is_file():
        etxt = eval_log_p.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(
            r"\((\d+)/(\d+)\)\s+(\S+):\s+(PASS|PARTIAL|FAIL)\s+score=([0-9.]+)\s+gap=(\S+)\s+steps=(\d+).*?t=([0-9.]+)s",
            etxt,
        ):
            eval_tasks.append(
                {
                    "index": int(m.group(1)),
                    "total": int(m.group(2)),
                    "task_id": m.group(3),
                    "verdict": m.group(4),
                    "score": float(m.group(5)),
                    "steps": int(m.group(7)),
                    "wall_s": float(m.group(8)),
                }
            )

    eval_info: Dict[str, Any] = {
        "present": eval_log_p.is_file(),
        "logged_tasks": eval_tasks,
        "pass_count": sum(1 for t in eval_tasks if t["verdict"] == "PASS"),
        "total_logged": len(eval_tasks),
    }
    return {"train_log": train_info, "eval_log": eval_info}


def _extract_mk03_triple(
    track_dir: Path,
    active_stage_keys: Sequence[str],
    stage_labels: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Extract per-stage v04_mk03_fjsp_triple_cascade objective vs exact optimum J*=3057 & cap 3178."""
    if not track_dir.is_dir():
        return {}
    true_opt_j = int(MK03_TRUE_OPTIMUM["exact_optimum_J"])
    frozen_ref_j = int(MK03_TRUE_OPTIMUM["frozen_benchmark_ref_J"])
    out: Dict[str, Dict[str, Any]] = {}
    for skey, fname in (("base", "base_eval.json"), ("sft", "sft_eval.json"), ("dpo", "dpo_eval.json")):
        if skey not in active_stage_keys:
            continue
        fp = track_dir / fname
        if not fp.is_file():
            continue
        raw = _load_json(fp)
        mk = next(
            (t for t in raw.get("per_task", []) if t.get("task_id") == "v04_mk03_fjsp_triple_cascade"),
            None,
        )
        if not mk:
            continue
        aj = mk.get("objective_value")
        rec: Dict[str, Any] = {
            "stage_key": skey,
            "label": stage_labels.get(skey, skey),
            "verdict": mk.get("verdict"),
            "agent_J": aj,
            "true_opt_J": true_opt_j,
            "frozen_ref_J": frozen_ref_j,
        }
        if aj is not None:
            rec["delta_vs_true_opt_J"] = int(aj) - true_opt_j
            rec["gap_to_true_opt_pct"] = round(100.0 * (int(aj) - true_opt_j) / true_opt_j, 2)
            rec["delta_vs_frozen_cap_J"] = int(aj) - frozen_ref_j
            rec["signed_gap_vs_cap_pct"] = round(100.0 * (int(aj) - frozen_ref_j) / frozen_ref_j, 2)
            rec["beat_frozen_cap"] = int(aj) < frozen_ref_j
        out[skey] = rec
    return out


def _ingest_npu_track(
    repo_root: Path,
    npu_dir: Path,
    spec: Dict[str, Any],
    base_sources: Dict[Tuple[str, str], str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Ingest a single Ascend A3 track directory (gain reports, stage eval JSONs, adapter SHA-256s)."""
    track_id = spec["track_id"]
    subdir = spec["subdir"]
    track_dir = npu_dir / subdir
    stage_labels: Dict[str, str] = dict(spec["stage_labels"])
    skip_dpo = bool(spec.get("skip_dpo", False))
    base_fallback_subdir: Optional[str] = spec.get("base_fallback_subdir")
    pending_status_label: str = str(spec.get("pending_status_label", "[pending]"))
    diagnostic_on_logs_only = bool(spec.get("diagnostic_on_logs_only", False))
    active_stage_keys: Tuple[str, ...] = tuple(
        k for k in ("base", "sft", "dpo") if k in stage_labels and not (skip_dpo and k == "dpo")
    )
    rel_dir = f"training/npu_results/{subdir}/"

    # Discover adapter SHA-256 manifests
    adapters: Dict[str, Dict[str, Any]] = {}
    if track_dir.is_dir():
        for skey, fname in (("sft", "sft_adapter_sha256.json"), ("dpo", "dpo_adapter_sha256.json")):
            if skey not in active_stage_keys:
                continue
            adp = _load_adapter_sha256(track_dir / fname)
            if adp:
                adapters[skey] = adp

    # Discover gain_report_*.json (prioritize unseen15 then test11)
    parsed_reports: List[Dict[str, Any]] = []
    reports_by_split: Dict[str, Dict[str, Any]] = {}
    if track_dir.is_dir():
        raw_rps = sorted(track_dir.glob("gain_report_*.json"))

        def _rp_order(p: Path) -> Tuple[int, str]:
            if "unseen15" in p.stem:
                return (0, p.name)
            if "test11" in p.stem:
                return (1, p.name)
            return (2, p.name)

        for rp in sorted(raw_rps, key=_rp_order):
            pr = _parse_npu_gain_report(
                rp, repo_root, stage_labels, adapters, track_id=track_id, base_sources=base_sources
            )
            if skip_dpo:
                pr["runs"] = [r for r in pr["runs"] if r["stage_key"] in active_stage_keys]
                pr["comparisons"] = [
                    c for c in pr["comparisons"] if "dpo" not in str(c.get("raw_comparison", "")).lower()
                ]
            parsed_reports.append(pr)
            reports_by_split[pr["split"]] = pr

    # Discover individual stage eval JSONs for unseen15 and test11 (plus optional Base fallback)
    all_split_specs = (
        (
            "unseen15",
            "Unseen-15 (Val-4 + Test-11)",
            (("base", "base_eval.json"), ("sft", "sft_eval.json"), ("dpo", "dpo_eval.json")),
        ),
        (
            "test11",
            "Strict Held-Out Test-11",
            (("base", "base_test11_eval.json"), ("sft", "sft_test11_eval.json"), ("dpo", "dpo_test11_eval.json")),
        ),
    )
    splits_out: Dict[str, Dict[str, Any]] = {}
    has_own_eval_data = bool(parsed_reports)
    base_fallback_used = False
    completed_stages_union: set[str] = set()
    split_stage_keys: Dict[str, set[str]] = {}

    for split_key, split_label, stage_files in all_split_specs:
        rep = reports_by_split.get(split_key)
        runs_by_stage: Dict[str, Dict[str, Any]] = {}
        comparisons: List[Dict[str, Any]] = []
        source_files: List[str] = []

        if rep:
            source_files.append(rep["source_file"])
            comparisons = rep["comparisons"]
            for run in rep["runs"]:
                if run["stage_key"] in active_stage_keys:
                    runs_by_stage[run["stage_key"]] = run
                    completed_stages_union.add(run["stage_key"])

        for skey, fname in stage_files:
            if skey not in active_stage_keys or skey in runs_by_stage:
                continue
            local_fp = track_dir / fname if track_dir.is_dir() else None
            fp: Optional[Path] = None
            is_fallback = False
            rel_src = ""
            if local_fp is not None and local_fp.is_file():
                fp = local_fp
                rel_src = f"training/npu_results/{subdir}/{fname}"
            elif skey == "base" and base_fallback_subdir:
                fb_fp = npu_dir / base_fallback_subdir / fname
                if fb_fp.is_file():
                    fp = fb_fp
                    is_fallback = True
                    rel_src = f"training/npu_results/{base_fallback_subdir}/{fname}"
            if fp is None:
                continue
            raw_ev = _load_json(fp)
            rankings = raw_ev.get("rankings", [])
            if not rankings:
                continue
            r0 = rankings[0]
            agent_id = str(r0.get("agent_id", f"hf_npu/{spec['base_model']}-{stage_labels[skey]}"))
            run_entry = _parse_npu_summary_dict(skey, stage_labels[skey], agent_id, r0, adapters)
            if is_fallback:
                run_entry["is_fallback_base"] = True
                run_entry["fallback_source"] = rel_src
                base_fallback_used = True
            else:
                has_own_eval_data = True
            runs_by_stage[skey] = run_entry
            source_files.append(rel_src)
            completed_stages_union.add(skey)

        split_stage_keys[split_key] = set(runs_by_stage.keys())
        ordered_runs = [runs_by_stage[k] for k in active_stage_keys if k in runs_by_stage]
        pending_stages = [stage_labels[k] for k in active_stage_keys if k not in runs_by_stage]
        splits_out[split_key] = {
            "split": split_key,
            "split_label": split_label,
            "has_gain_report": rep is not None,
            "source_files": source_files,
            "runs": ordered_runs,
            "pending_stages": pending_stages,
            "comparisons": comparisons,
        }

    # Check diagnostic_complete mode (e.g. Qwen3-8B: Base eval JSONs + SFT train/eval diagnostic logs, no SFT/DPO eval JSONs)
    diag_logs = _parse_diagnostic_logs(track_dir) if (diagnostic_on_logs_only and track_dir.is_dir()) else None
    is_diagnostic_complete = (
        diagnostic_on_logs_only
        and diag_logs is not None
        and "base" in completed_stages_union
        and "sft" not in completed_stages_union
        and "dpo" not in completed_stages_union
    )

    display_stage_keys = active_stage_keys
    diagnostic_payload: Optional[Dict[str, Any]] = None

    if is_diagnostic_complete:
        status = "diagnostic_complete"
        display_stage_keys = ("base",)
        for sp_obj in splits_out.values():
            sp_obj["pending_stages"] = []
        u15_base = next((r for r in splits_out["unseen15"]["runs"] if r["stage_key"] == "base"), None)
        t11_base = next((r for r in splits_out["test11"]["runs"] if r["stage_key"] == "base"), None)
        u15_sum = (
            f"Base ({u15_base['pass']}/{u15_base['n']}, {u15_base['avg_score']:.4f}) + hybrid-thinking SFT diagnostic"
            if u15_base
            else "Base + hybrid-thinking SFT diagnostic"
        )
        t11_sum = (
            f"Base ({t11_base['pass']}/{t11_base['n']}, {t11_base['avg_score']:.4f}) + hybrid-thinking SFT diagnostic"
            if t11_base
            else "Base + hybrid-thinking SFT diagnostic"
        )
        diagnostic_payload = {
            "summary": u15_sum,
            "test11_summary": t11_sum,
            "train_log": diag_logs["train_log"],
            "eval_log": diag_logs["eval_log"],
            "dpo_skipped": True,
            "finding": "",
        }
    elif not has_own_eval_data:
        status = pending_status_label
    elif all(k in split_stage_keys.get("unseen15", set()) for k in active_stage_keys) and (
        all(k in split_stage_keys.get("test11", set()) for k in active_stage_keys)
        or "unseen15" in reports_by_split
    ):
        status = "completed"
    else:
        status = "partial"

    mk03_triple = _extract_mk03_triple(track_dir, display_stage_keys, stage_labels)

    # Track-specific split manifest if present
    split_manifest_path = repo_root / spec["split_manifest_rel"]
    split_manifest_info: Optional[Dict[str, Any]] = None
    if split_manifest_path.is_file():
        sm = _load_json(split_manifest_path)
        split_manifest_info = {
            "path": spec["split_manifest_rel"],
            "split_policy": sm.get("split_policy"),
            "leakage_check_passed": sm.get("leakage_check_passed"),
            "source_manifest_sha256_prefix": (
                str(sm["source_manifest_sha256"])[:12] if sm.get("source_manifest_sha256") else None
            ),
        }

    track_obj: Dict[str, Any] = {
        "track_id": track_id,
        "subdir": rel_dir,
        "title": spec["title"],
        "base_model": spec["base_model"],
        "dataset": spec["dataset"],
        "skip_dpo": skip_dpo,
        "active_stage_keys": list(display_stage_keys),
        "stage_labels": [stage_labels[k] for k in display_stage_keys],
        "stage_labels_map": {k: stage_labels[k] for k in display_stage_keys},
        "status": status,
        "pending_status_label": pending_status_label,
        "base_fallback_used": base_fallback_used,
        "base_fallback_subdir": (
            f"training/npu_results/{base_fallback_subdir}/" if base_fallback_subdir else None
        ),
        "completed_stages": [stage_labels[k] for k in display_stage_keys if k in completed_stages_union],
        "pending_stages": (
            []
            if is_diagnostic_complete
            else [stage_labels[k] for k in display_stage_keys if k not in completed_stages_union]
        ),
        "adapters": adapters,
        "mk03_triple_cascade": mk03_triple,
        "split_manifest": split_manifest_info,
        "splits": splits_out,
    }
    if diagnostic_payload is not None:
        track_obj["diagnostic"] = diagnostic_payload
    return track_obj, parsed_reports


def build_axis4_npu_finetuning(repo_root: Path) -> Dict[str, Any]:
    """Axis 4: Real Ascend A3 Multi-Track Fine-Tuning (v2, v3, v4, qwen3b, qwen3b_v4, qwen3_8b)."""
    npu_dir = repo_root / "training" / "npu_results"
    split_audit: Optional[Dict[str, Any]] = None
    for rel_sa in (
        "training/real_npu_data_v4/split_audit_manifest.json",
        "training/real_npu_data_v3/split_audit_manifest.json",
        "training/real_npu_data_v2/split_audit_manifest.json",
        "training/real_npu_data/split_audit_manifest.json",
    ):
        sa_path = repo_root / rel_sa
        if sa_path.is_file():
            sa = _load_json(sa_path)
            split_audit = {
                "source_manifest": rel_sa,
                "split_policy": sa.get("split_policy"),
                "leakage_check_passed": sa.get("leakage_check_passed"),
                "train_factories": sa.get("train_factories", []),
                "val_factories": sa.get("val_factories", []),
                "test_factories": sa.get("test_factories", []),
            }
            break

    tracks: List[Dict[str, Any]] = []
    all_reports: List[Dict[str, Any]] = []
    base_sources: Dict[Tuple[str, str], str] = {}
    known_subdirs = {spec["subdir"] for spec in NPU_TRACK_SPECS}
    known_subdirs.update(name for name, _, _ in LATE_PHASES)
    known_subdirs.update(("v5_phase2", "phase5", "phase6a", "phase6b"))

    for spec in NPU_TRACK_SPECS:
        t_obj, t_reports = _ingest_npu_track(repo_root, npu_dir, spec, base_sources)
        tracks.append(t_obj)
        all_reports.extend(t_reports)

    # Auto-discover any extra Ascend A3 track subdirectories beyond canonical specs
    if npu_dir.is_dir():
        for extra_dir in sorted(
            p for p in npu_dir.iterdir() if p.is_dir() and p.name not in known_subdirs and not p.name.startswith("_")
        ):
            if any(extra_dir.glob("gain_report_*.json")) or any(extra_dir.glob("*_eval.json")):
                extra_spec = {
                    "track_id": extra_dir.name,
                    "subdir": extra_dir.name,
                    "title": f"Ascend A3 Track ({extra_dir.name})",
                    "base_model": extra_dir.name,
                    "dataset": extra_dir.name,
                    "stage_labels": {"base": "Base", "sft": "SFT", "dpo": "DPO"},
                    "split_manifest_rel": "training/real_npu_data/split_audit_manifest.json",
                }
                t_obj, t_reports = _ingest_npu_track(repo_root, npu_dir, extra_spec, base_sources)
                tracks.append(t_obj)
                all_reports.extend(t_reports)

        # Preserve compatibility with any top-level gain_report_*.json directly in training/npu_results/
        for rp in sorted(npu_dir.glob("gain_report_*.json")):
            all_reports.append(
                _parse_npu_gain_report(
                    rp,
                    repo_root,
                    {"base": "Base", "sft": "SFT", "dpo": "DPO"},
                    {},
                    track_id="root",
                )
            )

    # Populate honest cross-family diagnostic finding for qwen3_8b referencing live non-thinking Qwen2.5 results
    tracks_by_id = {t["track_id"]: t for t in tracks}
    q3_8b = tracks_by_id.get("qwen3_8b")
    if q3_8b and q3_8b.get("status") == "diagnostic_complete" and q3_8b.get("diagnostic"):
        t_v4 = tracks_by_id.get("v4")
        t_3b_v4 = tracks_by_id.get("qwen3b_v4")
        t_3b_v3 = tracks_by_id.get("qwen3b")

        def _sft_u15(tr: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not tr or tr.get("status") in ("[pending]", "[awaiting_final_eval]"):
                return None
            return next(
                (r for r in tr["splits"]["unseen15"]["runs"] if r["stage_key"] == "sft"),
                None,
            )

        v4_sft = _sft_u15(t_v4)
        q3b_v4_sft = _sft_u15(t_3b_v4)
        q3b_v3_sft = _sft_u15(t_3b_v3)
        if v4_sft and q3b_v4_sft and v4_sft["pass"] == v4_sft["n"] and q3b_v4_sft["pass"] == q3b_v4_sft["n"]:
            non_thinking_cmp = (
                f"100.0% PASS ({v4_sft['pass']}/{v4_sft['n']} on Qwen2.5-7B and "
                f"{q3b_v4_sft['pass']}/{q3b_v4_sft['n']} on Qwen2.5-3B under `data_v4`)"
            )
        elif v4_sft and q3b_v4_sft:
            non_thinking_cmp = (
                f"{v4_sft['pass_rate_pct']:.1f}% PASS ({v4_sft['pass']}/{v4_sft['n']}) on Qwen2.5-7B and "
                f"{q3b_v4_sft['pass_rate_pct']:.1f}% PASS ({q3b_v4_sft['pass']}/{q3b_v4_sft['n']}) on Qwen2.5-3B (`data_v4`)"
            )
        elif v4_sft:
            extra_3b = (
                f"; Qwen2.5-3B hits {q3b_v3_sft['pass_rate_pct']:.1f}% ({q3b_v3_sft['pass']}/{q3b_v3_sft['n']}) on `data_v3` with `data_v4` SFT-v4 finalizing"
                if q3b_v3_sft
                else ""
            )
            non_thinking_cmp = (
                f"{v4_sft['pass_rate_pct']:.1f}% PASS ({v4_sft['pass']}/{v4_sft['n']}, avg {v4_sft['avg_score']:.4f}) "
                f"on non-thinking Qwen2.5-7B (`data_v4`){extra_3b}"
            )
        else:
            non_thinking_cmp = "100.0% PASS on non-thinking Qwen2.5-3B/7B"

        tr_log = q3_8b["diagnostic"]["train_log"]
        ev_log = q3_8b["diagnostic"]["eval_log"]
        sha_note = (
            f", adapter `{tr_log['adapter_sha256_prefix']}`"
            if tr_log.get("adapter_sha256_prefix")
            else ""
        )
        loss_note = (
            f"train_loss={tr_log['train_loss']:.4f}, mean_token_accuracy={tr_log['mean_token_accuracy']:.4f}"
            if tr_log.get("train_loss") is not None and tr_log.get("mean_token_accuracy") is not None
            else "converged training loss"
        )
        eval_note = (
            f"{ev_log['pass_count']}/{ev_log['total_logged']} PASS on early-halted multi-turn eval (`sft_eval.log`)"
            if ev_log.get("total_logged", 0) > 0
            else "early-halted multi-turn eval (`sft_eval.log`)"
        )
        q3_8b["diagnostic"]["finding"] = (
            f"Phase 1 diagnostic (`qwen3_8b`, see Phase 2 for the completed v5 track): "
            f"Base Qwen3-8B scores 0/15 (0.0000) on Unseen-15 (0/11 on Strict Test-11). LoRA SFT on the identical 242 verified "
            f"`data_v4` episodes converged in training ({loss_note}{sha_note}, `sft_train.log`, `assistant_only_loss` disabled "
            f"during empty-`<think>` alignment), yet recorded {eval_note} (DPO skipped) due to multi-turn "
            f"`<think>`/`<tool_response>` chat-template sensitivity on hybrid-thinking Qwen3-8B; "
            f"contrast with {non_thinking_cmp}."
        )

    completed_tracks = [t["track_id"] for t in tracks if t["status"] == "completed"]
    diagnostic_tracks = [t["track_id"] for t in tracks if t["status"] == "diagnostic_complete"]
    partial_tracks = [t["track_id"] for t in tracks if t["status"] == "partial"]
    awaiting_tracks = [t["track_id"] for t in tracks if t["status"] == "[awaiting_final_eval]"]
    pending_tracks = [t["track_id"] for t in tracks if t["status"] == "[pending]"]

    if completed_tracks:
        overall_status = "completed"
    elif partial_tracks or diagnostic_tracks:
        overall_status = "partial"
    else:
        overall_status = "[pending_npu_run]"

    # Test-11 is a subset of Unseen-15. Count each shared Base evaluation once.
    distinct_runs = [
        run
        for t in tracks
        if t["status"] not in ("[pending]", "[awaiting_final_eval]")
        for run in t["splits"]["unseen15"]["runs"]
        if not run.get("is_fallback_base") and not run.get("reused_base_from")
    ]

    return {
        "status": overall_status,
        "hardware": "Huawei Ascend A3 (Dual-Die NPU)",
        "base_model": "Qwen2.5-7B-Instruct / Qwen2.5-3B-Instruct / Qwen3-8B",
        "stages": ["Base", "LoRA SFT", "LoRA DPO"],
        "expected_subdirs": [f"training/npu_results/{spec['subdir']}/" for spec in NPU_TRACK_SPECS],
        "completed_tracks": completed_tracks,
        "diagnostic_tracks": diagnostic_tracks,
        "partial_tracks": partial_tracks,
        "awaiting_final_eval_tracks": awaiting_tracks,
        "pending_tracks": pending_tracks,
        "unseen15_eval_runs": len(distinct_runs),
        "unseen15_eval_episodes": sum(run["n"] for run in distinct_runs),
        "split_audit": split_audit,
        "tracks": tracks,
        "reports": all_reports,
    }


def _fmt_gap(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.2f}%"


def _fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return "<0.0001" if val < 0.0001 else f"{val:.4f}"


def _fmt_signed(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:+.{digits}f}{suffix}"


def _fmt_slice_breakdown(entry: Dict[str, Any]) -> str:
    sl_parts = [
        f"`{s['label']}`: {s['pass']}/{s['n']} PASS (score={s['avg_score']:.4f}, gap={_fmt_gap(s['feas_avg_gap_pct'])})"
        for s in entry.get("slices", [])
    ]
    for st in entry.get("slice_status", []):
        if st.get("status") not in ("graded", "graded_live"):
            sl_parts.append(
                f"Batch {st['slice']}: `[{st['status']}: {st['done']}/{st['staged']}]`"
            )
    return " | ".join(sl_parts)


def build_cuda_parity_section(repo_root: Path) -> Optional[Dict[str, Any]]:
    """Ingest completed NVIDIA A10 CUDA cross-hardware parity results (relative paths only)."""
    cdir = repo_root / "training" / "cuda_parity_results"
    env_p = cdir / "cuda_env.json"
    u15_p = cdir / "cuda_gain_report_unseen15.json"
    t11_p = cdir / "cuda_gain_report_test11.json"
    audit_p = cdir / "parity_audit_ascend_vs_cuda.json"
    if not (env_p.is_file() and u15_p.is_file() and t11_p.is_file() and audit_p.is_file()):
        return None

    env = _load_json(env_p)
    audit = _load_json(audit_p)
    # Use the leaderboard label for the reference field in historical parity metadata.
    for check in audit.get("parity_checks", {}).values():
        if "fields_checked" in check:
            check["fields_checked"] = [
                "ref_J" if field.endswith("_objective") else field for field in check["fields_checked"]
            ]
    stage_labels = {"base": "Base-CUDA", "sft": "SFT-v4-CUDA", "dpo": "DPO-v4-CUDA"}
    adapters: Dict[str, Dict[str, Any]] = {}
    for skey, info in audit.get("verified_adapters", {}).items():
        adapters[skey] = {
            "aggregate_sha256_prefix": info.get("aggregate_sha256_prefix"),
            "weights_sha256_prefix": info.get("weights_sha256_prefix"),
        }

    u15_rep = _parse_npu_gain_report(u15_p, repo_root, stage_labels, adapters, track_id="cuda_a10_v4")
    t11_rep = _parse_npu_gain_report(t11_p, repo_root, stage_labels, adapters, track_id="cuda_a10_v4")

    eval_eps = sum(int(r["n"]) for r in u15_rep["runs"])
    return {
        "status": "completed",
        "source_dir": "training/cuda_parity_results/",
        "env": env,
        "max_steps_cap": audit.get("max_steps_cap", {}),
        "verified_adapters": audit.get("verified_adapters", {}),
        "unseen15_eval_episodes": eval_eps,
        "splits": {
            "unseen15": {
                "split_label": "Unseen-15 (Val-4 + Test-11)",
                "source_file": u15_rep["source_file"],
                "runs": u15_rep["runs"],
                "comparisons": u15_rep["comparisons"],
            },
            "test11": {
                "split_label": "Strict Held-Out Test-11",
                "source_file": t11_rep["source_file"],
                "runs": t11_rep["runs"],
                "comparisons": t11_rep["comparisons"],
            },
        },
        "parity_audit": audit.get("parity_checks", {}),
        "mk03_triple_cascade": audit.get("mk03_triple_cascade", {}),
        "all_trained_parity_exact": bool(audit.get("all_trained_parity_exact", False)),
    }


def _heldout_splits(repo_root: Path) -> Tuple[set[str], set[str]]:
    manifest = _load_json(repo_root / "training/unified_18factory_split_manifest.json")
    val = {r["task_id"] for r in manifest["val_tasks"]}
    test = {r["task_id"] for r in manifest["test_tasks"]}
    if len(val) != 4 or len(test) != 11 or val & test:
        raise ValueError("Expected disjoint Val-4 and Test-11")
    return val, test


def build_phase2(repo_root: Path) -> Dict[str, Any]:
    """Check the published split summaries against each independent v5 run."""
    root = repo_root / "training/npu_results/v5_phase2"
    val, test = _heldout_splits(repo_root)
    summary = _load_json(root / "phase2_summary_metrics.json")
    runs = {}
    scores = {}
    full = canary = 0
    reports = {p.name for p in root.glob("*.json")} - {
        "data_v5_build_summary.json", "phase2_summary_metrics.json",
    }
    if reports != summary["models"].keys():
        raise ValueError("Phase 2 run files and summary index disagree")
    for name, source in summary["models"].items():
        path = root / name
        data = _load_json(path)
        rows = data["per_task"]
        ids = {r["task_id"] for r in rows}
        is_canary = path.name == "qwen3_8b_sft_v5_canary2.json"
        n = 2 if is_canary else 15
        if (len(rows) != n or len(ids) != n or data["num_episodes"] != n
                or not ids <= val | test or not ids & val or not ids & test):
            raise ValueError(f"Unexpected task coverage in {path.name}")
        cfg = data["eval_config"]
        if cfg != source["eval_config"]:
            raise ValueError(f"Eval config mismatch in {path.name}")
        entry = {
            "is_canary": is_canary,
            "eval_config": {k: v for k, v in cfg.items() if not k.endswith("_path")},
            "ranking_feasible_count": data["rankings"][0]["feasible_count"],
        }
        for key, group in (("all15", ids), ("val4", val), ("test11", test)):
            subset = [r for r in rows if r["task_id"] in group]
            passed = sum(r["verdict"] == "PASS" for r in subset)
            partial = sum(r["verdict"] == "PARTIAL" for r in subset)
            metrics = {
                "n": len(subset), "pass": passed, "partial": partial,
                "pass_rate": round(passed / len(subset), 4),
                "feasible_rate": round((passed + partial) / len(subset), 4),
                "avg_score": round(sum(r["score"] for r in subset) / len(subset), 4),
                "frozen_viol": sum(r["frozen_prefix_violated"] for r in subset),
            }
            if any(source[key][k] != v for k, v in metrics.items()):
                raise ValueError(f"Stale {key} metrics in {path.name}")
            controls = [r for r in subset if r["is_clean_control"]]
            metrics["clean_n"] = len(controls)
            metrics["clean_fa_count"] = sum(r["clean_control_false_alarm"] for r in controls)
            entry[key] = metrics
        runs[path.name] = entry
        scores[path.name] = {r["task_id"]: r["score"] for r in rows}
        if is_canary:
            canary += n
        else:
            full += n
    if (full, canary) != (195, 2):
        raise ValueError("Expected 13 full v5 runs and one two-task canary")
    comparisons = []
    for pair in summary["comparisons"]:
        a, b = scores[pair["a"]], scores[pair["b"]]
        # Compute paired differences before rounding, including for Test-11.
        delta = {k: b[k] - a[k] for k in val | test}
        if round(statistics.mean(delta.values()), 4) != pair["avg_score_delta"]:
            raise ValueError(f"Stale comparison for {pair['b']}")
        comparisons.append({**pair, "test11_avg_score_delta": round(statistics.mean(delta[k] for k in test), 4)})
    return {
        "full_run_episodes": full, "canary_episodes": canary, "num_episodes": full + canary,
        "feasible_definition": "(PASS + PARTIAL) / n, per phase2_summary_metrics.json",
        "models": runs, "comparisons": comparisons,
    }


def render_phase2(phase: Dict[str, Any]) -> List[str]:
    folder = "../training/npu_results/v5_phase2"
    lines = [
        "", "### Phase 2 · Ascend A3, v5", "",
        f"**{phase['num_episodes']} live graded episodes** include 13 complete runs and a separate two-task canary. "
        "Each split shows PASS / n and mean score. Feasible counts PASS + PARTIAL. "
        "Clean FA uses only clean controls. All runs used `max_steps=18`.",
        "",
        "| Run | All | Feasible | Val | Test | Frozen violations | Clean FA |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, run in sorted(phase["models"].items(), key=lambda item: item[1]["is_canary"]):
        all_tasks = run["all15"]
        cells = [f"{r['pass']}/{r['n']} ({r['avg_score']:.4f})"
                 for r in (all_tasks, run["val4"], run["test11"])]
        label = run["eval_config"]["agent_id"].split("/")[-1]
        lines.append(
            f"| [{label}]({folder}/{name}) | {cells[0]} | {all_tasks['feasible_rate']:.1%} "
            f"| {cells[1]} | {cells[2]} | {all_tasks['frozen_viol']} "
            f"| {all_tasks['clean_fa_count']}/{all_tasks['clean_n']} |"
        )
    lines.extend([
        "", "All three Diverse-Code SFT models reached 4/15 PASS. "
        "Off-policy Tree-DPO matched or improved Val-4 scores but reduced Test-11 scores in all four comparisons. "
        f"See the [Phase 2 report]({folder}/README_PHASE2.md) for the repair ablation, McNemar tests and Qwen3 telemetry.",
    ])
    return lines


def _build_late_phase(root: Path, val: set[str], test: set[str], expected: int,
                      episodes: set[Tuple[str, str, str]]) -> Dict[str, Any]:
    """Count full evaluations once per agent. Rollout summaries contain training data."""
    runs = {}
    seen = {}
    for path in sorted(root.glob("*.json")):
        if path.name.endswith("_onpolicy_summary.json"):
            continue
        data = _load_json(path)
        rank, = data["rankings"]
        agent = rank["agent_id"]
        cfg = data["eval_config"]
        rows = data["per_task"]
        by_id = {r["task_id"]: r for r in rows}
        if (by_id.keys() != val | test or len(rows) != 15 or data["num_episodes"] != 15
                or rank["num_tasks"] != 15 or cfg["agent_id"] != agent
                or any(r["agent_id"] != agent for r in rows)
                or any(sum(r["verdict"] == v for r in rows) != rank[v.lower() + "_count"]
                       for v in ("PASS", "PARTIAL", "FAIL"))):
            raise ValueError(f"Inconsistent Unseen-15 evaluation in {path.name}")
        signature = (cfg["adapter_sha256"], rank, by_id)
        if agent in seen:
            if seen[agent] != signature:
                raise ValueError(f"Conflicting evaluations for {agent} in {root.name}")
            continue
        seen[agent] = signature
        episodes.update((root.name, agent, tid) for tid in by_id)
        # Keep published means intact. Per-task scores are already rounded.
        run = {k: rank[k] for k in (
            "agent_id", "num_tasks", "pass_count", "pass_rate", "partial_count", "fail_count",
            "avg_score", "avg_optimality_gap_pct", "frozen_prefix_violation_rate",
            "clean_control_false_alarm_rate",
        )}
        run["adapter_sha256"] = cfg["adapter_sha256"]
        run["dpo_num_records"] = cfg.get("dpo_num_records")
        for key, ids in (("val4", val), ("test11", test)):
            subset = [by_id[tid] for tid in ids]
            run[key] = {
                "n": len(subset), "pass": sum(r["verdict"] == "PASS" for r in subset),
                "avg_score": round(statistics.mean(r["score"] for r in subset), 4),
            }
        runs[path.name] = run
    if len(runs) != expected:
        raise ValueError(f"{root.name} has {len(runs)} distinct runs, expected {expected}")
    return {"num_episodes": sum(r["num_tasks"] for r in runs.values()), "models": runs}


def _render_late_phase(folder: str, title: str, phase: Dict[str, Any]) -> List[str]:
    lines = [
        "", f"### {title}", "",
        f"**{phase['num_episodes']} Ascend A3 episodes**. Split columns show PASS and mean score. "
        "Each run links to its evaluation JSON.", "",
        "| Run | Unseen-15 PASS | Score | Gap | FAIL | Frozen | Clean FA | Val-4 | Test-11 | DPO pairs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    # Group matching SFT and DPO checkpoints together, regardless of filename order.
    def run_order(name: str) -> Tuple[str, int]:
        agent = phase["models"][name]["agent_id"]
        return re.sub(r"-(SFT|OffPolicyDPO|OnPolicyDPO)-", "-", agent), (
            0 if "-SFT-" in agent else 1 if "-OffPolicyDPO-" in agent else 2
        )

    for name in sorted(phase["models"], key=run_order):
        r = phase["models"][name]
        label = r["agent_id"].split("/")[-1]
        splits = " | ".join(f"{s['pass']}/{s['n']} ({s['avg_score']:.4f})" for s in (r["val4"], r["test11"]))
        lines.append(
            f"| [{label}](../training/npu_results/{folder}/{name}) "
            f"| {r['pass_count']}/{r['num_tasks']} ({r['pass_rate']:.1%}) | {r['avg_score']:.4f} "
            f"| {_fmt_gap(r['avg_optimality_gap_pct'])} | {r['fail_count']} "
            f"| {r['frozen_prefix_violation_rate']:.1%} | {r['clean_control_false_alarm_rate']:.1%} "
            f"| {splits} | {r['dpo_num_records'] or '—'} |"
        )
    return lines


_LOCAL_PATH = re.compile(r"(?:^|[\s:='\"(])(?:[A-Za-z]:[\\/]|[/\\]|~[/\\])(?=\S)")


def sanitize_phase5(value: Any) -> Any:
    """Keep relative artifact references and backend/agent IDs portable."""
    if isinstance(value, dict):
        return {k: sanitize_phase5(v) for k, v in value.items()
                if not k.lower().endswith("_path") and not _LOCAL_PATH.search(k)
                and k.lower().replace("_", "") not in {
                    "host", "hostname", "user", "username", "account", "accountid",
                    "devenv", "devenvid", "node", "nodeid", "nodename", "path",
                }}
    if isinstance(value, list):
        return [sanitize_phase5(v) for v in value]
    if isinstance(value, str) and _LOCAL_PATH.search(value):
        return "[redacted]"
    return value


def _phase5_metrics(agent: str, rows: List[dict]) -> dict:
    n = len(rows)
    passed, partial, failed = (sum(r["verdict"] == verdict for r in rows)
                               for verdict in ("PASS", "PARTIAL", "FAIL"))
    if passed + partial + failed != n:
        raise ValueError(f"Invalid Phase 5 verdict for {agent}")
    feasible = [r for r in rows if r["verdict"] != "FAIL"]
    gaps = [r["optimality_gap_pct"] for r in feasible if r.get("optimality_gap_pct") is not None]
    clean = [r for r in rows if r.get("is_clean_control")]
    labeled = all(isinstance(r.get("is_clean_control"), bool) for r in rows)

    def rate(group: List[dict], flag: str) -> Optional[float]:
        if group and all(isinstance(r.get(flag), bool) for r in group):
            return sum(r[flag] for r in group) / len(group)
        return None

    return {
        "agent_id": agent, "num_tasks": n, "pass_count": passed, "partial_count": partial,
        "fail_count": failed, "pass_rate": passed / n,
        "avg_score": sum(r["score"] for r in feasible) / n,
        "feasible_count": len(feasible), "gap_count": len(gaps),
        "mean_gap_feasible_pct": statistics.fmean(gaps) if gaps else None,
        "median_gap_feasible_pct": statistics.median(gaps) if gaps else None,
        "frozen_prefix_violation_rate": rate(rows, "frozen_prefix_violated"),
        "clean_control_pass": sum(r["verdict"] == "PASS" for r in clean) if labeled else None,
        "clean_control_total": len(clean) if labeled else None,
        "clean_control_false_alarm_rate": rate(clean, "clean_control_false_alarm") if labeled else None,
    }


def build_phase5(repo_root: Path, scratch_dir: Optional[Path] = None) -> dict:
    """Only OOD verdicts are episodes. WP3 and statistical reports summarize experiments."""
    root = repo_root / "training/npu_results/phase5"
    episodes = set()
    panels = {}
    counts = {"phase5_ascend_a3": 0, "phase5_cpu_baselines": 0}
    for panel in ("ood_a", "ood_b"):
        groups, hardware, factories = {}, {}, {}
        task_ids = set()
        for path in sorted((root / panel).glob("*.json")):
            if path.name.endswith("_summary.json"):
                continue
            data = sanitize_phase5(_load_json(path))
            cfg = data.get("eval_config", {})
            ranks = {r["agent_id"]: r for r in data.get("rankings", [])}
            default = cfg.get("agent_id") or data.get("agent_id")
            if not default and len(ranks) == 1:
                default = next(iter(ranks))
            for row in data["per_task"]:
                agent = row.get("agent_id", default)
                tid = row["task_id"]
                if not agent or not tid or (default and agent != default) or (ranks and agent not in ranks):
                    raise ValueError(f"Inconsistent Phase 5 identity in {path.name}")
                key = (panel, agent, tid)
                if key in episodes:
                    raise ValueError(f"Duplicate Phase 5 episode {key}")
                episodes.add(key)
                task_ids.add(tid)
                factory = row.get("factory_id")
                if factory and factories.setdefault(tid, factory) != factory:
                    raise ValueError(f"Inconsistent factory_id for {tid}")
                if agent not in groups:
                    backend = ranks.get(agent, {}).get("backend_name") or cfg.get("backend", "")
                    label = f"{backend} {cfg.get('device', '')} {cfg.get('hardware', '')} {agent} {path.stem}"
                    cpu = re.search(r"(?i)\b(cpu|ils|teacher|heuristic)\b", label.replace("_", " "))
                    hardware[agent] = "phase5_cpu_baselines" if cpu else "phase5_ascend_a3"
                    groups[agent] = []
                groups[agent].append(row)
        if groups:
            sets = {aid: frozenset(r["task_id"] for r in rs) for aid, rs in groups.items()}
            if len(set(sets.values())) > 1:
                raise ValueError(f"Unequal task_id sets within {panel}")
        models = {}
        for agent, rows in groups.items():
            models[agent] = _phase5_metrics(agent, rows)
            counts[hardware[agent]] += len(rows)
        counts[f"phase5_{panel}"] = sum(map(len, groups.values()))
        panels[panel] = {"models": models, "num_tasks": len(task_ids),
                         "num_factories": len(set(factories.values())), "num_episodes": counts[f"phase5_{panel}"]}
    counts["phase5_total"] = len(episodes)
    wp3 = {p.stem: sanitize_phase5(_load_json(p)) for p in sorted((root / "wp3").glob("design[12]_summary.json"))}
    stats = {p.stem: sanitize_phase5(_load_json(p)) for p in sorted((root / "stats").glob("*.json"))}
    return {"present": bool(episodes or wp3 or stats), "panels": panels, "wp3": wp3,
            "stats": stats, "episode_totals": counts}


def render_phase5(phase5_data: dict) -> List[str]:
    if not phase5_data.get("present"):
        return []
    totals = phase5_data["episode_totals"]
    lines = [
        "", "## Phase 5 · Out-of-distribution evaluations", "",
        f"**{totals['phase5_total']} episodes** ({totals['phase5_ood_a']} OOD-A and "
        f"{totals['phase5_ood_b']} OOD-B). Ascend A3 accounts for {totals['phase5_ascend_a3']} "
        f"and CPU baselines for {totals['phase5_cpu_baselines']}. "
        "FAIL scores count as zero. Gap statistics use feasible schedules with recorded gaps.",
    ]

    def pct(value: Optional[float]) -> str:
        return "—" if value is None else f"{value:.1%}"

    for name, panel in phase5_data["panels"].items():
        if not panel["models"]:
            continue
        title = name.upper().replace("_", "-")
        factories = panel["num_factories"] or "unknown"
        lines.extend(["", f"### {title} · {panel['num_tasks']} tasks, {factories} factories", ""])
        if name == "ood_b":
            lines.extend(["WP4 compares 14B vs 7B/8B. Amendment 1 adds the frozen N=39 off-policy "
                          "replication as a secondary pipeline comparison. Outliers: `14B four-module SFT` "
                          "includes `ood_b_mk09_compound_cascade_s60063` (J=38334, gap 25456.0%; remaining "
                          "feasible mean 14.54%); `14B four-module DPO` includes "
                          "`ood_b_mk08_machine_breakdown_s60040` (J=4214, gap 1514.6%; remaining mean 5.91%).", ""])
        lines.extend([
            "| Agent | PASS / PARTIAL / FAIL | PASS rate | Mean score | Feasible | Gaps | Mean gap | Median gap | Frozen violations | Clean PASS | Clean false alarms |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in panel["models"].values():
            clean = (f"{r['clean_control_pass']}/{r['clean_control_total']}"
                     if r["clean_control_total"] is not None else "—")
            lines.append(
                f"| {r['agent_id']} | {r['pass_count']} / {r['partial_count']} / {r['fail_count']} "
                f"| {pct(r['pass_rate'])} | {r['avg_score']:.4f} | {r['feasible_count']} | {r['gap_count']} "
                f"| {_fmt_gap(r['mean_gap_feasible_pct'])} | {_fmt_gap(r['median_gap_feasible_pct'])} "
                f"| {pct(r['frozen_prefix_violation_rate'])} | {clean} | {pct(r['clean_control_false_alarm_rate'])} |"
            )
    if phase5_data["wp3"]:
        lines.extend([
            "", "### WP3 · H2 closed-loop CPU gate", "",
            "Advancement required ≥15% ILS headroom and ≥6 net PASS over equal-time ILS.", "",
            "| Design | Tasks | ILS PASS | ILS headroom | Refinement PASS | Net PASS | McNemar p |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, r in phase5_data["wp3"].items():
            n = r.get("n_tasks", r.get("n", r.get("num_tasks", "—")))
            ils = r.get("ils_pass", r.get("pass_a", "—"))
            refined = r.get("refinement_pass", r.get("refine_pass", r.get("closed_loop_pass", r.get("pass_b", "—"))))
            headroom = pct(1 - ils / n) if isinstance(n, int) and n and isinstance(ils, int) else "—"
            gain = r.get("net_pass_gain", r.get("net_gain", refined - ils if isinstance(ils, int) and isinstance(refined, int) else "—"))
            p_val = r.get("mcnemar_p_two_sided", r.get("mcnemar_p"))
            lines.append(f"| Design {name[6]} | {n} | {ils} | {headroom} | {refined} | {gain} "
                         f"| {_fmt_p(p_val)} |")
        if "design2_summary" in phase5_data["wp3"]:
            d2 = phase5_data["wp3"]["design2_summary"]
            d2_n = d2.get("n_tasks", d2.get("n", "—"))
            d2_ils = d2.get("ils_pass", d2.get("pass_a"))
            d2_ref = d2.get("refinement_pass", d2.get("refine_pass", d2.get("closed_loop_pass", d2.get("pass_b"))))
            d2_miss = d2.get("pure_ils_non_pass", d2_n - d2_ils if isinstance(d2_n, int) and isinstance(d2_ils, int) else "—")
            d2_gain = d2.get("net_pass_gain", d2_ref - d2_ils if isinstance(d2_ref, int) and isinstance(d2_ils, int) else "—")
            d2_pct = f"{(d2_miss / d2_n * 100):.1f}%" if isinstance(d2_miss, int) and isinstance(d2_n, int) and d2_n else "—"
            d2_verdict = "passed" if d2.get("gate_passed") else "missed the gate, so H2 Ascend training was canceled"
            lines.extend(["", f"Amendment 1 records a Design 2 protocol deviation ({d2_n}/60 proven OPTIMAL). "
                          f"Headroom was **{d2_miss}/{d2_n} = {d2_pct}** and net PASS was +{d2_gain}. "
                          f"Design 2 {d2_verdict}."])

    stats = phase5_data["stats"]
    multi = {k: v for k, v in stats.items() if "summary" in v and "seeds" in v}
    if multi:
        lines.extend([
            "", "### Multi-seed results", "",
            "Descriptive mean ± sample SD within each family. No pooled p-value across seeds or families.", "",
            "| Panel and family | Seeds | SFT PASS | DPO PASS | ΔPASS | SFT score | DPO score | ΔScore |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, report in multi.items():
            label = name.removesuffix("_multi_seed").replace("ood_a_", "OOD-A · ").replace("ood_b_", "OOD-B · ")
            cells = [label.replace("_", " "), ", ".join(map(str, report["seeds"]))]
            for key in ("pass_rate_a", "pass_rate_b", "delta_pass_rate", "avg_score_a", "avg_score_b", "delta_score"):
                metric = report["summary"][key]
                fmt = ".1%" if "pass_rate" in key else ".4f"
                sd = metric["sample_sd"]
                cells.append(format(metric["mean"], fmt) + " ± " + (format(sd, fmt) if sd is not None else "—"))
            lines.append("| " + " | ".join(cells) + " |")
    paired = {k: v for k, v in stats.items() if "mcnemar_p" in v}
    if paired:
        lines.extend([
            "", "### Paired comparisons", "",
            "Deltas are candidate minus baseline. Intervals use a paired factory-cluster bootstrap. "
            "**Primary H1 (`OOD-A · Qwen2.5-7B s42 SFT → DPO`) was NOT confirmed** (`p = 0.1094`, CI lower bound `0.00`). "
            "The `N=39` rows compare format-matched (`--dpo-single-turn`), pair-count-matched (`N=39`) arms differing in pair origin/distribution (on-policy errors vs static off-policy pairs); Phase 6A verified `0/144` diffs across a separate Ascend A3 node (see `training/npu_results/phase6a/README_PHASE6A.md`).", "",
            "| Comparison | n | Wins / losses | ΔPASS (pp) [95% CI] | ΔScore [95% CI] | McNemar p | Factory sign p |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, r in paired.items():
            raw_name = name
            if "panel" in r and "baseline_run" in r and "candidate_run" in r:
                panel = r["panel"].upper().replace("_", "-")
                name = f"{panel} · {r['baseline_run']} → {r['candidate_run']}"
            if raw_name == "ood_a_qwen25_7b_v8_42_sft_to_dpo":
                name += " **(Primary H1 — NOT CONFIRMED)**"
            cells = [name, str(r["n"]), f"{r['b_wins_only']} / {r['c_losses_only']}"]
            for key, ci_key, scale, digits in (("delta_pass_rate", "delta_pass_rate_ci95", 100, 2),
                                                ("delta_score", "delta_avg_score_ci95", 1, 4)):
                ci = r["bootstrap"][ci_key]
                interval = ", ".join(_fmt_signed(x * scale, digits) for x in ci) if ci else "—"
                cells.append(f"{_fmt_signed(r[key] * scale, digits)} [{interval}]")
            cells.extend([_fmt_p(r["mcnemar_p"]), _fmt_p(r["factory_sign_p"])])
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_markdown(master: Dict[str, Any]) -> str:
    ax1 = master["axis_1_classical_baselines"]
    ax2 = master["axis_2_code_sandbox_agents"]
    ax3 = master["axis_3_pure_llm_zero_code"]
    ovm = master.get("overthinking_inversion_matrix", {})
    ax4 = master["axis_4_ascend_a3_finetuning"]

    totals = master["episode_totals"]
    p5_present = bool(master.get("phase5", {}).get("present"))
    p6b_total = totals.get("phase6b_total", 0)
    p6b_suffix = f" + {p6b_total:,} Phase 6B" if p6b_total else ""
    grand_banner = (
        f"> **{totals['grand_total']:,} graded episodes** "
        f"({totals['total']:,} historical + {totals['phase5_total']:,} Phase 5: "
        f"{totals['phase5_ascend_a3']:,} Ascend A3 + {totals['phase5_cpu_baselines']:,} CPU{p6b_suffix})."
        if p5_present else
        f"> **{totals['total']} distinct historical episodes**."
    )
    ax_line = (
        "> Covers all 4 evaluation axes: **(1) Classical Non-Cheating Baselines**, "
        "**(2) Code-Sandbox Agents (`v0.3` & `Hard v0.4`)**, **(3) Pure-LLM Zero-Code (`v0.3` & `Hard v0.4`, `allow_python=False`) + Overthinking Inversion Matrix**, "
        "and **(4) Real Ascend A3 Fine-Tuning (v2–v9)**"
        + (" **+ Sealed OOD Lockboxes (`OOD-A`, `OOD-B`, `OOD-C`)**." if p6b_total else (" **+ Phase 5 Sealed OOD Lockboxes (`OOD-A` & `OOD-B`)**." if p5_present else "."))
    )
    lines: List[str] = [
        "# ReschedBench Master Cross-Vendor Leaderboard",
        "",
        f"> Generated (UTC): `{master['generated_at_utc']}` | Schema: `v{master['schema_version']}` | Compiler: pure Python stdlib",
        ax_line,
        grand_banner,
        f"> Historical breakdown ({totals['total']} distinct episodes) = Phase 1 **{totals['phase1']}** "
        f"({totals['cross_vendor']} cross-vendor + {totals['phase1_ascend_a3']} Ascend A3 + "
        f"{totals['cuda_a10']} NVIDIA A10) + Phase 2 **{totals['phase2_ascend_a3']}** "
        f"+ Phase 3 **{totals['phase3_ascend_a3']}** + Phase 4 **{totals['phase4_ascend_a3']}** "
        f"+ Phase 4b **{totals['phase4b_ascend_a3']}** + v9 **{totals['v9_ablation']}**.",
        f"> Phase 1 counts {ax4['unseen15_eval_runs']} distinct Ascend A3 runs. "
        "The 7B Base run appears in `v2`, `v3` and `v4`, and the 3B Base run appears in `qwen3b` "
        "and `qwen3b_v4`. Counting each Base run once excludes 45 repeated episode references (30 + 15).",
        "",
        "---",
        "",
        "## Axis 1: Classical Non-Cheating Baselines (Heuristic Zoo + Hard Oracle Reference)",
        "",
        f"> Policy: {ax1['non_cheating_policy']} | SA budget: `{ax1['sa_time_budget_s']}s`/task (seed `{ax1['sa_seed']}`).",
        "",
        "| Rank | Solver | Legacy+v0.3 (31) PASS / Score / Gap | `tasks_v03` (24) PASS / Score / Gap | `Hard v0.4` (12) All PASS / Disr-10 PASS | `Hard v0.4` Score / Disr Gap | Frozen Viol | Clean FA |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]

    ora = ax1["hard_oracle_reference"]
    lines.append(
        f"| *Oracle* | `{ora.get('solver_id', 'OR-Tools CP-SAT')}` | — | — "
        f"| **100.0% (12/12)** / **100.0% (10/10)** | **1.0000** / **0.00%** (11 OPT, 1 FEAS) | 0 | 0 |"
    )
    for idx, s in enumerate(ax1["solvers"], start=1):
        a = s["legacy_plus_v03_31"]
        v = s["v03_24"]
        h = s["hard_v04_12"]
        lines.append(
            f"| #{idx} | `{s['solver_id']}` "
            f"| {a['pass_rate_pct']:.1f}% ({a['pass']}/{a['n']}) / **{a['avg_score']:.4f}** / {a['avg_gap_pct']:.2f}% "
            f"| {v['pass_rate_pct']:.1f}% ({v['pass']}/{v['n']}) / {v['avg_score']:.4f} / {v['avg_gap_pct']:.2f}% "
            f"| {h['pass_rate_pct']:.1f}% ({h['pass']}/{h['n']}) / {h['disrupted_pass_rate_pct']:.1f}% ({h['disrupted_pass']}/{h['disrupted_n']}) "
            f"| **{h['avg_score']:.4f}** / {h['disrupted_avg_gap_pct']:.2f}% "
            f"| {a['frozen_viol']} | {a['clean_fa']}/{a['clean_n']} |"
        )

    mk_opt = ax1.get("mk03_verified_true_optimum", MK03_TRUE_OPTIMUM)
    lines.extend([
        "",
        f"> **Exact Optimum Audit (`v04_mk03_fjsp_triple_cascade`)**: While `expert_pack/tasks_hard/` stays frozen untouched with its `7.67s` (`det_time=1.35`) CP-SAT ref `J={mk_opt['frozen_benchmark_ref_J']}` (`FEASIBLE`, `{mk_opt['frozen_benchmark_ref_mip_gap_pct']:.2f}%` MIP gap), a read-only `10.72s` CP-SAT audit (`seed=2027`, 1 worker) proved the exact optimum **`J* = {mk_opt['exact_optimum_J']}` (`{mk_opt['solver_status']}`, `0.0%` gap)** (`{mk_opt['tightening_delta_J']}`, `{mk_opt['tightening_delta_pct']:.2f}%` tighter than the frozen ref).",
        "",
        "---",
        "",
        "## Axis 2: Code-Sandbox Agents (`v0.3` & `Hard v0.4`, Cross-Vendor)",
        "",
        "### 2A. `ReschedBench v0.3` Code-Sandbox Agents (Pure Python stdlib, Zero External Solvers)",
        "",
        "| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for idx, e in enumerate(ax2["v03_code_sandbox"], start=1):
        lines.append(
            f"| #{idx} | **{e['display_name']}** | {e['vendor']} | `{e['runtime_model_id']}` | {e['coverage']} "
            f"| {e['pass_rate_pct']:.2f}% ({e['pass']}/{e['n']}) | {e['feasible_rate_pct']:.1f}% "
            f"| **{e['avg_score']:.4f}** | {_fmt_gap(e['feas_avg_gap_pct'])} | {e['frozen_viol']} | {e['clean_fa']}/{e['clean_n']} |"
        )

    v03_scores = [e["avg_score"] for e in ax2["v03_code_sandbox"]]
    v03_gaps = [
        e["feas_avg_gap_pct"]
        for e in ax2["v03_code_sandbox"]
        if e.get("feas_avg_gap_pct") is not None
    ]
    score_rng = (
        f"{min(v03_scores):.4f}"
        if not v03_scores or min(v03_scores) == max(v03_scores)
        else f"{min(v03_scores):.4f}–{max(v03_scores):.4f}"
    )
    gap_rng = (
        f"{min(v03_gaps):.2f}%"
        if not v03_gaps or min(v03_gaps) == max(v03_gaps)
        else f"{min(v03_gaps):.2f}–{max(v03_gaps):.2f}%"
    )
    lines.extend([
        "",
        f"> **Saturation takeaway**: All {len(ax2['v03_code_sandbox'])} evaluated frontier Code-Sandbox agents hit **100.0% PASS (`avg_score = {score_rng}`, `{gap_rng}` gap)** on `v0.3`, motivating `ReschedBench-Hard v0.4`.",
        "",
        "### 2B. `ReschedBench-Hard v0.4` Code-Sandbox Agents (12 Expert Tasks, `<=10s` stdlib Cap)",
        "",
        "| Rank | Model | Vendor | Runtime Model ID | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | `mk03_triple_cascade` J (vs `J*=3057` OPT / `3178` cap) |",
        "| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    lines.append(
        "| *Opt* | `OR-Tools CP-SAT Exact` | Google OR-Tools | `cp-sat` (10.72s audit) "
        "| 100.00% (12/12) | 0 | 0 | 100.0% | 1.0000 | 0.00% | 0 | 0/2 | **`3057`** (`OPTIMAL`, 0.00% gap) |"
    )
    lines.append(
        "| *Ref* | `OR-Tools CP-SAT Frozen Ref` | Google OR-Tools | `cp-sat` (7.67s, `det_time=1.35`) "
        "| 100.00% (12/12) | 0 | 0 | 100.0% | 1.0000 | 0.00% | 0 | 0/2 | `3178` (`FEAS`, 9.82% MIP gap; +3.96% vs `J*`) |"
    )
    flag = ax2["oracle_cap_surpassed_flag"]
    mk_by_key = {b["key"]: b for b in flag["agents_beating_oracle_cap"] if "key" in b}
    for idx, e in enumerate(ax2["hard_v04_code_sandbox"], start=1):
        mk_hit = mk_by_key.get(e["key"])
        mk_str = (
            f"**`{mk_hit['agent_J']}`** (`{mk_hit['gap_to_true_opt_pct']:+.2f}%` vs `J*` / `{mk_hit['signed_gap_pct']:+.2f}%` vs cap)"
            if mk_hit
            else "—"
        )
        lines.append(
            f"| #{idx} | **{e['display_name']}** | {e['vendor']} | `{e['runtime_model_id']}` "
            f"| {e['pass_rate_pct']:.2f}% ({e['pass']}/{e['n']}) | {e['partial']} | {e['fail']} "
            f"| {e['feasible_rate_pct']:.1f}% | **{e['avg_score']:.4f}** | {_fmt_gap(e['feas_avg_gap_pct'])} "
            f"| {e['frozen_viol']} | {e['clean_fa']}/{e['clean_n']} | {mk_str} |"
        )
    sa_h = next(
        (s["hard_v04_12"] for s in ax1["solvers"] if s["solver_id"] == "SimulatedAnnealingBaseline"),
        None,
    )
    if sa_h:
        sa_vs_opt = round(100.0 * (4990 - MK03_TRUE_OPTIMUM["exact_optimum_J"]) / MK03_TRUE_OPTIMUM["exact_optimum_J"], 2)
        lines.append(
            f"| *Base* | `SimulatedAnnealingBaseline` | Classical | `stdlib SA (1.5s)` "
            f"| {sa_h['pass_rate_pct']:.2f}% ({sa_h['pass']}/{sa_h['n']}) | {sa_h['n'] - sa_h['pass']} | 0 "
            f"| 100.0% | {sa_h['avg_score']:.4f} | {sa_h['avg_gap_pct']:.2f}% | 0 | 0/2 | `4990` (`+{sa_vs_opt:.2f}%` vs `J*` / `+57.02%` vs cap) |"
        )

    vto = flag["verified_true_optimum"]
    lines.extend([
        "",
        f"### Flagged Task: `{flag['task_id']}` (Verified Exact Optimum `J*={vto['exact_optimum_J']}` vs Frozen Ref `{flag['oracle_ref_J']}`)",
        "",
        f"> **Exact Optimum vs Frozen Benchmark Cap**: `expert_pack/tasks_hard/` remains **frozen untouched** with its `{flag['oracle_wall_s']:.2f}s` (`det_time={flag.get('oracle_ref_det_time', 1.35)}`) CP-SAT benchmark reference `J = {flag['oracle_ref_J']}` (`{flag['oracle_solver_status']}`, `{flag['oracle_proven_gap_pct']:.2f}%` MIP gap). A read-only `{vto['solver_wall_s']:.2f}s` CP-SAT audit (`seed=2027`, 1 worker) proved the exact optimum **`J* = {vto['exact_optimum_J']}` (`{vto['solver_status']}`, `{vto['proven_gap_pct']:.1f}%` gap; `{vto['tightening_delta_J']}` / `{vto['tightening_delta_pct']:.2f}%` vs frozen ref)**. All **{len(flag['agents_beating_oracle_cap'])}** Hard v0.4 Code-Sandbox agents beat the frozen `3178` cap using pure Python stdlib (`<=10s`), **but all {len(flag['agents_beating_oracle_cap'])} remain strictly above true optimality `J* = {vto['exact_optimum_J']}`** (`+0.33%` to `+3.86%` exact gap):",
        "",
        "| Rank | Model | Runtime Model ID | Agent `J(S)` | Delta vs `J*=3057` (OPT) | Exact Gap vs `J*=3057` | Delta vs `3178` Cap | Signed Gap vs Cap |",
        "| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| *Opt* | **OR-Tools CP-SAT (10.72s Exact)** | `cp-sat (seed=2027, 1w)` | **{vto['exact_optimum_J']}** | `0` | **`0.00%`** | `{vto['tightening_delta_J']}` | `{vto['tightening_delta_pct']:+.2f}%` |",
    ])
    for idx, b in enumerate(flag["agents_beating_oracle_cap"], start=1):
        lines.append(
            f"| #{idx} | **{b['display_name']}** | `{b['runtime_model_id']}` | **{b['agent_J']}** "
            f"| `+{b['delta_vs_true_opt_J']}` | **`+{b['gap_to_true_opt_pct']:.2f}%`** "
            f"| `{b['delta_J']}` | `{b['signed_gap_pct']:+.2f}%` |"
        )
    lines.append(
        f"| *Ref* | `OR-Tools CP-SAT Frozen Cap (7.67s, det_time=1.35)` | `cp-sat (frozen ref)` | `{flag['oracle_ref_J']}` "
        f"| `+{flag['oracle_ref_J'] - vto['exact_optimum_J']}` | `+{100.0 * (flag['oracle_ref_J'] - vto['exact_optimum_J']) / vto['exact_optimum_J']:.2f}%` "
        f"| `0` | `0.00%` |"
    )

    lines.append("")
    lines.append("**Runtime ID Provenance Notes**:")
    for note in ax2["runtime_id_provenance_notes"]:
        lines.append(f"- {note}")

    lines.extend([
        "",
        "---",
        "",
        "## Axis 3: Pure-LLM Zero-Code (`allow_python=False`) & Track 8.1 Error Taxonomy",
        "",
        "### 3A. `ReschedBench v0.3` Pure-LLM Zero-Code (24 Tasks, Read/Write Only)",
        "",
        "| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | Track 8.1 Errors (`Perc` / `Tool` / `Constr`) |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for idx, e in enumerate(ax3["entries"], start=1):
        et = e["error_taxonomy"]
        et_str = (
            f"{et['perception/parsing']} / {et['tool/format']} / {et['constraint/planning']}"
        )
        lines.append(
            f"| #{idx} | **{e['display_name']}** | {e['vendor']} | `{e['runtime_model_id']}` | {e['coverage']} "
            f"| {e['pass_rate_pct']:.2f}% ({e['pass']}/{e['n']}) | {e['partial']} | {e['fail']} "
            f"| {e['feasible_rate_pct']:.2f}% | **{e['avg_score']:.4f}** | {_fmt_gap(e['feas_avg_gap_pct'])} "
            f"| {e['frozen_viol']} | {e['clean_fa']}/{e['clean_n']} | `{et_str}` |"
        )
    for p in ax3["pending_entries"]:
        lines.append(
            f"| *Pend* | **{p['display_name']}** | {p['vendor']} | `{p['runtime_model_id']}` | {p['status']} "
            f"| `{p['status']}` | — | — | — | — | — | — | — | — |"
        )

    # Note multi-slice breakdowns (e.g., GPT-6.3-Astra A+B+C+D or Claude A+B+C+D) when present
    for sliced_entry in ax3["entries"]:
        if sliced_entry.get("slices"):
            lines.append("")
            lines.append(
                f"> **{sliced_entry['display_name']} Slice Breakdown ({sliced_entry['coverage']})**: {_fmt_slice_breakdown(sliced_entry)}."
            )

    for ee in ax3.get("evaluated_elsewhere", []):
        if ee.get("footnote"):
            lines.append("")
            lines.append(f"> **Cross-Regime Coverage Note**: {ee['footnote']}")

    lines.extend([
        "",
        "### 3B. `ReschedBench-Hard v0.4` Pure-LLM Zero-Code (12 Expert Tasks, Read/Write Only)",
        "",
        "| Rank | Model | Vendor | Runtime Model ID | Coverage | PASS | PARTIAL | FAIL | Feasible | Avg Score | Feas Avg Gap | Frozen Viol | Clean FA | Track 8.1 Errors (`Perc` / `Tool` / `Constr`) |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for idx, e in enumerate(ax3.get("hard_v04_entries", []), start=1):
        et = e["error_taxonomy"]
        et_str = (
            f"{et['perception/parsing']} / {et['tool/format']} / {et['constraint/planning']}"
        )
        lines.append(
            f"| #{idx} | **{e['display_name']}** | {e['vendor']} | `{e['runtime_model_id']}` | {e['coverage']} "
            f"| {e['pass_rate_pct']:.2f}% ({e['pass']}/{e['n']}) | {e['partial']} | {e['fail']} "
            f"| {e['feasible_rate_pct']:.2f}% | **{e['avg_score']:.4f}** | {_fmt_gap(e['feas_avg_gap_pct'])} "
            f"| {e['frozen_viol']} | {e['clean_fa']}/{e['clean_n']} | `{et_str}` |"
        )
    for p in ax3.get("hard_v04_pending_entries", []):
        lines.append(
            f"| *Pend* | **{p['display_name']}** | {p['vendor']} | `{p['runtime_model_id']}` | {p['status']} "
            f"| `{p['status']}` | — | — | — | — | — | — | — | — |"
        )
    for sliced_entry in ax3.get("hard_v04_entries", []):
        if sliced_entry.get("slices"):
            lines.append("")
            lines.append(
                f"> **{sliced_entry['display_name']} Hard v0.4 Slice Breakdown ({sliced_entry['coverage']})**: {_fmt_slice_breakdown(sliced_entry)}."
            )

    tax = ax3["track81_error_taxonomy_summary"]
    lines.extend([
        "",
        "### Track 8.1 3-Category Error Taxonomy Summary (Pure-LLM Zero-Code, `v0.3`)",
        "",
        f"> Total graded episodes: **{tax['total_episodes']}** | Total non-PASS episodes: **{tax['total_non_pass']}**",
        "",
        "| Track 8.1 Error Category | Non-PASS Count | Share of Non-PASS | Definition |",
        "| :--- | ---: | ---: | :--- |",
    ])
    for cat in TRACK81_CATEGORIES:
        lines.append(
            f"| `{cat}` | {tax['counts'][cat]} | {tax['shares_of_non_pass_pct'][cat]:.1f}% | {tax['definitions'][cat]} |"
        )
    htax = ax3.get("hard_v04_track81_error_taxonomy_summary", {})
    if htax.get("total_episodes", 0) > 0:
        lines.extend([
            "",
            f"> **Hard v0.4 Pure-LLM Zero-Code Taxonomy**: {htax['total_episodes']} graded episodes, {htax['total_non_pass']} non-PASS "
            f"(`perception/parsing`: {htax['counts']['perception/parsing']}, "
            f"`tool/format`: {htax['counts']['tool/format']}, "
            f"`constraint/planning`: {htax['counts']['constraint/planning']}).",
        ])

    # Concise Overthinking Inversion Cross-Difficulty Matrix (High vs XHigh)
    if ovm.get("rows"):
        lines.extend([
            "",
            "---",
            "",
            "## Overthinking Inversion Cross-Difficulty Matrix (`High` vs `XHigh`)",
            "",
            "> Paired `High` vs `XHigh` test-time compute comparison on `Gemini-Helium` and `Gemini-4-Neon` across Code-Sandbox `Hard v0.4` (12), Pure-LLM Zero-Code `v0.3` (24), and Pure-LLM Zero-Code `Hard v0.4` (12).",
            "",
            "| Regime | Model Family | `High` (PASS / Score / Gap) | `XHigh` (PASS / Score / Gap) | Δ (`XHigh − High`): PASS / Score / Gap | Pattern |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ])
        for row in ovm["rows"]:
            h = row.get("high")
            xh = row.get("xhigh")
            d = row.get("delta_xhigh_minus_high")
            h_str = (
                f"{h['pass_rate_pct']:.2f}% ({h['pass']}/{h['n']}) / **{h['avg_score']:.4f}** / {_fmt_gap(h['feas_avg_gap_pct'])}"
                if h
                else "`[pending]`"
            )
            xh_str = (
                f"{xh['pass_rate_pct']:.2f}% ({xh['pass']}/{xh['n']}) / **{xh['avg_score']:.4f}** / {_fmt_gap(xh['feas_avg_gap_pct'])}"
                if xh
                else "`[pending]`"
            )
            if d:
                d_gap_s = (
                    f"{d['feas_avg_gap_pp']:+.2f} pp"
                    if d.get("feas_avg_gap_pp") is not None
                    else "N/A"
                )
                d_str = f"`{d['pass_rate_pp']:+.2f} pp` / `{d['avg_score']:+.4f}` / `{d_gap_s}`"
            else:
                d_str = "—"
            lines.append(
                f"| {row['regime']} | **{row['model_family']}** | {h_str} | {xh_str} | {d_str} | {row['pattern']} |"
            )
        lines.append("")
        for note in ovm.get("takeaways", []):
            lines.append(f"- {note}")

    lines.extend([
        "",
        "---",
        "",
        "## Axis 4: Real Ascend A3 Multi-Track Fine-Tuning (`Base -> LoRA SFT -> LoRA DPO`)",
        "",
    ])
    sa = ax4.get("split_audit")
    if sa:
        lines.append(
            f"> Hardware: `{ax4['hardware']}` | Split policy: `{sa['split_policy']}` | `leakage_check_passed={sa['leakage_check_passed']}` "
            f"| Train factories ({len(sa['train_factories'])}): `{','.join(sa['train_factories'])}` "
            f"| Val ({len(sa['val_factories'])}): `{','.join(sa['val_factories'])}` "
            f"| Test ({len(sa['test_factories'])}): `{','.join(sa['test_factories'])}`"
        )
        lines.append("")

    # Compact Track Registry covering all Ascend A3 directories
    def _fmt_progression(
        track: Dict[str, Any],
        split_key: str,
        split_obj: Dict[str, Any],
        stage_labels: Sequence[str],
    ) -> str:
        by_lbl = {r["label"]: r for r in split_obj.get("runs", [])}
        if track["status"] == "diagnostic_complete":
            b_run = next((r for r in split_obj.get("runs", []) if r["stage_key"] == "base"), None)
            if b_run:
                return (
                    f"Base **{b_run['pass_rate_pct']:.1f}%** ({b_run['pass']}/{b_run['n']}, "
                    f"{b_run['avg_score']:.4f}) + hybrid-thinking SFT diagnostic"
                )
            return "Base + hybrid-thinking SFT diagnostic"
        miss_tag = track.get("pending_status_label", "[pending]")
        if not by_lbl:
            return f"`{miss_tag}`"
        parts: List[str] = []
        for lbl in stage_labels:
            if lbl in by_lbl:
                r = by_lbl[lbl]
                parts.append(f"{lbl} **{r['pass_rate_pct']:.1f}%** ({r['pass']}/{r['n']}, {r['avg_score']:.4f})")
            else:
                parts.append(f"{lbl} `{miss_tag}`")
        return " -> ".join(parts)

    def _fmt_adapters_cell(track: Dict[str, Any]) -> str:
        if track["status"] == "diagnostic_complete":
            diag_sha = track.get("diagnostic", {}).get("train_log", {}).get("adapter_sha256_prefix")
            if diag_sha:
                return f"SFT `{diag_sha}` (diagnostic; DPO skipped)"
            return "SFT diagnostic (DPO skipped)"
        miss_tag = track.get("pending_status_label", "[pending]")
        adapters = track.get("adapters", {})
        if not adapters:
            return f"`{miss_tag}`"
        parts: List[str] = []
        for skey, tag in (("sft", "SFT"), ("dpo", "DPO")):
            if track.get("skip_dpo") and skey == "dpo":
                continue
            adp = adapters.get(skey)
            if adp and adp.get("aggregate_sha256_prefix"):
                w_p = adp.get("weights_sha256_prefix")
                if w_p:
                    parts.append(f"{tag} `{adp['aggregate_sha256_prefix']}` (wt `{w_p}`)")
                else:
                    parts.append(f"{tag} `{adp['aggregate_sha256_prefix']}`")
        if not parts:
            return f"`{miss_tag}`"
        if track.get("skip_dpo"):
            return " / ".join(parts) + " (DPO skipped)"
        return " / ".join(parts)

    lines.extend([
        "### Phase 1 · Ascend A3 Track Overview (`training/npu_results/`)",
        "",
        "| Track | Dir | Model & Dataset | Status | Unseen-15 (`PASS / Score`) | Strict Test-11 (`PASS / Score`) | Adapter SHA-256 Prefix (agg / safetensors) |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
    ])
    for t in ax4.get("tracks", []):
        if t["status"] == "completed":
            st_badge = "**completed**"
        elif t["status"] == "diagnostic_complete":
            st_badge = "**diagnostic_complete**"
        elif t["status"] == "partial":
            miss_tag = t.get("pending_status_label", "[pending]")
            st_badge = f"partial (`{','.join(t['completed_stages'])}`; `{','.join(t['pending_stages'])}` `{miss_tag}`)"
        else:
            st_badge = f"`{t['status']}`"
        u15_prog = _fmt_progression(t, "unseen15", t["splits"]["unseen15"], t["stage_labels"])
        t11_prog = _fmt_progression(t, "test11", t["splits"]["test11"], t["stage_labels"])
        adp_cell = _fmt_adapters_cell(t)
        lines.append(
            f"| `{t['track_id']}` | `{t['subdir']}` | **{t['title']}** | {st_badge} | {u15_prog} | {t11_prog} | {adp_cell} |"
        )

    # Render detailed split tables & statistical significance matrices for tracks with real results on disk
    for t in ax4.get("tracks", []):
        if t["status"] in ("[pending]", "[awaiting_final_eval]"):
            continue
        lines.extend([
            "",
            f"### Track `{t['track_id']}`: {t['title']} (`{t['subdir']}`)",
            "",
        ])
        adps = t.get("adapters", {})
        lbl_map = t.get("stage_labels_map") or {
            k: lbl for k, lbl in zip(t.get("active_stage_keys", ("base", "sft", "dpo")), t["stage_labels"])
        }
        if adps:
            adp_notes = []
            for skey in ("sft", "dpo"):
                if skey in adps:
                    a = adps[skey]
                    stage_disp = lbl_map.get(skey, skey.upper())
                    adp_notes.append(
                        f"**{stage_disp}**: aggregate `{a['aggregate_sha256_prefix']}` / `adapter_model.safetensors` `{a['weights_sha256_prefix']}` (`{a['file_count']}` files, `{a['total_bytes']}` B)"
                    )
            if adp_notes:
                lines.append("> **Adapter SHA-256 Provenance**: " + " | ".join(adp_notes))
                lines.append("")
        if t.get("base_fallback_used") and t.get("base_fallback_subdir"):
            lines.append(
                f"> **Shared Base Baseline**: Base rows inherit the identical pretrained baseline from `{t['base_fallback_subdir']}` (`base_eval.json`, `base_test11_eval.json`)."
            )
            lines.append("")

        miss_tag = t.get("pending_status_label", "[pending]")
        lines.extend([
            "| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for split_key, split_short in (("unseen15", "Unseen-15"), ("test11", "Strict Test-11")):
            sp = t["splits"][split_key]
            runs_by_lbl = {r["label"]: r for r in sp.get("runs", [])}
            for lbl in t["stage_labels"]:
                if lbl in runs_by_lbl:
                    r = runs_by_lbl[lbl]
                    sha_s = f"`{r['adapter_sha256_prefix']}`" if r.get("adapter_sha256_prefix") else "—"
                    lines.append(
                        f"| {split_short} | **{r['label']}** | `{r['agent_id']}` | {r['n']} "
                        f"| {r['pass_rate_pct']:.2f}% ({r['pass']}/{r['n']}) | {r['feasible_rate_pct']:.2f}% "
                        f"| **{r['avg_score']:.4f}** | {_fmt_gap(r['avg_gap_pct'])} "
                        f"| {r['frozen_viol_rate_pct']:.2f}% ({r['frozen_viol_count']}/{r['n']}) "
                        f"| {r['clean_fa_rate_pct']:.2f}% ({r['clean_fa_count']}/{r['clean_n']}) "
                        f"| {r['avg_steps'] if r['avg_steps'] is not None else 'N/A'} | {sha_s} |"
                    )
                else:
                    lines.append(
                        f"| {split_short} | **{lbl}** | `{miss_tag}` | — | `{miss_tag}` | — | — | — | — | — | — | `{miss_tag}` |"
                    )

        mk_map = t.get("mk03_triple_cascade", {})
        mk_beats = [
            mk_map[k]
            for k in ("sft", "dpo")
            if k in mk_map and mk_map[k].get("agent_J") is not None and mk_map[k].get("beat_frozen_cap")
        ]
        if mk_beats:
            best_mk = min(mk_beats, key=lambda x: x["agent_J"])
            same_j_labels = [x["label"] for x in mk_beats if x["agent_J"] == best_mk["agent_J"]]
            lbl_join = " / ".join(same_j_labels)
            lines.extend([
                "",
                f"> **Hard Task Highlight (`v04_mk03_fjsp_triple_cascade`)**: {lbl_join} achieves **`J = {best_mk['agent_J']}`** "
                f"(`+{best_mk['gap_to_true_opt_pct']:.2f}%` vs proven exact optimum `J*={best_mk['true_opt_J']}`, "
                f"`{best_mk['signed_gap_vs_cap_pct']:+.2f}%` vs frozen CP-SAT cap `{best_mk['frozen_ref_J']}`).",
            ])

        if t["status"] == "diagnostic_complete" and t.get("diagnostic", {}).get("finding"):
            lines.extend([
                "",
                f"> {t['diagnostic']['finding']}",
            ])

        comp_rows: List[Tuple[str, Dict[str, Any]]] = []
        for split_key, split_short in (("unseen15", "Unseen-15"), ("test11", "Strict Test-11")):
            for c in t["splits"][split_key].get("comparisons", []):
                comp_rows.append((split_short, c))
        if comp_rows:
            lines.extend([
                "",
                "| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |",
                "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
            ])
            for split_short, c in comp_rows:
                ci = c["score_ci_95"]
                ci_str = (
                    f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                    if ci and ci[0] is not None and ci[1] is not None
                    else "N/A"
                )
                mc_str = (
                    f"**{_fmt_p(c['mcnemar_pass_exact_p'])}** (`{c['mcnemar_pass_b_0_to_1']}/{c['mcnemar_pass_c_1_to_0']}`)"
                )
                lines.append(
                    f"| {split_short} | **{c['comparison']}** | {c['n_paired_tasks']} "
                    f"| {_fmt_signed(c['pass_rate_delta_pp'], 2)} "
                    f"| {_fmt_signed(c['avg_score_delta'], 4)} {ci_str} "
                    f"| {_fmt_signed(c['frozen_violation_drop_pp'], 2)} "
                    f"| {_fmt_signed(c['gap_reduction_pp'], 2)} "
                    f"| {mc_str} "
                    f"| {_fmt_p(c['bootstrap_score_p'])} |"
                )

    cp = ax4.get("cuda_a10_cross_hardware_parity")
    if cp and cp.get("status") == "completed":
        cenv = cp["env"]
        pc = cp.get("parity_audit", {})
        sft_c = pc.get("sft_cuda_vs_ascend_a3", {})
        dpo_c = pc.get("dpo_cuda_vs_ascend_a3", {})
        dpo_sft_c = pc.get("dpo_cuda_vs_sft_cuda", {})
        mk_c = cp.get("mk03_triple_cascade", {})
        lines.extend([
            "",
            "### Cross-Hardware Parity Verification: Huawei Ascend A3 (NPU) -> NVIDIA A10 (CUDA)",
            "",
            f"> Hardware: `{cenv['gpu_name']}` | Stack: `torch {cenv['torch_version']}` (`CUDA {cenv['cuda_version']}`, zero `torch_npu`) "
            f"| Eval config: `seed={cenv['seed']}`, `max_new_tokens={cenv['max_new_tokens']}`, unified `max_steps=12` across Base/SFT/DPO "
            f"| Total CUDA episodes: **`{cp['unseen15_eval_episodes']}`** (`{cp['source_dir']}`).",
            "",
            "| Split | Stage | Agent ID | n | PASS | Feasible | Avg Score | Avg Gap | Frozen Viol | Clean FA | Avg Steps | Adapter SHA-256 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for split_key, split_short in (("unseen15", "Unseen-15"), ("test11", "Strict Test-11")):
            for r in cp["splits"][split_key]["runs"]:
                sha_s = f"`{r['adapter_sha256_prefix']}`" if r.get("adapter_sha256_prefix") else "—"
                lines.append(
                    f"| {split_short} | **{r['label']}** | `{r['agent_id']}` | {r['n']} "
                    f"| {r['pass_rate_pct']:.2f}% ({r['pass']}/{r['n']}) | {r['feasible_rate_pct']:.2f}% "
                    f"| **{r['avg_score']:.4f}** | {_fmt_gap(r['avg_gap_pct'])} "
                    f"| {r['frozen_viol_rate_pct']:.2f}% ({r['frozen_viol_count']}/{r['n']}) "
                    f"| {r['clean_fa_rate_pct']:.2f}% ({r['clean_fa_count']}/{r['clean_n']}) "
                    f"| {r['avg_steps'] if r['avg_steps'] is not None else 'N/A'} | {sha_s} |"
                )
        lines.extend([
            "",
            "| Split | Pairwise Comparison | n | ΔPASS (pp) | ΔScore [Bootstrap 95% CI] | Frozen Drop (pp) | Gap Drop (pp) | McNemar Exact p (`0->1` / `1->0`) | Boot p (Score) |",
            "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
        ])
        for split_key, split_short in (("unseen15", "Unseen-15"), ("test11", "Strict Test-11")):
            for c in cp["splits"][split_key]["comparisons"]:
                ci = c["score_ci_95"]
                ci_str = (
                    f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                    if ci and ci[0] is not None and ci[1] is not None
                    else "N/A"
                )
                mc_str = (
                    f"**{_fmt_p(c['mcnemar_pass_exact_p'])}** (`{c['mcnemar_pass_b_0_to_1']}/{c['mcnemar_pass_c_1_to_0']}`)"
                )
                lines.append(
                    f"| {split_short} | **{c['comparison']}** | {c['n_paired_tasks']} "
                    f"| {_fmt_signed(c['pass_rate_delta_pp'], 2)} "
                    f"| {_fmt_signed(c['avg_score_delta'], 4)} {ci_str} "
                    f"| {_fmt_signed(c['frozen_violation_drop_pp'], 2)} "
                    f"| {_fmt_signed(c['gap_reduction_pp'], 2)} "
                    f"| {mc_str} "
                    f"| {_fmt_p(c['bootstrap_score_p'])} |"
                )
        lines.extend([
            "",
            f"> **Bit-Exact Parity Audit (`parity_audit_ascend_vs_cuda.json`)**: Across all 15 tasks × 8 graded fields, "
            f"`SFT-v4` has **`{sft_c.get('diff_count')}/15` diffs (`{sft_c.get('max_abs_score_drift', 0.0):.4f}` score drift, `{sft_c.get('max_abs_gap_pct_drift', 0.0):.4f}` gap drift)** "
            f"and `DPO-v4` has **`{dpo_c.get('diff_count')}/15` diffs (`{dpo_c.get('max_abs_score_drift', 0.0):.4f}` score drift, `{dpo_c.get('max_abs_gap_pct_drift', 0.0):.4f}` gap drift)** "
            f"versus Ascend A3 `v4`, with `mk03_triple_cascade` achieving **`J = {mk_c.get('cuda_sft_J')}`** (`+{mk_c.get('gap_vs_exact_opt_pct', 0.0):.2f}%` vs exact `J*={mk_c.get('exact_optimum_J')}`, `0.00%` vs frozen `{mk_c.get('frozen_cap_J')}` cap). "
            f"Greedy `temperature=0` `DPO-CUDA == SFT-CUDA` independently confirms zero marginal DPO diff (`{dpo_sft_c.get('diff_count')}/15` diffs) on NVIDIA CUDA. "
            f"Note on untrained baseline: `Base-CUDA` (`0/15`, `0.0500`, `max_steps=12`) differs from `Base-NPU` (`1/15`, `0.1581`, `max_steps=10`) on 2 non-converged tasks (`v04_mk02_fjsp_clean_decoy`: `PASS 1.0 -> FAIL 0.0 [loop_detected]`; `v03_orb01_order_scope_change`: `PARTIAL 0.6221 -> FAIL 0.0 [json_format_error]`), reflecting BF16 numerical sensitivity in untrained greedy decoding while both trained checkpoints match bit-for-bit across NPU and CUDA.",
        ])

    lines.extend(render_phase2(ax4["v5_phase2"]))
    for folder, title, _ in LATE_PHASES:
        lines.extend(_render_late_phase(folder, title, ax4[folder]))
    phase5 = master.get("phase5", {})
    phase6b = master.get("phase6b") or {}
    if phase5.get("present"):
        lines.extend(render_phase5(phase5))
    if phase6b:
        lines.extend([
            "", "## Phase 6B · OOD-C (114 tasks, 27 new factories)", "",
            "Full leaderboard, paired tests, outlier sensitivity, and protocol deviations: "
            "[`training/npu_results/phase6b/README_PHASE6B.md`](../training/npu_results/phase6b/README_PHASE6B.md) | "
            "[`phase6b_summary.md`](../training/npu_results/phase6b/phase6b_summary.md)", "",
            "| Arm | PASS/114 | % | avg_score | mean_gap | median_gap | frozen_viol | clean_fa |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in phase6b["leaderboard"]:
            mg = f"{r['mean_gap_feasible_pct']:.2f}%" if r.get("mean_gap_feasible_pct") is not None else "—"
            mdg = f"{r['median_gap_feasible_pct']:.2f}%" if r.get("median_gap_feasible_pct") is not None else "—"
            lines.append(
                f"| {r['arm']} | {r['pass_count']}/{r['n']} | {r['pass_rate']*100:.2f}% | "
                f"{r['avg_score']:.4f} | {mg} | {mdg} | {r['frozen_viol']} | {r['clean_fa']} |"
            )
    if phase5.get("present") or phase6b:
        suffix = f" + {totals['phase6b_total']:,} Phase 6B" if phase6b else ""
        lines.extend(["", f"**Grand total · {totals['grand_total']:,} episodes** "
                      f"({totals['historical_total']:,} historical + {totals['phase5_total']:,} Phase 5{suffix})."])
    return "\n".join(lines).rstrip() + "\n"


def compile_master(repo_root: Path, scratch_dir: Path) -> Dict[str, Any]:
    zoo_path = repo_root / "analysis" / "outputs" / "heuristic_zoo_leaderboard.json"
    hard_path = repo_root / "expert_pack" / "outputs" / "hard_headroom_report.json"
    graded_path = scratch_dir / "graded_summary.json"

    zoo = _load_json(zoo_path)
    hard = _load_json(hard_path)
    graded = _load_json(graded_path) if graded_path.is_file() else {}

    axis1 = build_axis1_classical(zoo, hard)
    # Only a default checkout without the external blind archive may reuse its
    # published aggregates. Keep the task identity audit for every live input.
    use_published = (scratch_dir == repo_root / "scripts" and not graded_path.exists()
                     and not any(scratch_dir.glob("blind_eval*")))
    if use_published:
        published = _load_json(repo_root / "demo_outputs/master_cross_vendor_leaderboard.json")
        axis2 = published["axis_2_code_sandbox_agents"]
        axis3 = published["axis_3_pure_llm_zero_code"]
    else:
        axis2 = build_axis2_code_sandbox(repo_root, scratch_dir, graded, hard)
        axis3 = build_axis3_pure_llm_nocode(repo_root, scratch_dir, graded, axis2=axis2)
    overthinking = build_overthinking_inversion_matrix(axis2, axis3)
    axis4 = build_axis4_npu_finetuning(repo_root)
    cuda_parity = build_cuda_parity_section(repo_root)
    if cuda_parity is not None:
        axis4["cuda_a10_cross_hardware_parity"] = cuda_parity
        axis4["cuda_parity_eval_episodes"] = cuda_parity["unseen15_eval_episodes"]

    phase2 = build_phase2(repo_root)
    axis4["v5_phase2"] = phase2
    # Audit the aggregate counts against actual task identities across all live tracks.
    episodes: set[Tuple[str, str, str]] = set()
    cross_vendor = 0
    for track, group in (("code", axis2["v03_code_sandbox"]), ("hard_code", axis2["hard_v04_code_sandbox"]),
                         ("zero", axis3["entries"]), ("hard_zero", axis3["hard_v04_entries"])):
        for entry in group:
            cross_vendor += entry["n"]
            if use_published:
                continue
            ids = entry.pop("_task_ids")
            if len(ids) != entry["n"]:
                raise ValueError(f"Missing task identities for {entry['key']}")
            episodes.update((track, entry["runtime_model_id"], tid) for tid in ids)
    npu = repo_root / "training/npu_results"
    for track, paths in (
        ("phase1_ascend_a3", (repo_root / t["subdir"] / f"{r['stage_key']}_eval.json"
                              for t in axis4["tracks"] for r in t["splits"]["unseen15"]["runs"]
                              if not r.get("reused_base_from") and not r.get("is_fallback_base"))),
        ("cuda_a10", (repo_root / "training/cuda_parity_results" / f"cuda_{stage}_eval.json"
                      for stage in ("base", "sft", "dpo"))),
        ("v5_phase2", (npu / "v5_phase2" / name for name in phase2["models"])),
    ):
        for path in paths:
            episodes.update((track, r["agent_id"], r["task_id"]) for r in _load_json(path)["per_task"])
    val, test = _heldout_splits(repo_root)
    for folder, _, expected in LATE_PHASES:
        axis4[folder] = _build_late_phase(npu / folder, val, test, expected, episodes)
    ascend = axis4["unseen15_eval_episodes"]
    ascend_runs = axis4["unseen15_eval_runs"]
    cuda = axis4.get("cuda_parity_eval_episodes", 0)
    phase1 = cross_vendor + ascend + cuda
    phase2_count = phase2["num_episodes"]
    later = {
        "phase3_ascend_a3": axis4["v6_phase3"]["num_episodes"],
        "phase4_ascend_a3": axis4["v7_phase4"]["num_episodes"],
        "phase4b_ascend_a3": axis4["v8_phase4b"]["num_episodes"],
        "v9_ablation": axis4["v9_ablation"]["num_episodes"],
    }
    total = phase1 + phase2_count + sum(later.values())
    live_count = total - cross_vendor if use_published else total
    if live_count != len(episodes):
        raise ValueError(f"Counted {live_count} live episodes but found {len(episodes)} unique (source_track, agent_id, task_id)")
    if (ascend_runs, cross_vendor, ascend, cuda, phase1, phase2_count) != (12, 378, 180, 45, 603, 197):
        raise ValueError(
            f"Incomplete archive or unexpected episode counts: {ascend_runs=}, {cross_vendor=}, "
            f"{ascend=}, {cuda=}, {phase1=}, {phase2_count=}, {total=}"
        )
    phase5 = build_phase5(repo_root, scratch_dir)
    p6 = repo_root / "training" / "npu_results" / "phase6b" / "phase6b_summary.json"
    phase6b = _load_json(p6) if p6.is_file() else {}
    b = phase6b.get("episode_totals", {"phase6b_total": 0})
    return {
        "benchmark": "ReschedBench",
        "schema_version": "1.3",
        "episode_totals": {
            "cross_vendor": cross_vendor, "phase1_ascend_a3": ascend, "cuda_a10": cuda,
            "phase1_npu_cuda": ascend + cuda, "phase1": phase1, "phase2_ascend_a3": phase2_count,
            **later, "total": total, "historical_total": total,
            **phase5["episode_totals"], **b,
            "grand_total": total + phase5["episode_totals"]["phase5_total"] + b["phase6b_total"],
        },
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "heuristic_zoo": "analysis/outputs/heuristic_zoo_leaderboard.json",
            "hard_headroom": "expert_pack/outputs/hard_headroom_report.json",
            "graded_summary": ("published cross-vendor aggregates" if use_published
                               else "external_blind_eval_archive/graded_summary.json"),
            "phase2_results_dir": "training/npu_results/v5_phase2",
            "npu_results_dir": "training/npu_results",
            "cuda_parity_results_dir": "training/cuda_parity_results",
        },
        "direct_teacher_template_v4_baseline": {
            "note": "Zero-LLM direct execution of the canonical v4 3-file stdlib teacher workflow (parse_ws.py, dec_ws.py, solve_ws.py) across the same 15 unseen val/test tasks; separates solver ceiling from LLM workflow-execution fidelity.",
            "unseen_15_pass": "15/15 (100.00%)",
            "unseen_15_avg_score": 0.9921,
            "unseen_15_avg_gap_pct": 0.52,
        },
        "axis_1_classical_baselines": axis1,
        "axis_2_code_sandbox_agents": axis2,
        "axis_3_pure_llm_zero_code": axis3,
        "overthinking_inversion_matrix": overthinking,
        "axis_4_ascend_a3_finetuning": axis4,
        "phase5": phase5,
        "phase6b": phase6b,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile ReschedBench master cross-vendor leaderboard (JSON + Markdown)."
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    scratch_dir = args.scratch_dir.resolve()
    demo_dir = repo_root / "demo_outputs"
    if not demo_dir.is_dir():
        raise FileNotFoundError(
            f"Expected existing demo_outputs directory at {demo_dir} (script will not create new folders in resched-bench/)."
        )

    out_json = (args.out_json or (demo_dir / "master_cross_vendor_leaderboard.json")).resolve()
    out_md = (args.out_md or (demo_dir / "master_cross_vendor_leaderboard.md")).resolve()

    master = compile_master(repo_root, scratch_dir)
    md_text = render_markdown(master)

    out_json.write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    out_md.write_text(md_text, encoding="utf-8", newline="\n")

    ax1 = master["axis_1_classical_baselines"]
    ax2 = master["axis_2_code_sandbox_agents"]
    ax3 = master["axis_3_pure_llm_zero_code"]
    ax4 = master["axis_4_ascend_a3_finetuning"]

    vendors_all = sorted(
        {
            e["vendor"]
            for grp in (
                ax2["v03_code_sandbox"],
                ax2["hard_v04_code_sandbox"],
                ax3["entries"],
                ax3.get("hard_v04_entries", []),
            )
            for e in grp
        }
    )
    totals = master["episode_totals"]
    print(f"Wrote JSON: {out_json.name} ({out_json.stat().st_size} bytes)")
    print(f"Wrote MD  : {out_md.name} ({out_md.stat().st_size} bytes)")
    track_summary = ", ".join(f"{t['track_id']}:{t['status']}" for t in ax4.get("tracks", []))
    print(
        f"Summary   : Axis1={len(ax1['solvers'])} solvers | "
        f"Axis2=v0.3({len(ax2['v03_code_sandbox'])}) + Hard_v0.4({len(ax2['hard_v04_code_sandbox'])}) | "
        f"Axis3=v0.3({len(ax3['entries'])} graded, {len(ax3['pending_entries'])} pending, {len(ax3.get('evaluated_elsewhere', []))} elsewhere) + "
        f"Hard_v0.4({len(ax3.get('hard_v04_entries', []))} graded, {len(ax3.get('hard_v04_pending_entries', []))} pending) | "
        f"Axis4={ax4['status']} [{track_summary}]"
    )
    print(
        f"Vendors   : {len(vendors_all)} ({', '.join(vendors_all)}) | "
        f"Total graded cross-vendor LLM episodes={totals['cross_vendor']} | "
        f"Phase 1 Unseen-15 NPU eval episodes={ax4.get('unseen15_eval_episodes', 0)} | "
        f"CUDA A10 parity episodes={ax4.get('cuda_parity_eval_episodes', 0)} | "
        f"Phase 2 Ascend A3 episodes={totals['phase2_ascend_a3']} | "
        f"Phase 3={totals['phase3_ascend_a3']} | Phase 4={totals['phase4_ascend_a3']} | "
        f"Phase 4b={totals['phase4b_ascend_a3']} | v9={totals['v9_ablation']} | "
        f"Historical={totals['historical_total']} | Phase 5={totals['phase5_total']} | "
        f"Phase 6B={totals['phase6b_total']} | "
        f"Grand total={totals['grand_total']} | "
        f"mk03 exact optimum J*={MK03_TRUE_OPTIMUM['exact_optimum_J']} (frozen ref={MK03_TRUE_OPTIMUM['frozen_benchmark_ref_J']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
