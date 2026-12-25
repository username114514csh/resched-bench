"""Comprehensive CPU pytest suite for ReschedBench eval_kit/.

Verifies end-to-end without network calls, GPUs, or writes outside tmp_path/eval_kit:
  1. dpo_harvester.py: 5-tier hard-negative prioritization, LCP shared prefix,
     provenance & SHA-256 hashing, deduplication, infra-fault exclusion,
     cross-factory / source_sha256 split-leakage guards, and training/prepare_dataset.py
     format compatibility.
  2. leaderboard_aggregator.py: real demo_outputs/benchmark_heuristic_leaderboard.json
     ingestion (read-only) + synthetic multi-model leaderboards across all 6 scenarios,
     median/P90 gap quantiles, Track 8.1 3-category error attribution, pairwise matrix
     symmetry, latency/cost, and master_leaderboard.{json,md,csv} exports.
  3. batch_eval_spec.py: run_matrix.yaml generation over tasks_v03/ (read-only) +
     synthetic expert_pack/tasks_hard/, secret-hygiene validator, dry-run planner,
     and resumable manifest keyed by (model_id, task_id, seed, prompt_version).
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_kit import (
    CANONICAL_SCENARIOS,
    NEGATIVE_TIER_ORDER,
    RunManifest,
    SplitLeakageError,
    TRACK81_ERROR_CATEGORIES,
    aggregate_leaderboards,
    build_run_matrix,
    classify_negative_tier,
    export_master_leaderboard,
    harvest_dpo_pairs,
    load_run_matrix,
    plan_batch_run,
    validate_run_matrix,
    write_run_matrix,
)
from eval_kit.dpo_harvester import main as dpo_cli_main
from eval_kit.leaderboard_aggregator import main as lb_cli_main
from eval_kit.batch_eval_spec import main as batch_cli_main


def _make_steps(extra_action: Dict[str, Any], obs: Any = "ok", ok: bool = True, code: int = 0) -> List[Dict[str, Any]]:
    return [
        {
            "step_idx": 0,
            "thought": "List workspace files.",
            "action": {"tool": "list_files", "args": {}},
            "ok": True,
            "code": 0,
            "observation": ["baseline_schedule.csv", "disruption_notice.md", "policies.yaml"],
            "error": None,
            "elapsed_ms": 0.4,
        },
        {
            "step_idx": 1,
            "thought": "Read disruption notice.",
            "action": {"tool": "read_file", "args": {"path": "disruption_notice.md"}},
            "ok": True,
            "code": 0,
            "observation": "# Notice: check M1 [16, 22) t_disrupt=16",
            "error": None,
            "elapsed_ms": 0.3,
        },
        {
            "step_idx": 2,
            "thought": extra_action["thought"],
            "action": {"tool": extra_action["tool"], "args": extra_action["args"]},
            "ok": ok,
            "code": code,
            "observation": obs,
            "error": None if ok else "tool failed",
            "elapsed_ms": 0.7,
        },
        {
            "step_idx": 3,
            "thought": "Finish episode.",
            "action": {"tool": "finish", "args": {"answer": "done"}},
            "ok": True,
            "code": 0,
            "observation": "Submission recorded.",
            "error": None,
            "elapsed_ms": 0.1,
        },
    ]


def _make_traj(
    *,
    task_id: str,
    factory_id: str,
    model_id: str,
    scenario: str,
    verdict: str,
    score: float,
    steps: List[Dict[str, Any]],
    gap_pct: float | None = None,
    checks: List[Dict[str, Any]] | None = None,
    termination_reason: str = "finished",
    failure_category: str = "none",
    failure_subreason: str = "passed",
    frozen_viol: bool = False,
    is_clean: bool = False,
    clean_fa: bool = False,
    num_moved: int = 0,
    format_error_count: int = 0,
    source_sha256: str = "",
    runner_trace: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    backend, model = model_id.split("/", 1) if "/" in model_id else ("custom", model_id)
    obj: Dict[str, Any] = {
        "task_id": task_id,
        "factory_id": factory_id,
        "source_factory": factory_id,
        "source_sha256": source_sha256,
        "scenario": scenario,
        "agent_id": model_id,
        "backend_name": backend,
        "model_name": model,
        "workspace_init_hash": f"init-{task_id}",
        "steps": steps,
        "num_steps": len(steps),
        "verdict": verdict,
        "score": score,
        "optimality_gap_pct": gap_pct,
        "frozen_prefix_violated": frozen_viol,
        "is_clean_control": is_clean,
        "clean_control_false_alarm": clean_fa,
        "termination_reason": termination_reason,
        "format_error_count": format_error_count,
        "failure_attribution": {
            "category": failure_category,
            "sub_reason": failure_subreason,
            "detail": failure_subreason,
        },
        "verification": {
            "task_id": task_id,
            "verdict": verdict,
            "score": score,
            "scenario": scenario,
            "is_clean_control": is_clean,
            "objective_value": None if gap_pct is None else int(round(100 + gap_pct)),
            "optimal_objective": 100 if not is_clean else 0,
            "optimality_gap_pct": gap_pct,
            "num_moved_ops": num_moved,
            "checks": checks or [],
        },
    }
    if runner_trace is not None:
        obj["runner_trace"] = runner_trace
    return obj


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _make_manifest(path: Path) -> Path:
    manifest = {
        "split_policy": "strict_source_factory_group_split",
        "train_factories": ["ft06"],
        "val_factories": ["ft10"],
        "heldout_factories": ["la01"],
        "train_tasks": [
            {"task_id": "t_ft06_brk", "factory_id": "ft06", "scenario": "machine_breakdown", "source_sha256": "sha_ft06"},
            {"task_id": "t_ft06_clean", "factory_id": "ft06", "scenario": "clean_no_conflict", "source_sha256": "sha_ft06"},
            {"task_id": "t_ft06_rush", "factory_id": "ft06", "scenario": "export_rush_order", "source_sha256": "sha_ft06"},
        ],
        "val_tasks": [
            {"task_id": "t_ft10_brk", "factory_id": "ft10", "scenario": "machine_breakdown", "source_sha256": "sha_ft10"},
        ],
        "heldout_tasks": [
            {"task_id": "t_la01_brk", "factory_id": "la01", "scenario": "machine_breakdown", "source_sha256": "sha_la01"},
        ],
    }
    return _write_json(path, manifest)


# ---------------------------------------------------------------------------
# 1. DPO Harvester tests
# ---------------------------------------------------------------------------


def test_dpo_harvester_tiers_prefix_dedup_and_provenance(tmp_path: Path) -> None:
    traj_dir = tmp_path / "trajs"
    out_dir = tmp_path / "dpo_out"
    manifest = _make_manifest(tmp_path / "manifest.json")

    # Chosen PASS on ft06 breakdown
    chosen_brk = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="anthropic/claude-sonnet-4",
        scenario="machine_breakdown",
        verdict="PASS",
        score=1.0,
        gap_pct=0.0,
        source_sha256="sha_ft06",
        steps=_make_steps({"thought": "Write optimal schedule.", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "opt"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}, {"name": "frozen_prefix_immutability", "passed": True, "is_hard": True}],
    )
    # Near-miss #1 (gap 45%, looser)
    nm_loose = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="PARTIAL",
        score=0.66,
        gap_pct=45.0,
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="suboptimal_schedule_gap",
        steps=_make_steps({"thought": "Loose right shift.", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "gap45"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}, {"name": "frozen_prefix_immutability", "passed": True, "is_hard": True}],
    )
    # Near-miss #2 (gap 12%, sharpest!)
    nm_sharp = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="PARTIAL",
        score=0.76,
        gap_pct=12.0,
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="suboptimal_schedule_gap",
        steps=_make_steps({"thought": "Tight near miss.", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "gap12"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}, {"name": "frozen_prefix_immutability", "passed": True, "is_hard": True}],
    )
    # Hard violation (frozen prefix)
    hard_frozen = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="FAIL",
        score=0.0,
        gap_pct=None,
        frozen_viol=True,
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="frozen_prefix_violation",
        steps=_make_steps({"thought": "Shift frozen op.", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "frozen_bad"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}, {"name": "frozen_prefix_immutability", "passed": False, "is_hard": True}],
    )
    # Malformed output (schema_parse failed / format_error_limit)
    malformed = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="FAIL",
        score=0.0,
        termination_reason="format_error_limit",
        format_error_count=3,
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="json_format_error",
        steps=[],
        runner_trace=[
            {"event_type": "tool_call", "thought": "List.", "action": {"tool": "list_files", "args": {}}, "ok": True, "code": 0, "observation": "ok"},
            {"event_type": "format_error", "raw_output": "{not valid json", "error": "Expecting property name"},
        ],
        checks=[{"name": "schema_parse", "passed": False, "is_hard": True}],
    )
    # Step limit exceeded
    step_lim = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="FAIL",
        score=0.0,
        termination_reason="max_steps_exceeded",
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="max_steps_exceeded",
        steps=_make_steps({"thought": "Still thinking.", "tool": "read_file", "args": {"path": "orders.csv"}}),
        checks=[{"name": "schema_parse", "passed": False, "is_hard": True}],
    )
    # Infra fault — MUST be skipped!
    infra_fault = _make_traj(
        task_id="t_ft06_brk",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="FAIL",
        score=0.0,
        termination_reason="backend_error",
        source_sha256="sha_ft06",
        failure_category="env_or_verifier_fault",
        failure_subreason="backend_infra_error",
        steps=_make_steps({"thought": "Crash.", "tool": "read_file", "args": {"path": "x"}}),
    )

    # Clean control PASS + false alarm churn
    clean_pass = _make_traj(
        task_id="t_ft06_clean",
        factory_id="ft06",
        model_id="anthropic/claude-sonnet-4",
        scenario="clean_no_conflict",
        verdict="PASS",
        score=1.0,
        gap_pct=0.0,
        is_clean=True,
        source_sha256="sha_ft06",
        steps=_make_steps({"thought": "No conflict; keep baseline.", "tool": "write_file", "args": {"path": "change_log.json", "content": "{\"status\":\"no_change_needed\",\"changes\":[]}"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}],
    )
    clean_fa = _make_traj(
        task_id="t_ft06_clean",
        factory_id="ft06",
        model_id="openai/qwen2.5-7b",
        scenario="clean_no_conflict",
        verdict="PARTIAL",
        score=0.55,
        gap_pct=20.0,
        is_clean=True,
        clean_fa=True,
        num_moved=1,
        source_sha256="sha_ft06",
        failure_category="agent_execution_error",
        failure_subreason="clean_control_false_alarm",
        steps=_make_steps({"thought": "Unnecessary edit.", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "churn1"}}),
        checks=[{"name": "schema_parse", "passed": True, "is_hard": True}, {"name": "frozen_prefix_immutability", "passed": True, "is_hard": True}],
    )

    # Heldout factory trajectory — MUST be filtered out of train DPO pairs!
    heldout_pass = _make_traj(
        task_id="t_la01_brk",
        factory_id="la01",
        model_id="anthropic/claude-sonnet-4",
        scenario="machine_breakdown",
        verdict="PASS",
        score=1.0,
        gap_pct=0.0,
        source_sha256="sha_la01",
        steps=_make_steps({"thought": "opt", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "la01_opt"}}),
    )
    heldout_fail = _make_traj(
        task_id="t_la01_brk",
        factory_id="la01",
        model_id="openai/qwen2.5-7b",
        scenario="machine_breakdown",
        verdict="FAIL",
        score=0.0,
        source_sha256="sha_la01",
        frozen_viol=True,
        failure_category="agent_execution_error",
        failure_subreason="frozen_prefix_violation",
        steps=_make_steps({"thought": "bad", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": "la01_bad"}}),
    )

    # Write trajectories INCLUDING exact duplicate copies of chosen_brk and nm_sharp
    for name, payload in [
        ("brk_pass.json", chosen_brk),
        ("brk_pass_dup.json", chosen_brk),
        ("brk_nm_loose.json", nm_loose),
        ("brk_nm_sharp.json", nm_sharp),
        ("brk_nm_sharp_dup.json", nm_sharp),
        ("brk_frozen.json", hard_frozen),
        ("brk_malformed.json", malformed),
        ("brk_steplim.json", step_lim),
        ("brk_infra.json", infra_fault),
        ("clean_pass.json", clean_pass),
        ("clean_fa.json", clean_fa),
        ("heldout_pass.json", heldout_pass),
        ("heldout_fail.json", heldout_fail),
        ("unrelated_meta.json", {"hello": "world"}),
    ]:
        _write_json(traj_dir / name, payload)

    pairs, summary = harvest_dpo_pairs(
        [traj_dir],
        out_dir,
        manifest_path=manifest,
        allowed_splits=("train",),
        max_pairs_per_task=5,
        max_pairs_per_chosen=10,
        output_format="both",
    )

    assert summary["files_skipped_non_trajectory"] == 1
    assert summary["trajectories_skipped_infra_fault"] == 1
    assert summary["trajectories_skipped_disallowed_split"] == 2
    assert summary["duplicate_trajectories_collapsed"] == 2
    assert summary["leakage_audit"]["zero_leakage_verified"] is True
    assert summary["leakage_audit"]["factories_by_split"] == {"train": ["ft06"]}
    assert summary["pairs_by_split"] == {"train": 6}

    brk_pairs = [p for p in pairs if p["task_id"] == "t_ft06_brk"]
    assert len(brk_pairs) == 5
    # Verify exact tier order: near_miss (12% before 45%), hard_constraint_violation, malformed_output, step_limit_exceeded
    assert [p["failure_category"] for p in brk_pairs] == [
        "near_miss_gap",
        "near_miss_gap",
        "hard_constraint_violation",
        "malformed_output",
        "step_limit_exceeded",
    ]
    assert brk_pairs[0]["metadata"]["rejected_optimality_gap_pct"] == 12.0
    assert brk_pairs[1]["metadata"]["rejected_optimality_gap_pct"] == 45.0
    assert "frozen_prefix_immutability" in brk_pairs[2]["metadata"]["violated_checks"]

    # Clean control false alarm
    clean_pairs = [p for p in pairs if p["task_id"] == "t_ft06_clean"]
    assert len(clean_pairs) == 1
    assert clean_pairs[0]["failure_category"] == "false_alarm_clean_control"
    assert clean_pairs[0]["metadata"]["clean_control_false_alarm"] is True

    # Shared prefix trimmed cleanly & both TRL + ms-swift fields present
    for p in brk_pairs[:2]:
        assert p["shared_prefix_turns"] >= 6  # system + user + list_files + obs + read_file + obs
        assert p["prefix_token_savings_ratio"] > 0.2
        assert p["chosen"][0]["role"] == "assistant"
        assert p["rejected"][0]["role"] == "assistant"
        assert p["messages"] == p["prompt"] + p["chosen"]
        assert p["rejected_messages"] == p["prompt"] + p["rejected"]
        assert p["chosen_model"] == "anthropic/claude-sonnet-4"
        assert p["rejected_model"] == "openai/qwen2.5-7b"
        assert p["score_margin"] == pytest.approx(p["chosen_score"] - p["rejected_score"], abs=1e-6)
        assert len(p["sha256_chosen"]) == 64
        assert len(p["sha256_rejected"]) == 64

    # Ensure (sha256_chosen, sha256_rejected) strictly unique
    sigs = {(p["sha256_chosen"], p["sha256_rejected"]) for p in pairs}
    assert len(sigs) == len(pairs)

    # Confirm malformed pair preserved actual bad raw output inside rejected tail
    mal_pair = brk_pairs[3]
    assert any("{not valid json" in m["content"] for m in mal_pair["rejected"])

    # Verify files written & compatible with training/prepare_dataset.py!
    pairs_jsonl = out_dir / "dpo_real_pairs.jsonl"
    assert pairs_jsonl.is_file()
    assert (out_dir / "dpo_harvest_summary.json").is_file()
    loaded_lines = [json.loads(line) for line in pairs_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(loaded_lines) == 6

    from training.prepare_dataset import prepare_dataset
    ds_out = tmp_path / "prepared_ds"
    ds_stats = prepare_dataset(manifest_path=manifest, out_dir=ds_out, dpo_paths=[pairs_jsonl])
    assert ds_stats["dpo"]["kept_pairs"] == 6
    assert ds_stats["dpo"]["counts_by_split"]["train"] == 6
    assert ds_stats["dpo"]["counts_by_split"]["test"] == 0


def test_dpo_harvester_cross_factory_and_sha_leakage_guards(tmp_path: Path) -> None:
    # 1. Factory overlap between train and heldout
    bad_manifest_1 = _write_json(
        tmp_path / "bad1.json",
        {"train_factories": ["ft06", "la01"], "heldout_factories": ["la01"], "train_tasks": [], "heldout_tasks": []},
    )
    with pytest.raises(SplitLeakageError):
        harvest_dpo_pairs([], tmp_path / "o1", manifest_path=bad_manifest_1)

    # 2. Cross-split identical source_sha256 collision (renamed clone factory!)
    bad_manifest_2 = _write_json(
        tmp_path / "bad2.json",
        {
            "train_factories": ["ft06"],
            "heldout_factories": ["ft06_clone"],
            "train_tasks": [{"task_id": "a", "factory_id": "ft06", "scenario": "machine_breakdown", "source_sha256": "SAME_SHA"}],
            "heldout_tasks": [{"task_id": "b", "factory_id": "ft06_clone", "scenario": "machine_breakdown", "source_sha256": "SAME_SHA"}],
        },
    )
    with pytest.raises(SplitLeakageError):
        harvest_dpo_pairs([], tmp_path / "o2", manifest_path=bad_manifest_2)

    # 3. Trajectory claiming wrong factory_id vs manifest
    good_manifest = _make_manifest(tmp_path / "good.json")
    spoof_dir = tmp_path / "spoof"
    _write_json(
        spoof_dir / "spoof.json",
        _make_traj(
            task_id="t_ft06_brk",
            factory_id="la01",  # disagrees with manifest's ft06!
            model_id="openai/x",
            scenario="machine_breakdown",
            verdict="PASS",
            score=1.0,
            steps=_make_steps({"thought": "x", "tool": "finish", "args": {}}),
        ),
    )
    with pytest.raises(SplitLeakageError):
        harvest_dpo_pairs([spoof_dir], tmp_path / "o3", manifest_path=good_manifest)


def test_dpo_tier_classifier_priority_sanity() -> None:
    clean_hard = _make_traj(
        task_id="t_clean",
        factory_id="ft06",
        model_id="m",
        scenario="clean_no_conflict",
        verdict="FAIL",
        score=0.0,
        is_clean=True,
        clean_fa=True,
        frozen_viol=True,
        failure_category="agent_execution_error",
        failure_subreason="frozen_prefix_violation",
        steps=[],
        checks=[{"name": "frozen_prefix_immutability", "passed": False, "is_hard": True}],
    )
    tier, _ = classify_negative_tier(clean_hard, scenario="clean_no_conflict")
    assert tier == "hard_constraint_violation"
    assert NEGATIVE_TIER_ORDER == (
        "near_miss_gap",
        "hard_constraint_violation",
        "false_alarm_clean_control",
        "malformed_output",
        "step_limit_exceeded",
    )


# ---------------------------------------------------------------------------
# 2. Leaderboard Aggregator tests
# ---------------------------------------------------------------------------


def test_leaderboard_aggregator_real_demo_plus_multi_model(tmp_path: Path) -> None:
    real_heuristic_lb = REPO_ROOT / "demo_outputs" / "benchmark_heuristic_leaderboard.json"
    assert real_heuristic_lb.is_file()

    # Synthetic model A (strong frontier model across all 6 canonical scenarios + heuristic shared tasks)
    model_a_lb = {
        "benchmark": "ReschedBench",
        "rankings": [{"agent_id": "anthropic/claude-sonnet-4", "backend_name": "anthropic", "model_name": "claude-sonnet-4"}],
        "per_task": [
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "ft06_breakdown", "verdict": "PASS", "score": 1.0, "optimality_gap_pct": 0.0, "num_steps": 7, "total_elapsed_ms": 1200.0, "cost_usd": 0.04, "total_tokens_est": 15000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "none", "failure_subreason": "passed"},
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "ft06_clean_control", "verdict": "PASS", "score": 1.0, "optimality_gap_pct": 0.0, "num_steps": 5, "total_elapsed_ms": 900.0, "cost_usd": 0.03, "total_tokens_est": 11000, "frozen_prefix_violated": False, "is_clean_control": True, "clean_control_false_alarm": False, "failure_category": "none", "failure_subreason": "passed"},
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "ft06_export_rush", "verdict": "PASS", "score": 1.0, "optimality_gap_pct": 0.0, "num_steps": 8, "total_elapsed_ms": 1400.0, "cost_usd": 0.05, "total_tokens_est": 17000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "none", "failure_subreason": "passed"},
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "ft06_material_delay", "verdict": "PARTIAL", "score": 0.77, "optimality_gap_pct": 10.0, "num_steps": 9, "total_elapsed_ms": 1500.0, "cost_usd": 0.05, "total_tokens_est": 18000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "agent_execution_error", "failure_subreason": "suboptimal_schedule_gap"},
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "la01_compound_cascade", "verdict": "PARTIAL", "score": 0.65, "optimality_gap_pct": 50.0, "num_steps": 10, "total_elapsed_ms": 1800.0, "cost_usd": 0.06, "total_tokens_est": 20000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "agent_execution_error", "failure_subreason": "change_log_mismatch"},
            {"agent_id": "anthropic/claude-sonnet-4", "task_id": "la01_order_scope_change", "verdict": "PASS", "score": 0.94, "optimality_gap_pct": 4.0, "num_steps": 8, "total_elapsed_ms": 1300.0, "cost_usd": 0.04, "total_tokens_est": 16000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "none", "failure_subreason": "passed"},
        ],
    }
    # Synthetic model B (exercises all 3 Track 8.1 error categories + frozen violation + clean FA)
    model_b_lb = {
        "benchmark": "ReschedBench",
        "rankings": [{"agent_id": "openai/qwen2.5-7b-base", "backend_name": "openai", "model_name": "qwen2.5-7b-base"}],
        "per_task": [
            {"agent_id": "openai/qwen2.5-7b-base", "task_id": "ft06_breakdown", "verdict": "FAIL", "score": 0.0, "optimality_gap_pct": None, "num_steps": 8, "total_elapsed_ms": 600.0, "cost_usd": 0.01, "total_tokens_est": 14000, "frozen_prefix_violated": True, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "agent_execution_error", "failure_subreason": "frozen_prefix_violation"},
            {"agent_id": "openai/qwen2.5-7b-base", "task_id": "ft06_clean_control", "verdict": "PARTIAL", "score": 0.55, "optimality_gap_pct": 25.0, "num_steps": 7, "total_elapsed_ms": 500.0, "cost_usd": 0.01, "total_tokens_est": 13000, "frozen_prefix_violated": False, "is_clean_control": True, "clean_control_false_alarm": True, "failure_category": "agent_execution_error", "failure_subreason": "clean_control_false_alarm"},
            {"agent_id": "openai/qwen2.5-7b-base", "task_id": "ft06_export_rush", "verdict": "FAIL", "score": 0.0, "optimality_gap_pct": None, "num_steps": 3, "total_elapsed_ms": 300.0, "cost_usd": 0.005, "total_tokens_est": 8000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "termination_reason": "format_error_limit", "failure_category": "agent_execution_error", "failure_subreason": "json_format_error"},
            {"agent_id": "openai/qwen2.5-7b-base", "task_id": "ft06_material_delay", "verdict": "PARTIAL", "score": 0.62, "optimality_gap_pct": 60.0, "num_steps": 9, "total_elapsed_ms": 700.0, "cost_usd": 0.01, "total_tokens_est": 15000, "frozen_prefix_violated": False, "is_clean_control": False, "clean_control_false_alarm": False, "failure_category": "agent_execution_error", "failure_subreason": "suboptimal_schedule_gap"},
        ],
    }

    pa = _write_json(tmp_path / "lb_a.json", model_a_lb)
    pb = _write_json(tmp_path / "lb_b.json", model_b_lb)

    report = aggregate_leaderboards([real_heuristic_lb, pa, pb])
    assert report["num_models"] == 3
    assert set(CANONICAL_SCENARIOS).issubset(set(report["scenarios"]))
    assert report["track81_error_categories"] == list(TRACK81_ERROR_CATEGORIES)

    by_id = {r["agent_id"]: r for r in report["mastery_matrix"]}
    assert by_id["anthropic/claude-sonnet-4"]["rank"] == 1
    assert by_id["heuristic/right-shift-v1"]["rank"] == 2
    assert by_id["openai/qwen2.5-7b-base"]["rank"] == 3

    # Verify Track 8.1 3-category invariant: sum(3 cats) == partial + fail
    for aid, row in by_id.items():
        t81 = row["track81_error_attribution"]
        assert sum(t81.values()) == row["partial_count"] + row["fail_count"], aid

    q_err = by_id["openai/qwen2.5-7b-base"]["track81_error_attribution"]
    assert q_err == {"perception/parsing": 1, "constraint/planning": 2, "tool/format": 1}
    assert by_id["openai/qwen2.5-7b-base"]["frozen_violation_rate"] == pytest.approx(0.25)
    assert by_id["openai/qwen2.5-7b-base"]["clean_control_false_alarm_rate"] == pytest.approx(1.0)

    c_row = by_id["anthropic/claude-sonnet-4"]
    assert c_row["total_cost_usd"] == pytest.approx(0.27)
    assert c_row["avg_latency_ms"] == pytest.approx(1350.0)
    # Gaps sorted: [0, 0, 0, 4, 10, 50] -> median=(0+4)/2=2.0, p90=10 + 0.5*(50-10)=30.0
    assert c_row["median_optimality_gap_pct"] == pytest.approx(2.0)
    assert c_row["p90_optimality_gap_pct"] == pytest.approx(30.0)

    # Pairwise symmetry check
    pm = report["pairwise_matrix"]
    models = list(by_id.keys())
    for ma in models:
        for mb in models:
            assert pm[ma][mb]["shared_tasks"] == pm[mb][ma]["shared_tasks"]
            assert pm[ma][mb]["wins"] == pm[mb][ma]["losses"]
            assert pm[ma][mb]["ties"] == pm[mb][ma]["ties"]

    # Check specific head-to-head: claude vs heuristic on 4 shared tasks (ft06_*)
    # breakdown: PASS vs PARTIAL (win)
    # clean_control: PASS 1.0 vs PASS 1.0 (tie)
    # export_rush: PASS 1.0 vs PASS 1.0 (tie)
    # material_delay: PARTIAL 0.77 vs PARTIAL 0.7016 (win)
    ch = pm["anthropic/claude-sonnet-4"]["heuristic/right-shift-v1"]
    assert (ch["wins"], ch["ties"], ch["losses"], ch["shared_tasks"]) == (2, 2, 0, 4)

    # Export master_leaderboard.{json,md,csv}
    out_dir = tmp_path / "master_out"
    paths = export_master_leaderboard(report, out_dir)
    for k in ("json", "md", "csv"):
        assert paths[k].is_file()
    md_text = paths["md"].read_text(encoding="utf-8")
    assert "Cross-Model Mastery Matrix" in md_text
    assert "Per-Scenario Breakdown" in md_text
    assert "Track 8.1 3-Category Error Attribution" in md_text
    assert "Head-to-Head Pairwise Matrix" in md_text

    with paths["csv"].open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert "err_perception_parsing" in rows[0]
    assert "scen_compound_cascade_pass_rate" in rows[0]


# ---------------------------------------------------------------------------
# 3. Batch Eval Spec & Resumable Manifest tests
# ---------------------------------------------------------------------------


def test_batch_eval_spec_generation_dryrun_and_resume(tmp_path: Path) -> None:
    real_v03 = REPO_ROOT / "tasks_v03"
    assert real_v03.is_dir()

    # Create a tiny synthetic expert_pack/tasks_hard inside tmp_path (never touches repo!)
    hard_root = tmp_path / "expert_pack" / "tasks_hard"
    for tid, fid, scen in [
        ("hard_01_cascade", "mk02", "compound_cascade"),
        ("hard_02_scope", "mk03", "order_scope_change"),
    ]:
        _write_json(
            hard_root / tid / "private_eval" / "task_spec.json",
            {"task_id": tid, "factory_id": fid, "disruption": {"scenario": scen}},
        )

    cfg = build_run_matrix(
        suites=[
            {"name": "tasks_v03", "path": str(real_v03), "expected_tasks": 24, "optional": False},
            {"name": "expert_tasks_hard", "path": str(hard_root), "expected_tasks": 2, "optional": True},
        ],
        models=[
            {
                "model_id": "openai/model-a",
                "backend": "openai_compat",
                "model_name": "model-a",
                "api_key_env": "OPENAI_API_KEY",
                "max_steps": 24,
                "est_tokens_per_episode": 20000,
                "cost_per_1m_tokens_usd": 2.0,
                "concurrency": 2,
            },
            {
                "model_id": "anthropic/model-b",
                "backend": "anthropic",
                "model_name": "model-b",
                "api_key_env": "ANTHROPIC_API_KEY",
                "max_steps": 24,
                "est_tokens_per_episode": 25000,
                "cost_per_1m_tokens_usd": 5.0,
                "concurrency": 2,
            },
        ],
        seeds=[42, 100],
        prompt_version="wave3_p1",
        manifest_path=str(tmp_path / "run_manifest.json"),
    )
    yaml_path = write_run_matrix(cfg, tmp_path / "run_matrix.yaml")
    reloaded = load_run_matrix(yaml_path)

    # 2 models * (24 + 2) tasks * 2 seeds = 104 runs
    plan0 = plan_batch_run(reloaded)
    assert plan0.total_matrix_items == 104
    assert plan0.runnable_count == 104
    assert plan0.already_completed == 0
    assert plan0.missing_suites == []
    assert plan0.by_suite == {"tasks_v03": 96, "expert_tasks_hard": 8}

    # Mark 2 completed, 1 failed_retryable, 1 failed_permanent
    manifest = RunManifest(tmp_path / "run_manifest.json")
    i0, i1, i2, i3 = plan0.runnable_items[:4]
    manifest.mark(i0.model_id, i0.task_id, i0.seed, i0.prompt_version, "completed", verdict="PASS", score=1.0, increment_attempt=True)
    manifest.mark(i1.model_id, i1.task_id, i1.seed, i1.prompt_version, "completed", verdict="PARTIAL", score=0.7, increment_attempt=True)
    manifest.mark(i2.model_id, i2.task_id, i2.seed, i2.prompt_version, "failed_retryable", error="timeout", increment_attempt=True)
    manifest.mark(i3.model_id, i3.task_id, i3.seed, i3.prompt_version, "failed_permanent", error="bad_task", increment_attempt=True)

    # Reload manifest from disk & verify resume plan skips completed + permanent
    manifest2 = RunManifest(tmp_path / "run_manifest.json")
    plan1 = plan_batch_run(reloaded, manifest=manifest2)
    assert plan1.already_completed == 2
    assert plan1.skipped_permanent == 1
    assert plan1.runnable_count == 101
    runnable_keys = {it.key for it in plan1.runnable_items}
    assert i0.key not in runnable_keys
    assert i1.key not in runnable_keys
    assert i2.key in runnable_keys
    assert i3.key not in runnable_keys

    # Retry permanent flag brings i3 back
    plan2 = plan_batch_run(reloaded, manifest=manifest2, retry_permanent=True)
    assert plan2.runnable_count == 102
    assert i3.key in {it.key for it in plan2.runnable_items}

    # Bumping prompt_version triggers a fresh matrix without colliding with old manifest keys
    reloaded_v2 = dict(reloaded)
    reloaded_v2["prompt_version"] = "wave3_p2"
    plan_v2 = plan_batch_run(reloaded_v2, manifest=manifest2)
    assert plan_v2.already_completed == 0
    assert plan_v2.runnable_count == 104

    # Optional missing tasks_hard handled gracefully
    cfg_missing = build_run_matrix(
        suites=[
            {"name": "tasks_v03", "path": str(real_v03), "optional": False},
            {"name": "expert_tasks_hard", "path": str(tmp_path / "does_not_exist"), "optional": True},
        ],
        seeds=[42],
        models=cfg["models"][:1],
    )
    pmiss = plan_batch_run(cfg_missing)
    assert pmiss.total_matrix_items == 24
    assert pmiss.missing_suites == ["expert_tasks_hard"]


def test_batch_eval_spec_rejects_hardcoded_secrets() -> None:
    bad_cfg_field = {
        "prompt_version": "v1",
        "seeds": [42],
        "suites": [{"name": "s", "path": "tasks_v03"}],
        "models": [{"model_id": "m", "api_key": "deadbeef123", "max_steps": 10}],
    }
    with pytest.raises(ValueError, match="Secret-hygiene"):
        validate_run_matrix(bad_cfg_field)

    bad_cfg_pattern = {
        "prompt_version": "v1",
        "seeds": [42],
        "suites": [{"name": "s", "path": "tasks_v03"}],
        "models": [{"model_id": "m", "note": "sk-1234567890abcdefghijklmnop", "max_steps": 10}],
    }
    with pytest.raises(ValueError, match="Secret-hygiene"):
        validate_run_matrix(bad_cfg_pattern)


def test_cli_entrypoints_and_stdlib_isolation(tmp_path: Path) -> None:
    # AST check: dpo_harvester.py and leaderboard_aggregator.py use zero network/third-party imports
    forbidden = {"requests", "urllib", "httpx", "openai", "anthropic", "torch", "numpy", "pandas"}
    for fname in ("dpo_harvester.py", "leaderboard_aggregator.py"):
        src = (REPO_ROOT / "eval_kit" / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden), f"{fname} imported forbidden modules: {imported & forbidden}"

    # Smoke-test all 3 CLI mains cleanly
    rc_lb = lb_cli_main(["--inputs", str(REPO_ROOT / "demo_outputs" / "benchmark_heuristic_leaderboard.json"), "--out-dir", str(tmp_path / "cli_lb")])
    assert rc_lb == 0
    assert (tmp_path / "cli_lb" / "master_leaderboard.json").is_file()

    rc_dpo = dpo_cli_main(["--input", str(REPO_ROOT / "demo_outputs" / "trajectory_pass.json"), str(REPO_ROOT / "demo_outputs" / "trajectory_fail.json"), "--out-dir", str(tmp_path / "cli_dpo")])
    assert rc_dpo == 0
    cli_pairs = [json.loads(l) for l in (tmp_path / "cli_dpo" / "dpo_real_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(cli_pairs) == 1
    assert cli_pairs[0]["failure_category"] == "hard_constraint_violation"

    mat_path = tmp_path / "cli_matrix.yaml"
    rc_gen = batch_cli_main(["generate", "--out", str(mat_path), "--tasks-v03", str(REPO_ROOT / "tasks_v03"), "--tasks-hard", str(tmp_path / "absent")])
    assert rc_gen == 0
    rc_plan = batch_cli_main(["plan", "--matrix", str(mat_path), "--manifest", str(tmp_path / "cli_manifest.json")])
    assert rc_plan == 0
