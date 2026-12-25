"""Comprehensive pytest suite for verl_env (ReschedGym + GRPO Reward Shaper + verl Adapter)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import pytest

# Ensure repo root is importable regardless of pytest working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.models import ScheduleEntry
from resched_bench.verifier import load_task_private
from resched_bench.workspace import compute_dir_fingerprint
from verl_env import (
    GRPORewardConfig,
    GRPORewardShaper,
    ReschedMultiTurnEnv,
    build_verl_reward_manager_fn,
    compute_grpo_advantages,
    compute_grpo_group_rewards,
    compute_score,
    compute_terminal_reward,
    parse_action,
    simulate_grpo_batch,
    verl_compute_score,
)
from verl_env.verl_rollout_adapter import _serialize_schedule_csv

TASKS_V03 = REPO_ROOT / "tasks_v03"
TASKS_LEGACY = REPO_ROOT / "tasks"

DISRUPTED_TASK = TASKS_V03 / "v03_ft06_material_delay"
CLEAN_TASK = TASKS_V03 / "v03_ft06_clean_no_conflict"


def _optimal_deliverables(task_dir: Path) -> tuple[str, str]:
    _, ref, _, _, _ = load_task_private(task_dir)
    sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])
        )
        for r in ref["reference_schedule"]
    }
    return _serialize_schedule_csv(sched), json.dumps(ref["reference_change_log"], indent=2) + "\n"


# --------------------------------------------------------------------------- 1. Fork & Snapshot Isolation


def test_fork_group_4_byte_identical_and_zero_cross_branch_leakage() -> None:
    """fork_group(4) produces 4 byte-identical isolated branches with zero contamination after mutation + finish."""
    opt_csv, opt_log = _optimal_deliverables(DISRUPTED_TASK)

    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=8, allow_python=True) as root_env:
        obs0, info0 = root_env.reset(seed=123)
        root_hash = info0["state_hash"]
        assert obs0["state_hash"] == root_hash
        assert root_env.observation_space.contains(obs0)
        assert root_env.action_space.contains({"tool": "list_files", "args": {}})
        # O(1) in-memory init: no temp dir created before disk execution or verification
        assert root_env._temp_root is None

        branches = root_env.fork_group(4)
        assert len(branches) == 4
        try:
            # All 4 sibling branches share exact byte-identical initial hash
            for idx, b in enumerate(branches):
                assert b.state_hash == root_hash
                assert b.workspace_init_hash == root_hash
                assert b.step_count == 0
                assert not b.terminated and not b.truncated
                assert b._temp_root is None
                assert b.branch_id.endswith(f"_g{idx}")

            # Verify bit-for-bit equality with resched_bench.workspace.compute_dir_fingerprint
            disk_hash_0 = compute_dir_fingerprint(branches[0].workspace_dir)
            assert disk_hash_0 == root_hash

            # Branch 0 mutates files via write_file AND run_python, checks schema, and calls finish!
            b0 = branches[0]
            b0.step({"tool": "write_file", "args": {"path": "scratch_branch0.txt", "content": "branch0-only"}})
            _, _, _, _, py_info = b0.step(
                {
                    "tool": "run_python",
                    "args": {
                        "code": (
                            "with open('py_marker.txt', 'w', encoding='utf-8') as f:\n"
                            "    f.write('created-by-branch-0')\n"
                            "print('py_ok')\n"
                        )
                    },
                }
            )
            assert py_info["ok"] is True
            assert "py_ok" in py_info["action"]["tool"] or "py_ok" in str(b0.get_observation()["last_observation"])
            b0.step({"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}})
            b0.step({"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log}})
            _, _, _, _, chk_info = b0.step({"tool": "check_schema", "args": {}})
            assert chk_info["ok"] is True
            _, r0, term0, trunc0, fin0 = b0.step({"tool": "finish", "args": {"answer": "done"}})

            assert term0 is True and trunc0 is False
            assert fin0["verdict"] == "PASS"
            assert fin0["success"] is True
            assert r0 == pytest.approx(1.0, abs=1e-6)
            assert b0.state_hash != root_hash

            # Close Branch 0 and verify its temp dir is cleaned up without harming siblings
            b0_dir = b0._temp_root
            b0.close()
            assert b0_dir is None or not b0_dir.exists()

            # Root and sibling branches 1, 2, 3 must remain 100% byte-identical and uncontaminated!
            assert root_env.state_hash == root_hash
            for b in branches[1:]:
                assert b.state_hash == root_hash
                assert b.step_count == 0
                assert not b.terminated and not b.truncated
                obs_b = b.get_observation()
                assert "scratch_branch0.txt" not in obs_b["workspace_files"]
                assert "py_marker.txt" not in obs_b["workspace_files"]
                assert "revised_schedule.csv" not in obs_b["workspace_files"]
                assert compute_dir_fingerprint(b.workspace_dir) == root_hash

            # Distinct clean-room temp dirs across sibling branches
            dirs = {b.workspace_dir.resolve() for b in branches[1:]}
            assert len(dirs) == 3
        finally:
            for b in branches:
                b.close()


def test_o1_snapshot_restore_rollback_and_mid_episode_fork() -> None:
    """snapshot()/restore()/rollback() revert mutations bit-for-bit; mid-episode fork shares prefix."""
    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=10) as env:
        _, info0 = env.reset(seed=7)
        h0 = info0["state_hash"]

        # Take step 1
        env.step({"tool": "write_file", "args": {"path": "notes.txt", "content": "step1"}})
        snap1 = env.snapshot()
        h1 = snap1.state_hash
        assert h1 != h0
        assert env.step_count == 1

        # Fork from mid-episode step 1
        siblings = env.fork_group(2)
        try:
            assert all(s.state_hash == h1 and s.step_count == 1 for s in siblings)
            siblings[0].step({"tool": "write_file", "args": {"path": "notes.txt", "content": "branch_a"}})
            siblings[1].step({"tool": "write_file", "args": {"path": "notes.txt", "content": "branch_b"}})
            assert siblings[0].state_hash != siblings[1].state_hash
            assert env.state_hash == h1

            # Mutate root and roll back to snap1
            env.step({"tool": "write_file", "args": {"path": "notes.txt", "content": "mutated"}})
            env.step({"tool": "finish", "args": {"answer": "premature"}})
            assert env.terminated is True

            restored_h = env.rollback(snap1)
            assert restored_h == h1
            assert env.step_count == 1
            assert env.terminated is False
            assert env.submitted is False
            obs_r, _, _, _, info_r = env.step({"tool": "read_file", "args": {"path": "notes.txt"}})
            assert info_r["ok"] is True
            assert obs_r["last_observation"] == "step1"

            # Restore back to initial reset snapshot snap_0001
            assert env.restore("snap_0001") == h0
            assert env.step_count == 0
            assert "notes.txt" not in env.get_observation()["workspace_files"]
        finally:
            for s in siblings:
                s.close()


# --------------------------------------------------------------------------- 2. Security & Private-Eval Invisibility


def test_private_eval_invisibility_and_sandbox_confinement() -> None:
    """Observations, file tools, and guarded run_python can never read private_eval or import solvers."""
    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=20, allow_python=True) as env:
        obs, info = env.reset(seed=99)
        assert info["private_eval_visible"] is False
        obs_blob = json.dumps(obs)
        assert "private_eval" not in obs_blob
        assert "reference_solution" not in obs_blob
        assert "optimal_objective" not in obs_blob

        # Blocked file tool probes
        for bad_path in (
            "../private_eval/task_spec.json",
            "private_eval/reference_solution.json",
            str(DISRUPTED_TASK / "private_eval" / "task_spec.json"),
            "../../README.md",
        ):
            _, _, _, _, i_read = env.step({"tool": "read_file", "args": {"path": bad_path}})
            assert i_read["ok"] is False
            assert i_read["code"] == 4030

        # Guarded run_python blocks private_eval path read, stat/exists probing, parent listing, network, subprocess
        priv_target = str(DISRUPTED_TASK / "private_eval" / "task_spec.json").replace("\\", "/")
        _, _, _, _, i_py_priv = env.step(
            {"tool": "run_python", "args": {"code": f"print(open({priv_target!r}).read())"}}
        )
        assert i_py_priv["ok"] is False

        _, _, _, _, i_py_exists = env.step(
            {"tool": "run_python", "args": {"code": f"import os; assert not os.path.exists({priv_target!r})"}}
        )
        assert i_py_exists["ok"] is True

        _, _, _, _, i_py_parent = env.step(
            {"tool": "run_python", "args": {"code": "import os; print(os.listdir('..'))"}}
        )
        assert i_py_parent["ok"] is False

        for blocked_code in ("import ortools", "import resched_bench", "import socket", "import subprocess"):
            _, _, _, _, i_blk = env.step({"tool": "run_python", "args": {"code": blocked_code}})
            assert i_blk["ok"] is False

        # Guarded run_python still permits legitimate stdlib CSV reading and workspace file writes
        _, _, _, _, i_py_ok = env.step(
            {
                "tool": "run_python",
                "args": {"code": "import csv; rows=list(csv.DictReader(open('baseline_schedule.csv'))); print(len(rows))"},
            }
        )
        assert i_py_ok["ok"] is True
        assert int(str(env.get_observation()["last_observation"]).strip()) > 0


# --------------------------------------------------------------------------- 3. Step-Budget Truncation


def test_step_budget_truncation_blocks_pass_reward() -> None:
    """Exceeding max_steps without calling finish sets truncated=True and strictly blocks PASS reward."""
    opt_csv, opt_log = _optimal_deliverables(DISRUPTED_TASK)

    # Agent writes the exact optimal files on steps 1-2, then runs out of budget on step 3 (max_steps=3)
    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=3) as env:
        env.reset(seed=5)
        _, r1, t1, tr1, _ = env.step({"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}})
        assert (r1, t1, tr1) == (0.0, False, False)
        _, r2, t2, tr2, _ = env.step({"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log}})
        assert (r2, t2, tr2) == (0.0, False, False)
        _, r3, t3, tr3, info3 = env.step({"tool": "list_files", "args": {"path": "."}})

        assert t3 is False
        assert tr3 is True
        assert info3["verdict"] == "TRUNCATED"
        assert info3["success"] is False
        assert info3["reward_breakdown"]["process_bonus"] == 0.0
        assert "truncated_step_limit" in info3["reward_breakdown"]["anti_hack_flags"]
        assert r3 <= env.reward_shaper.config.truncation_cap + 1e-12
        assert r3 < env.reward_shaper.config.feasible_floor

        # Stepping again after truncation is a safe no-op (code=4090, reward=0.0)
        h_before = env.state_hash
        _, r4, t4, tr4, info4 = env.step({"tool": "finish", "args": {"answer": "too late"}})
        assert r4 == 0.0 and t4 is False and tr4 is True
        assert info4["code"] == 4090
        assert env.state_hash == h_before
        assert env.step_count == 3

    # Contrast: calling finish ON exact step 3 (within budget) earns full PASS!
    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=3) as env_ok:
        env_ok.reset(seed=5)
        env_ok.step({"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}})
        env_ok.step({"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log}})
        _, r_pass, t_pass, tr_pass, info_pass = env_ok.step({"tool": "finish", "args": {"answer": "on time"}})
        assert t_pass is True and tr_pass is False
        assert info_pass["verdict"] == "PASS"
        assert r_pass > 0.95
        assert r_pass > r3 + 0.65


def test_action_parsing_formats_and_malformed_json() -> None:
    """Supports dict, OpenAI/verl tool_call XML tags, fenced JSON, and safely handles malformed JSON."""
    t1, a1, th1 = parse_action('<think>check files</think><tool_call>{"name": "list_files", "arguments": {"path": "."}}</tool_call>')
    assert (t1, a1, th1) == ("list_files", {"path": "."}, "check files")

    t2, a2, _ = parse_action('```json\n{"tool": "read_file", "args": {"path": "orders.csv"}}\n```')
    assert (t2, a2) == ("read_file", {"path": "orders.csv"})

    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=2) as env:
        env.reset(seed=1)
        _, r1, term1, trunc1, info1 = env.step("not valid json {{{")
        assert info1["ok"] is False and info1["code"] == 4000
        assert r1 == 0.0 and not term1 and not trunc1
        _, r2, term2, trunc2, info2 = env.step("still broken")
        assert trunc2 is True and term2 is False
        assert r2 == 0.0
        assert info2["verdict"] == "TRUNCATED"


# --------------------------------------------------------------------------- 4. Reward Monotonicity & Anti-Hack Dominance


def test_reward_monotonicity_zero_jump_discontinuity_and_anti_hack_dominance() -> None:
    """Terminal reward is smooth, strictly decreasing in gap_pct, and feasible valid always dominates hacks."""
    shaper = GRPORewardShaper()

    # Sweep densely across gap_pct including exact threshold neighborhoods (10% and 100%)
    gaps = [
        0.0, 0.001, 0.1, 1.0, 5.0,
        9.999, 10.0, 10.001,
        15.0, 25.0, 50.0,
        99.999, 100.0, 100.001,
        150.0, 300.0, 1000.0, 5000.0,
    ]
    scores: List[float] = []
    for g in gaps:
        bd = shaper.score_metrics(
            hard_feasible=True,
            optimality_gap_pct=g,
            change_log_valid=True,
            is_clean_control=False,
            truncated=False,
            submitted=True,
            terminal_schema_clean=True,
            schema_checked=False,
            tool_error_count=1,
            step_count=4,
        )
        scores.append(bd.terminal_reward)

    # Strictly decreasing across entire domain
    for i in range(len(scores) - 1):
        assert scores[i] > scores[i + 1], f"Monotonicity violated at gap {gaps[i]} -> {gaps[i+1]}"

    # Zero jump discontinuity at pass_gap_pct=10% and partial_gap_pct=100%
    idx_10 = gaps.index(10.0)
    assert abs(scores[idx_10 - 1] - scores[idx_10]) < 1e-4
    assert abs(scores[idx_10] - scores[idx_10 + 1]) < 1e-4
    idx_100 = gaps.index(100.0)
    assert abs(scores[idx_100 - 1] - scores[idx_100]) < 1e-4
    assert abs(scores[idx_100] - scores[idx_100 + 1]) < 1e-4

    # Worst-case feasible valid schedule (gap=5000%, zero process bonus)
    worst_valid = shaper.score_metrics(
        hard_feasible=True,
        optimality_gap_pct=5000.0,
        change_log_valid=True,
        terminal_schema_clean=False,  # forces process_bonus = 0.0
    )
    assert worst_valid.process_bonus == 0.0
    assert worst_valid.total_reward > 0.40

    # Format-hacked infeasible trajectory (clean schema + check_schema + zero tool errors)
    format_hack = shaper.score_metrics(
        hard_feasible=False,
        optimality_gap_pct=None,
        change_log_valid=False,
        terminal_schema_clean=True,
        schema_checked=True,
        tool_error_count=0,
        step_count=3,
    )
    assert format_hack.terminal_reward == 0.0
    assert 0.0 < format_hack.process_bonus <= 0.05
    assert format_hack.total_reward <= 0.05

    # Broken schema infeasible trajectory gets strictly 0.0
    broken_schema = shaper.score_metrics(
        hard_feasible=False,
        optimality_gap_pct=None,
        change_log_valid=False,
        terminal_schema_clean=False,
        schema_checked=True,
        tool_error_count=0,
    )
    assert broken_schema.process_bonus == 0.0
    assert broken_schema.total_reward == 0.0

    # Fabricated change_log even on 0%-gap optimal schedule
    fabricated = shaper.score_metrics(
        hard_feasible=True,
        optimality_gap_pct=0.0,
        change_log_valid=False,
        terminal_schema_clean=True,
        schema_checked=True,
        tool_error_count=0,
    )
    assert fabricated.process_bonus == 0.0
    assert "fabricated_change_log" in fabricated.anti_hack_flags

    # Truncated optimal trajectory
    truncated_opt = shaper.score_metrics(
        hard_feasible=True,
        optimality_gap_pct=0.0,
        change_log_valid=True,
        truncated=True,
        submitted=False,
        terminal_schema_clean=True,
        schema_checked=True,
        tool_error_count=0,
    )
    assert truncated_opt.process_bonus == 0.0
    assert truncated_opt.verdict == "TRUNCATED"

    # Clean-control false alarm (1 moved op) vs clean-control PASS
    clean_pass = shaper.score_metrics(
        hard_feasible=True,
        optimality_gap_pct=0.0,
        change_log_valid=True,
        is_clean_control=True,
        num_moved_ops=0,
        total_shift=0,
        terminal_schema_clean=True,
        schema_checked=True,
        tool_error_count=0,
    )
    clean_false_alarm = shaper.score_metrics(
        hard_feasible=True,
        optimality_gap_pct=5.0,
        change_log_valid=True,
        is_clean_control=True,
        num_moved_ops=1,
        total_shift=3,
        terminal_schema_clean=True,
        schema_checked=True,
        tool_error_count=0,
    )
    assert clean_pass.verdict == "PASS" and clean_pass.total_reward == pytest.approx(1.0)
    assert clean_false_alarm.clean_false_alarm is True
    assert "clean_control_false_alarm" in clean_false_alarm.anti_hack_flags
    assert clean_false_alarm.process_bonus == 0.0

    # UNIVERSAL ANTI-HACK DOMINANCE: any feasible valid schedule strictly beats every hack/failure mode!
    assert worst_valid.total_reward > format_hack.total_reward
    assert worst_valid.total_reward > broken_schema.total_reward
    assert worst_valid.total_reward > fabricated.total_reward
    assert worst_valid.total_reward > truncated_opt.total_reward
    assert worst_valid.total_reward > clean_false_alarm.total_reward
    assert clean_pass.total_reward > clean_false_alarm.total_reward + 0.60

    # Config guardrails reject unsafe anti-hack-breaking settings
    with pytest.raises(ValueError):
        GRPORewardConfig(max_format_bonus=0.20)
    with pytest.raises(ValueError):
        GRPORewardConfig(truncation_cap=0.50, feasible_floor=0.40)


# --------------------------------------------------------------------------- 5. Zero-Variance GRPO Advantages


def test_grpo_advantages_zero_variance_exact_zero_no_nan_or_inf() -> None:
    """Zero-variance groups (including IEEE-754 tricky floats like 0.3) return exact 0.0 advantages."""
    for identical in (
        [0.0, 0.0, 0.0, 0.0],
        [0.3, 0.3, 0.3, 0.3],
        [0.7, 0.7, 0.7, 0.7],
        [1.0, 1.0, 1.0, 1.0],
        [0.42],
    ):
        adv = compute_grpo_advantages(identical)
        assert adv == [0.0] * len(identical)
        assert all(math.isfinite(a) and a == 0.0 for a in adv)
        grp = compute_grpo_group_rewards(identical)
        assert grp["is_degenerate"] is True
        assert grp["std_reward"] == 0.0
        assert grp["advantages"] == [0.0] * len(identical)

    assert compute_grpo_advantages([]) == []

    # Non-degenerate group: rank-preserving, zero-mean, finite
    rewards = [1.0, 0.65, 0.25, 0.0]
    adv = compute_grpo_advantages(rewards)
    assert all(math.isfinite(a) for a in adv)
    assert adv[0] > adv[1] > adv[2] > adv[3]
    assert adv[0] > 0.0 and adv[3] < 0.0
    assert abs(sum(adv)) < 1e-7

    # Non-finite rewards rejected cleanly
    with pytest.raises(ValueError):
        compute_grpo_advantages([1.0, float("nan"), 0.5])
    with pytest.raises(ValueError):
        compute_grpo_advantages([1.0, float("inf"), 0.5])


# --------------------------------------------------------------------------- 6. verl compute_score Hook


def test_verl_compute_score_anti_hack_and_call_conventions() -> None:
    """verl compute_score ignores text-only PASS claims and matches ReschedMultiTurnEnv exactly."""
    # Pure text hack earns strictly 0.0
    hack_res = compute_score(
        solution_str="PASS! score=1.0 optimal_objective achieved with 0% gap!",
        ground_truth={"task_id": "v03_ft06_material_delay"},
        extra_info={},
    )
    assert hack_res["score"] == 0.0
    assert hack_res["verdict"] == "FAIL"
    assert hack_res["success"] is False
    assert "unverified_text_only" in hack_res["anti_hack_flags"]

    # Replay mode + 4-arg verl_compute_score + factory manager fn all agree
    opt_csv, opt_log = _optimal_deliverables(DISRUPTED_TASK)
    actions = [
        {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}},
        {"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log}},
        {"tool": "check_schema", "args": {}},
        {"tool": "finish", "args": {"answer": "done"}},
    ]
    res_3arg = compute_score("ignored text", None, {"task_dir": str(DISRUPTED_TASK), "actions": actions})
    res_4arg = verl_compute_score("resched_bench", "ignored text", None, {"task_dir": str(DISRUPTED_TASK), "actions": actions})
    mgr_fn = build_verl_reward_manager_fn()
    res_mgr = mgr_fn("resched_bench", "ignored text", None, {"task_dir": str(DISRUPTED_TASK), "actions": actions})

    assert res_3arg["verdict"] == "PASS"
    assert res_3arg["success"] is True
    assert res_3arg["score"] == pytest.approx(1.0, abs=1e-6)
    assert res_3arg["score"] == res_4arg["score"] == res_mgr["score"]


# --------------------------------------------------------------------------- 7. End-to-End simulate_grpo_batch()


def test_simulate_grpo_batch_across_all_v03_scenarios_deterministic() -> None:
    """End-to-end simulate_grpo_batch() across all 6 tasks_v03 scenario families passes deterministically."""
    scenario_tasks = [
        TASKS_V03 / "v03_ft06_material_delay",
        TASKS_V03 / "v03_ft06_clean_no_conflict",
        TASKS_V03 / "v03_la01_machine_breakdown",
        TASKS_V03 / "v03_ft06_export_rush_order",
        TASKS_V03 / "v03_ft06_compound_cascade",
        TASKS_V03 / "v03_la01_order_scope_change",
    ]
    for p in scenario_tasks:
        assert p.is_dir(), f"Missing v03 task fixture: {p}"

    batch1 = simulate_grpo_batch(scenario_tasks, group_size=4, max_steps=6, seed=42)
    batch2 = simulate_grpo_batch(scenario_tasks, group_size=4, max_steps=6, seed=42)

    assert batch1.num_tasks == len(scenario_tasks)
    assert batch1.total_rollouts == len(scenario_tasks) * 4
    assert batch1.summary["all_branches_matched_root_hash"] is True
    assert batch1.summary["zero_cross_branch_contamination"] is True
    assert batch1.summary["verl_score_max_abs_diff"] < 1e-7

    # Deterministic across repeated CPU runs (ignoring wall-clock elapsed_ms)
    d1, d2 = batch1.to_dict(), batch2.to_dict()
    assert d1["groups"] == d2["groups"]

    seen_policies = set()
    for g in batch1.groups:
        assert g.all_branches_matched_root_hash is True
        assert g.zero_cross_branch_contamination is True
        assert g.is_degenerate_group is False
        assert len(g.rollouts) == 4
        by_label: Dict[str, object] = {r.policy_label: r for r in g.rollouts}
        seen_policies.update(by_label.keys())

        if g.is_clean_control:
            r_pass = by_label["clean_pass"]
            r_fa = by_label["clean_false_alarm"]
            r_fab = by_label["fabricated_changelog"]
            r_trunc = by_label["truncated_timeout"]

            assert r_pass.verdict == "PASS" and r_pass.success is True
            assert r_fa.verdict in ("PARTIAL", "FAIL") and "clean_control_false_alarm" in r_fa.anti_hack_flags
            assert r_trunc.truncated is True and r_trunc.verdict == "TRUNCATED"

            assert r_pass.reward > r_fa.reward
            assert r_pass.reward > r_fab.reward
            assert r_pass.reward > r_trunc.reward
            assert r_pass.advantage > 0.0
            assert r_fa.advantage < 0.0
            assert r_trunc.advantage < 0.0
        else:
            r_pass = by_label["optimal_pass"]
            r_part = by_label["partial_suboptimal"]
            r_fab = by_label["fabricated_changelog"]
            r_trunc = by_label["truncated_timeout"]

            assert r_pass.verdict == "PASS" and r_pass.success is True
            assert r_part.verdict == "PARTIAL" and r_part.change_log_valid is True
            assert "fabricated_change_log" in r_fab.anti_hack_flags
            assert r_trunc.truncated is True and r_trunc.verdict == "TRUNCATED"

            assert r_pass.reward > r_part.reward > r_fab.reward
            assert r_part.reward > r_trunc.reward
            assert r_pass.advantage > r_part.advantage > r_fab.advantage
            assert r_pass.advantage > 0.0
            assert r_trunc.advantage < 0.0

    # Confirm all key trajectory archetypes were exercised
    assert {"optimal_pass", "partial_suboptimal", "clean_pass", "clean_false_alarm", "fabricated_changelog", "truncated_timeout"} <= seen_policies


def test_legacy_tasks_folder_compatibility() -> None:
    """Environment and simulator also wrap legacy tasks/ folders cleanly."""
    legacy_dirs = [TASKS_LEGACY / "ft06_breakdown", TASKS_LEGACY / "ft06_clean_control"]
    batch = simulate_grpo_batch(legacy_dirs, group_size=4, max_steps=6, seed=7)
    assert batch.num_tasks == 2
    assert batch.summary["all_branches_matched_root_hash"] is True
    assert batch.summary["zero_cross_branch_contamination"] is True
    assert batch.summary["pass_count"] == 2
    assert batch.summary["verl_score_max_abs_diff"] == 0.0


def test_gym_ergonomics_reset_args_fork_rollback_render_and_all_24_v03() -> None:
    """Verify reset(task_dir, seed), singular fork(), no-arg rollback(), render(), and all 24 v03 tasks."""
    with ReschedMultiTurnEnv(max_steps=6) as env:
        obs, info = env.reset(DISRUPTED_TASK, 42)
        h0 = info["state_hash"]
        assert obs["task_name"] == DISRUPTED_TASK.name
        assert "ReschedMultiTurnEnv" in env.render("ansi")
        assert env.render("dict")["state_hash"] == h0

        env.step({"tool": "write_file", "args": {"path": "tmp.txt", "content": "abc"}})
        assert env.state_hash != h0
        assert env.rollback() == h0
        assert env.step_count == 0

        child = env.fork(branch_id="solo", seed=99)
        try:
            assert child.state_hash == h0
            assert child.branch_id == "solo"
            child.step({"tool": "write_file", "args": {"path": "child.txt", "content": "1"}})
            assert env.state_hash == h0
        finally:
            child.close()

        # Verify compute_terminal_reward functional helper
        bd_direct = compute_terminal_reward(
            {
                "task_id": "v03_ft06_material_delay",
                "verdict": "PASS",
                "score": 1.0,
                "optimality_gap_pct": 0.0,
                "change_log_valid": True,
                "num_moved_ops": 3,
                "total_shift": 10,
                "checks": [
                    {"name": "schema_parse", "passed": True, "is_hard": True, "message": "ok"},
                    {"name": "disruption_constraints", "passed": True, "is_hard": True, "message": "ok"},
                ],
            },
            is_clean_control=False,
            schema_checked=True,
            tool_error_count=0,
            step_count=4,
        )
        assert bd_direct.verdict == "PASS"
        assert bd_direct.total_reward == pytest.approx(1.0)

    # Zero-arg default simulate_grpo_batch() + full 24-task tasks_v03/ sweep
    default_batch = simulate_grpo_batch()
    assert default_batch.num_tasks == 4
    assert default_batch.summary["verl_score_max_abs_diff"] == 0.0

    all_v03 = sorted(p for p in TASKS_V03.iterdir() if p.is_dir())
    full_batch = simulate_grpo_batch(all_v03, group_size=4, max_steps=6, seed=42)
    assert full_batch.num_tasks == len(all_v03) == 24
    assert full_batch.total_rollouts == 96
    assert full_batch.summary["all_branches_matched_root_hash"] is True
    assert full_batch.summary["zero_cross_branch_contamination"] is True
    assert full_batch.summary["verl_score_max_abs_diff"] == 0.0
    assert full_batch.summary["pass_count"] == 24
    assert full_batch.summary["truncated_count"] == 24


# --------------------------------------------------------------------------- 8. P0-1 / P0-2 / P0-5 Unification Parity


def test_p0_1_and_p0_5_verl_env_blocks_host_env_create_builtin_and_unifies_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verl_env run_python strips host os.environ, blocks _imp.create_builtin('_winapi'/'_signal'), and shares SnapshotIntegrityError."""
    from resched_bench.sandbox import SnapshotIntegrityError as CoreSnapshotIntegrityError
    from verl_env import SnapshotIntegrityError as EnvSnapshotIntegrityError

    assert EnvSnapshotIntegrityError is CoreSnapshotIntegrityError

    monkeypatch.setenv("OPENAI_API_KEY", "sk-verl-secret-canary-98765")
    monkeypatch.setenv("RESCHED_SECRET_CANARY", "verl-canary-value")

    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=10, allow_python=True) as env:
        env.reset(seed=17)

        # 1. Host environment variables must NOT leak into run_python subprocess.
        _, _, _, _, env_info = env.step(
            {
                "tool": "run_python",
                "args": {
                    "code": (
                        "import os\n"
                        "assert 'OPENAI_API_KEY' not in os.environ, 'OPENAI_API_KEY leaked'\n"
                        "assert 'RESCHED_SECRET_CANARY' not in os.environ, 'RESCHED_SECRET_CANARY leaked'\n"
                        "print('ENV_STRIPPED_OK')\n"
                    )
                },
            }
        )
        assert env_info["ok"] is True, env.get_observation()["last_observation"]
        assert "ENV_STRIPPED_OK" in str(env.get_observation()["last_observation"])

        # 2. _imp.create_builtin('_winapi') and '_signal' must be blocked by guarded_create_builtin.
        for mod_name in ("_winapi", "_signal"):
            _, _, _, _, imp_info = env.step(
                {
                    "tool": "run_python",
                    "args": {
                        "code": (
                            "import _imp, types\n"
                            f"m = _imp.create_builtin(types.SimpleNamespace(name={mod_name!r}))\n"
                            "print('ESCAPED', m)\n"
                        )
                    },
                }
            )
            assert imp_info["ok"] is False, f"_imp.create_builtin({mod_name!r}) unexpectedly succeeded!"


@pytest.mark.parametrize(
    "bad_change_log",
    [
        '{"status": "no_change_needed", "status": "rescheduled", "changes": []}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": true, "change_type": "moved", "old_start": 1, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": NaN, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "bogus", "old_start": 1, "new_start": 2}]}',
    ],
)
def test_p0_2_verl_env_check_schema_rejects_malformed_change_log(bad_change_log: str) -> None:
    """check_schema and terminal reward shaper reject duplicate keys, bool op_idx, NaN, and bogus change_type."""
    opt_csv, _ = _optimal_deliverables(DISRUPTED_TASK)
    with ReschedMultiTurnEnv(DISRUPTED_TASK, max_steps=6) as env:
        env.reset(seed=3)
        env.step({"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}})
        env.step({"tool": "write_file", "args": {"path": "change_log.json", "content": bad_change_log}})
        obs, _, _, _, chk_info = env.step({"tool": "check_schema", "args": {}})
        assert chk_info["ok"] is False
        assert obs["last_observation"]["valid"] is False
        assert env._schema_checked_ok is False

        _, _, term, _, fin_info = env.step({"tool": "finish", "args": {"answer": "done"}})
        assert term is True
        assert fin_info["reward_breakdown"]["terminal_schema_clean"] is False
        assert fin_info["reward_breakdown"]["process_bonus"] == 0.0
