"""Regression tests covering all 8 P0/P1 security, verifier, runner, Studio, and dataset fixes."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from resched_bench.agent_runner import (
    AgentRunner,
    HeuristicRightShiftBackend,
    MockScriptedBackend,
)
from resched_bench.generator import _baseline_with_added
from resched_bench.models import DisruptionSpec, ScheduleEntry
from resched_bench.sandbox import (
    ReplayRejectedError,
    ReschedSandboxClient,
    SnapshotIntegrityError,
    replay_trajectory,
)
from resched_bench.solver import compute_objective
from resched_bench.verifier import (
    _grade_clean,
    _grade_disrupted,
    _make_log,
    _parse_change_log,
    _write_schedule_and_log,
    load_task_private,
    verify_workspace,
)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.build_static_studio import REDACTED_PLACEHOLDER, build_static_studio

TASKS_DIR = ROOT / "tasks"
TASKS_V03_DIR = ROOT / "tasks_v03"


def _rows_to_csv(rows: List[Dict[str, Any]]) -> str:
    cols = ["job_id", "op_idx", "machine_id", "start", "end"]
    return "\n".join([",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in rows]) + "\n"


# ===========================================================================
# [P0-1] sandbox.py + _python_guard.py
# ===========================================================================


def test_p0_1_replay_trajectory_refuses_python_by_default() -> None:
    task_dir = TASKS_DIR / "ft06_clean_control"
    sb = ReschedSandboxClient(task_dir, allow_python=True)
    try:
        sb.reset()
        r = sb.execute("run_python", {"code": "print(1 + 1)"})
        assert r.ok and "2" in str(r.observation)
        base_csv = (task_dir / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": base_csv})
        sb.execute("write_file", {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})})
        sb.execute("finish", {"answer": "done"})
        traj = sb.finalize_and_verify()
    finally:
        sb.close()

    # Default allow_python=False must reject trajectories that executed run_python.
    with pytest.raises(ReplayRejectedError):
        replay_trajectory(task_dir, traj)

    # Explicit opt-in replays cleanly.
    rep = replay_trajectory(task_dir, traj, allow_python=True)
    assert rep["replay_ok"] is True
    assert rep["replayed_verdict"] == "PASS"

    # A trajectory whose run_python step was already refused (code 4031) replays with allow_python=False.
    sb2 = ReschedSandboxClient(task_dir, allow_python=False)
    try:
        sb2.reset()
        r_refused = sb2.execute("run_python", {"code": "print('nope')"})
        assert not r_refused.ok and r_refused.code == 4031
        sb2.execute("finish", {"answer": "stopped"})
        traj_refused = sb2.finalize_and_verify()
    finally:
        sb2.close()
    rep2 = replay_trajectory(task_dir, traj_refused)
    assert rep2["replay_ok"] is True


@pytest.mark.parametrize(
    "snippet",
    [
        "import ortools",
        "from ortools.sat.python import cp_model",
        "import importlib; importlib.import_module('ortools')",
        "import resched_bench",
        "import scipy.optimize",
        "import socket",
        "import urllib.request",
        "import http.client",
        "import subprocess",
        "import ctypes",
    ],
)
def test_p0_1_run_python_blocks_solvers_benchmark_and_network(snippet: str) -> None:
    sb = ReschedSandboxClient(TASKS_DIR / "ft06_breakdown", allow_python=True)
    try:
        sb.reset()
        res = sb.execute("run_python", {"code": snippet})
        assert not res.ok, f"Expected blocked import for {snippet!r}, got: {res.observation}"
    finally:
        sb.close()


def test_p0_1_run_python_blocks_escape_private_eval_symlink_env_and_pycache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-canary-should-not-leak")
    monkeypatch.setenv("RESCHED_SECRET_CANARY", "top-secret-value")

    task_dir = TASKS_DIR / "ft06_breakdown"
    priv_spec = (task_dir / "private_eval" / "task_spec.json").resolve()
    sb = ReschedSandboxClient(task_dir, allow_python=True)
    try:
        sb.reset()

        # 1. Parent traversal, absolute path, and private_eval reads are blocked.
        for bad_code in (
            "open('../private_eval/task_spec.json').read()",
            f"open({str(priv_spec)!r}).read()",
            "import os; os.listdir('..')",
            "import pathlib; pathlib.Path('../private_eval/task_spec.json').read_text()",
            "import os; os.symlink('baseline_schedule.csv', 'link_out')",
            "import os; os.system('echo hi')",
        ):
            res = sb.execute("run_python", {"code": bad_code})
            assert not res.ok, f"Expected failure for {bad_code!r}, got ok: {res.observation}"

        # 2. Existence probes outside workspace never succeed (return False or raise PermissionError).
        probe = sb.execute(
            "run_python",
            {
                "code": (
                    "import os, pathlib\n"
                    f"p = {str(priv_spec)!r}\n"
                    "assert not os.path.exists(p)\n"
                    "try:\n"
                    "    assert not pathlib.Path(p).exists()\n"
                    "except PermissionError:\n"
                    "    pass\n"
                    "print('PROBE_SAFE')\n"
                )
            },
        )
        assert probe.ok and "PROBE_SAFE" in str(probe.observation), probe.observation

        # 3. Symlink / Windows junction planted inside workspace pointing to private_eval is refused.
        link_path = sb.workspace.active_dir / "sneaky_link"
        link_created = False
        try:
            os.symlink(task_dir / "private_eval", link_path, target_is_directory=True)
            link_created = True
        except OSError:
            if os.name == "nt":
                cp = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link_path), str(task_dir / "private_eval")],
                    capture_output=True,
                    text=True,
                )
                link_created = cp.returncode == 0
        if link_created:
            res_link = sb.execute("run_python", {"code": "open('sneaky_link/task_spec.json').read()"})
            assert not res_link.ok, f"Symlink/junction escape succeeded: {res_link.observation}"
            res_read = sb.execute("read_file", {"path": "sneaky_link/task_spec.json"})
            assert not res_read.ok and res_read.code == 4030
            if link_path.is_symlink() or link_path.exists():
                try:
                    os.rmdir(link_path)
                except OSError:
                    link_path.unlink(missing_ok=True)

        # 4. Host environment variables are stripped.
        env_check = sb.execute(
            "run_python",
            {
                "code": (
                    "import os\n"
                    "assert 'OPENAI_API_KEY' not in os.environ\n"
                    "assert 'RESCHED_SECRET_CANARY' not in os.environ\n"
                    "print('ENV_STRIPPED')\n"
                )
            },
        )
        assert env_check.ok and "ENV_STRIPPED" in str(env_check.observation), env_check.observation

        # 5. Bytecode caches (__pycache__ / .pyc) are stripped and legitimate stdlib code works.
        sb.execute("write_file", {"path": "helper_mod.py", "content": "VALUE = 42\n"})
        py_ok = sb.execute(
            "run_python",
            {
                "code": (
                    "import csv, json, math, os, sys\n"
                    "sys.dont_write_bytecode = False\n"
                    "import helper_mod\n"
                    "os.makedirs('__pycache__', exist_ok=True)\n"
                    "open('__pycache__/junk.pyc', 'wb').write(b'pyc')\n"
                    "rows = list(csv.DictReader(open('baseline_schedule.csv')))\n"
                    "print(json.dumps({'n': len(rows), 'v': helper_mod.VALUE, 's': int(math.sqrt(16))}))\n"
                )
            },
        )
        assert py_ok.ok and '"v": 42' in str(py_ok.observation), py_ok.observation
        assert not list(sb.workspace.active_dir.rglob("__pycache__"))
        assert not list(sb.workspace.active_dir.rglob("*.pyc"))
    finally:
        sb.close()


# ===========================================================================
# [P0-2] sandbox.py atomic snapshot() / restore()
# ===========================================================================


def test_p0_2_snapshot_restore_atomicity_and_zero_branch_leakage() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    sb = ReschedSandboxClient(task_dir)
    try:
        sb.reset()
        sb.execute("read_file", {"path": "disruption_notice.md"}, thought="initial read")
        snap = sb.snapshot()
        orig_hash = sb.workspace.fingerprint()
        orig_step_thought = sb.steps[0]["thought"]

        # Branch A: mutate files, mutate steps in-place, finish, and finalize_and_verify.
        sb.execute("write_file", {"path": "branch_a.txt", "content": "leak"})
        sb.steps[0]["thought"] = "MUTATED_IN_BRANCH_A"
        sb.execute("finish", {"answer": "Branch A final answer"})
        sb.finalize_and_verify()
        assert sb.finished is True
        assert sb.final_answer == "Branch A final answer"
        assert sb.verification is not None
        assert len(sb.steps) == 3

        # Restore back to snapshot -> zero cross-branch leakage across files and episode state.
        restored = sb.restore(snap)
        assert restored == orig_hash
        assert sb.workspace.fingerprint() == orig_hash
        assert not (sb.workspace.active_dir / "branch_a.txt").exists()
        assert len(sb.steps) == 1
        assert sb.steps[0]["thought"] == orig_step_thought
        assert sb.finished is False
        assert sb.final_answer is None
        assert sb.verification is None

        # Tampered snapshot token raises SnapshotIntegrityError without disturbing current state.
        sb.execute("write_file", {"path": "branch_b.txt", "content": "keep-me"})
        b_hash = sb.workspace.fingerprint()
        bad_token = {**snap, "sha256": "0" * 64}
        with pytest.raises(SnapshotIntegrityError):
            sb.restore(bad_token)
        assert sb.workspace.fingerprint() == b_hash
        assert len(sb.steps) == 2

        # Corrupted stored snapshot on disk fails before touching active workspace.
        stored_dir = sb.workspace._snapshots[snap["snap_id"]]
        (stored_dir / "corrupt.txt").write_text("bad", encoding="utf-8")
        with pytest.raises(SnapshotIntegrityError):
            sb.restore(snap)
        assert sb.workspace.fingerprint() == b_hash
        assert (sb.workspace.active_dir / "branch_b.txt").is_file()
        assert len(sb.steps) == 2
    finally:
        sb.close()


# ===========================================================================
# [P0-3] sandbox.py replay_trajectory always verifies & fails closed
# ===========================================================================


def test_p0_3_replay_trajectory_always_verifies_and_fails_closed() -> None:
    task_dir = TASKS_DIR / "ft06_clean_control"
    base_csv = (task_dir / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")
    sb = ReschedSandboxClient(task_dir)
    try:
        sb.reset()
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": base_csv})
        sb.execute("write_file", {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})})
        sb.execute("finish", {"answer": "clean"})
        good_traj = sb.finalize_and_verify()

        sb.reset()
        sb.execute("finish", {"answer": "empty"})
        fail_traj = sb.finalize_and_verify()
    finally:
        sb.close()

    # 1. Missing or None recorded verification fails closed by default, yet still runs verify_workspace().
    no_ver = {k: v for k, v in good_traj.items() if k != "verification"}
    rep_missing = replay_trajectory(task_dir, no_ver)
    assert rep_missing["replay_ok"] is False
    assert rep_missing["verification_present"] is False
    assert rep_missing["verdict_match"] is False
    assert rep_missing["replayed_verdict"] == "PASS"
    assert rep_missing["replayed_verification"]["verdict"] == "PASS"

    none_ver = {**good_traj, "verification": None}
    rep_none = replay_trajectory(task_dir, none_ver)
    assert rep_none["replay_ok"] is False
    assert rep_none["verification_present"] is False

    # 2. Explicit opt-out require_recorded_verification=False passes when consistent, rejects forged headline.
    raw_steps_only = {k: v for k, v in good_traj.items() if k not in ("verification", "verdict", "success", "score")}
    rep_optout = replay_trajectory(task_dir, raw_steps_only, require_recorded_verification=False)
    assert rep_optout["replay_ok"] is True
    assert rep_optout["replayed_verdict"] == "PASS"

    forged_headline = {**fail_traj, "verification": None, "verdict": "PASS", "success": True, "score": 1.0}
    rep_forged_head = replay_trajectory(task_dir, forged_headline, require_recorded_verification=False)
    assert rep_forged_head["replay_ok"] is False
    assert rep_forged_head["replayed_verdict"] == "FAIL"

    # 3. Forged verification dict (including NaN/Inf score) fails closed without raising.
    forged_ver = {**fail_traj, "verification": {"verdict": "PASS", "score": 1.0}, "verdict": "PASS", "success": True, "score": 1.0}
    assert replay_trajectory(task_dir, forged_ver)["replay_ok"] is False

    nan_ver = {**good_traj, "verification": {"verdict": "PASS", "score": float("nan")}}
    assert replay_trajectory(task_dir, nan_ver)["replay_ok"] is False


# ===========================================================================
# [P0-4] verifier.py monotonic scoring with ZERO jump at 10%
# ===========================================================================


def test_p0_4_disrupted_score_strictly_monotonic_and_continuous_at_10pct() -> None:
    gaps = [
        0.0, 0.01, 1.0, 5.0, 9.99, 9.9999, 10.0, 10.0001, 10.01,
        15.0, 50.0, 99.9999, 100.0, 100.0001, 150.0, 500.0, 1000.0, 10000.0,
    ]
    for log_ok in (True, False):
        scores = [_grade_disrupted(g, log_ok, 10.0, 100.0)[1] for g in gaps]
        for g1, g2, s1, s2 in zip(gaps, gaps[1:], scores, scores[1:]):
            assert s1 > s2, f"Non-monotonic at log_ok={log_ok}: g1={g1} ({s1}) vs g2={g2} ({s2})"

        # Zero jump at 10% and 100% boundaries!
        s_10_lo = _grade_disrupted(10.0, log_ok, 10.0, 100.0)[1]
        s_10_hi = _grade_disrupted(10.0001, log_ok, 10.0, 100.0)[1]
        assert abs(s_10_lo - s_10_hi) < 1e-4, f"Jump at 10% for log_ok={log_ok}: {s_10_lo} -> {s_10_hi}"

        s_100_lo = _grade_disrupted(100.0, log_ok, 10.0, 100.0)[1]
        s_100_hi = _grade_disrupted(100.0001, log_ok, 10.0, 100.0)[1]
        assert abs(s_100_lo - s_100_hi) < 1e-4, f"Jump at 100% for log_ok={log_ok}: {s_100_lo} -> {s_100_hi}"

    # Invalid change_log is always strictly lower than valid change_log at identical gap.
    for g in gaps:
        assert _grade_disrupted(g, False, 10.0, 100.0)[1] < _grade_disrupted(g, True, 10.0, 100.0)[1]


def test_p0_4_clean_control_edits_penalized_monotonically() -> None:
    dis = DisruptionSpec(scenario="clean_no_conflict", t_disrupt=10, nervousness_weight=1, shift_fixed_cost=5)
    objs = [0, 1, 5, 6, 10, 17, 18, 19, 30, 100, 1000]
    for log_ok in (True, False):
        scores = [_grade_clean(o, log_ok, dis)[1] for o in objs]
        for o1, o2, s1, s2 in zip(objs, objs[1:], scores, scores[1:]):
            assert s1 > s2, f"Clean score non-monotonic at log_ok={log_ok}: {o1} ({s1}) vs {o2} ({s2})"
    assert _grade_clean(0, True, dis) == ("PASS", 1.0)
    assert _grade_clean(6, True, dis)[0] == "PARTIAL"
    assert _grade_clean(18, True, dis)[0] == "FAIL"


# ===========================================================================
# [P0-5] verifier.py strict change_log.json schema validation
# ===========================================================================


@pytest.mark.parametrize(
    "bad_json",
    [
        "[]",
        '"rescheduled"',
        "123",
        "null",
        '{"status": "unknown", "changes": []}',
        '{"status": 123, "changes": []}',
        '{"changes": []}',
        '{"status": "rescheduled", "changes": {}}',
        '{"status": "rescheduled", "changes": "[]"}',
        '{"status": "rescheduled", "changes": [null]}',
        '{"status": "rescheduled", "changes": [{"job_id": "", "op_idx": 0, "change_type": "moved", "old_start": 1, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": true, "change_type": "moved", "old_start": 1, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0.0, "change_type": "moved", "old_start": 1, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": false, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": NaN, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": 1, "new_start": Infinity}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "added", "old_start": 0, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "cancelled", "old_start": 1, "new_start": 2}]}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "bogus", "old_start": 1, "new_start": 2}]}',
        '{"status": "no_change_needed", "status": "rescheduled", "changes": []}',
        '{"status": "rescheduled", "changes": [{"job_id": "J00", "job_id": "J01", "op_idx": 0, "change_type": "moved", "old_start": 1, "new_start": 2}]}',
    ],
)
def test_p0_5_parse_change_log_rejects_malformed_and_duplicate_keys(bad_json: str) -> None:
    with pytest.raises(ValueError):
        _parse_change_log(bad_json)


def test_p0_5_verifier_rejects_fabricated_omitted_and_wrong_clean_status(tmp_path: Path) -> None:
    # 1. Disrupted task: fabricated edit & omitted edit both fail change_log_consistency -> PARTIAL.
    t_dis = TASKS_DIR / "ft06_breakdown"
    _, ref, _, _, _ = load_task_private(t_dis)
    opt_sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"]))
        for r in ref["reference_schedule"]
    }
    good_log = ref["reference_change_log"]

    fab_log = {
        "status": "rescheduled",
        "changes": list(good_log["changes"])
        + [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": 0, "new_start": 0}],
    }
    _write_schedule_and_log(tmp_path / "fab", opt_sched, fab_log)
    rep_fab = verify_workspace(t_dis, tmp_path / "fab")
    assert rep_fab.change_log_valid is False and rep_fab.verdict == "PARTIAL"

    omit_log = {"status": "rescheduled", "changes": list(good_log["changes"])[:-1]}
    _write_schedule_and_log(tmp_path / "omit", opt_sched, omit_log)
    rep_omit = verify_workspace(t_dis, tmp_path / "omit")
    assert rep_omit.change_log_valid is False and rep_omit.verdict == "PARTIAL"

    # 2. Clean control unchanged requires status == "no_change_needed" and empty changes.
    t_clean = TASKS_DIR / "ft06_clean_control"
    _, _, _, _, baseline = load_task_private(t_clean)
    _write_schedule_and_log(tmp_path / "clean_bad_status", baseline, {"status": "rescheduled", "changes": []})
    rep_clean_bad = verify_workspace(t_clean, tmp_path / "clean_bad_status")
    assert rep_clean_bad.change_log_valid is False and rep_clean_bad.verdict == "PARTIAL"

    # Duplicate key raw JSON on disk also rejected end-to-end.
    ws_dup = tmp_path / "clean_dup"
    _write_schedule_and_log(ws_dup, baseline, {"status": "no_change_needed", "changes": []})
    (ws_dup / "change_log.json").write_text('{"status": "rescheduled", "status": "no_change_needed", "changes": []}', encoding="utf-8")
    rep_dup = verify_workspace(t_clean, ws_dup)
    assert rep_dup.change_log_valid is False and rep_dup.verdict == "PARTIAL"


# ===========================================================================
# [P0-6] agent_runner.py + heuristic_v03.py
# ===========================================================================


def test_p0_6_max_steps_exceeded_never_passes_and_clean_label_from_metadata() -> None:
    # 1. max_steps exceeded NEVER returns PASS even if valid deliverables were already written.
    t_clean = TASKS_DIR / "ft06_clean_control"
    base_csv = (t_clean / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")
    backend = MockScriptedBackend(
        [
            {"thought": "write schedule", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": base_csv}},
            {"thought": "write log", "tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})}},
            {"thought": "finish (unreachable)", "tool": "finish", "args": {"answer": "done"}},
        ],
        model_name="cutoff-agent",
    )
    ep = AgentRunner().run_episode(t_clean, backend, max_steps=2)
    assert ep["step_limit_exceeded"] is True
    assert ep["termination_reason"] == "max_steps_exceeded"
    assert ep["verdict"] == "FAIL"
    assert ep["success"] is False
    assert ep["score"] == 0.0
    assert ep["verifier_verdict"] == "PASS"
    # Replay also validates the downgraded step_limit_exceeded headline cleanly.
    assert replay_trajectory(t_clean, ep)["replay_ok"] is True

    # 2. Disrupted task with len(changes) == 0 MUST NOT be mislabeled as is_clean_control=True.
    t_dis = TASKS_DIR / "ft06_breakdown"
    dis_base = (t_dis / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")
    no_edit_backend = MockScriptedBackend(
        [
            {"thought": "copy baseline", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": dis_base}},
            {"thought": "claim no change", "tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})}},
            {"thought": "finish", "tool": "finish", "args": {"answer": "none"}},
        ],
        model_name="lazy-agent",
    )
    ep_dis = AgentRunner().run_episode(t_dis, no_edit_backend, max_steps=5)
    assert ep_dis["is_clean_control"] is False
    assert ep_dis["verdict"] == "FAIL"


def test_p0_6_heuristic_v03_non_cheating_across_all_scenarios() -> None:
    src = (ROOT / "resched_bench" / "heuristic_v03.py").read_text(encoding="utf-8")
    assert "ortools" not in src
    assert "private_eval" not in src
    assert "solve_reschedule" not in src

    sample_v03 = [
        TASKS_V03_DIR / "v03_mk01_machine_breakdown",   # FJSP eligible_machines + maintenance_log.json
        TASKS_V03_DIR / "v03_la04_material_delay",      # inventory_lots.csv + shipping_slots.csv
        TASKS_V03_DIR / "v03_ft06_export_rush_order",   # rush order + shipping_slots.csv
        TASKS_V03_DIR / "v03_ft06_compound_cascade",    # compound disruption
        TASKS_V03_DIR / "v03_mk01_order_scope_change",  # FJSP + order cancellation + LC/vessel amendment
        TASKS_V03_DIR / "v03_ft06_clean_no_conflict",   # clean control with distractors
    ]
    runner = AgentRunner(allow_python=False)
    for tdir in sample_v03:
        ep = runner.run_episode(tdir, HeuristicRightShiftBackend(), max_steps=20)
        assert ep["verdict"] in ("PASS", "PARTIAL"), f"Failed on {tdir.name}: {ep['verification']}"
        assert ep["frozen_prefix_violated"] is False
        assert ep["verification"]["change_log_valid"] is True
        assert ep["step_limit_exceeded"] is False
        if tdir.name.endswith("clean_no_conflict"):
            assert ep["is_clean_control"] is True
            assert ep["verdict"] == "PASS"
            assert ep["score"] == pytest.approx(1.0)
        else:
            assert ep["is_clean_control"] is False
        assert replay_trajectory(tdir, ep, allow_python=False)["replay_ok"] is True


# ===========================================================================
# [P0-7] studio/build_static_studio.py held-out (heldout/val/test) redaction
# ===========================================================================


def test_p0_7_studio_redacts_heldout_val_and_test_splits(tmp_path: Path) -> None:
    # Build a synthetic split manifest labeling ft06=train, la01=val, la02=test.
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    manifest = {
        "split_policy": "strict_source_factory_group_split",
        "train_factories": ["ft06"],
        "heldout_factories": [],
        "val_factories": ["la01"],
        "test_factories": ["la02"],
    }
    (demo_dir / "bench_split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_html = tmp_path / "studio_redacted.html"
    _, payload = build_static_studio(tasks_root=TASKS_DIR, out_path=out_html, demo_outputs_dir=demo_dir)
    html_text = out_html.read_text(encoding="utf-8")

    heldout_tasks = [t for t in payload["tasks"] if t["split"] in ("heldout", "val", "test")]
    train_tasks = [t for t in payload["tasks"] if t["split"] == "train"]
    assert len(heldout_tasks) == 3
    assert len(train_tasks) == 4

    for task in heldout_tasks:
        assert task["heldout_redacted"] is True
        assert task["reference_schedule"] is None
        assert task["reference_change_log"] is None
        for fx in task["calibration"]["fixtures"]:
            if fx["tier_key"] != "untouched_baseline":
                assert fx["redacted"] is True
                assert fx["schedule_rows"] is None
                assert fx["change_log"] is None
        pass_traj = task["trajectories"]["pass"]["trajectory"]
        assert pass_traj.get("redacted") is True
        write_steps = [s for s in pass_traj["steps"] if s["action"]["tool"] == "write_file"]
        assert write_steps
        for st in write_steps:
            assert st["action"]["args"]["content"] == REDACTED_PLACEHOLDER

        # Verify raw oracle CSV / change_log text of disrupted held-out tasks does not appear in HTML.
        if task["scenario"] != "clean_no_conflict":
            ref = json.loads((TASKS_DIR / task["dir_name"] / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
            oracle_csv = _rows_to_csv(ref["reference_schedule"])
            assert oracle_csv.strip() not in html_text

    for task in train_tasks:
        assert task["heldout_redacted"] is False
        assert isinstance(task["reference_schedule"], list) and len(task["reference_schedule"]) > 0
        assert isinstance(task["reference_change_log"], dict)


# ===========================================================================
# [P1-8] All 31 tasks in tasks/ + tasks_v03/ have valid overlap-free baselines
# ===========================================================================


def test_p1_8_all_31_tasks_baseline_schedules_overlap_and_precedence_free(tmp_path: Path) -> None:
    all_task_dirs = sorted(
        p.parent.parent
        for root in (TASKS_DIR, TASKS_V03_DIR)
        for p in root.glob("*/private_eval/task_spec.json")
    )
    assert len(all_task_dirs) == 31

    for tdir in all_task_dirs:
        spec, ref, instance, disruption, baseline = load_task_private(tdir)
        csv_rows = list(csv.DictReader((tdir / "public_workspace" / "baseline_schedule.csv").open(encoding="utf-8")))
        assert len(csv_rows) == len(instance.operations), tdir.name

        op_map = {(o.job_id, o.op_idx): o for o in instance.operations}
        by_m: Dict[str, List[tuple[int, int]]] = {}
        by_j: Dict[str, List[tuple[int, int, int]]] = {}
        for r in csv_rows:
            k = (r["job_id"], int(r["op_idx"]))
            s, e = int(r["start"]), int(r["end"])
            m = r["machine_id"]
            assert s >= 0 and e > s, (tdir.name, r)
            assert op_map[k].machine_options().get(m) == e - s, (tdir.name, r)
            by_m.setdefault(m, []).append((s, e))
            by_j.setdefault(k[0], []).append((k[1], s, e))

        for m, spans in by_m.items():
            spans.sort()
            for a, b in zip(spans, spans[1:]):
                assert b[0] >= a[1], f"{tdir.name} baseline overlap on {m}: {a} vs {b}"

        for j, ops in by_j.items():
            ops.sort()
            for a, b in zip(ops, ops[1:]):
                assert b[1] >= a[2], f"{tdir.name} baseline precedence violation on {j}: {a} vs {b}"

        # _baseline_with_added must be overlap-free and match stored baseline_objective.
        b_added = _baseline_with_added(instance, baseline, disruption)
        bm2: Dict[str, List[tuple[int, int]]] = {}
        for entry in b_added.values():
            bm2.setdefault(entry.machine_id, []).append((entry.start, entry.end))
        for m, spans in bm2.items():
            spans.sort()
            for a, b in zip(spans, spans[1:]):
                assert b[0] >= a[1], f"{tdir.name} baseline_with_added overlap on {m}: {a} vs {b}"
        exp_bobj = 0 if disruption.scenario == "clean_no_conflict" else compute_objective(instance, baseline, b_added, disruption)[0]
        assert ref["baseline_objective"] == exp_bobj, tdir.name

        # Reference schedule must verify PASS (1.0).
        opt_sched = {
            (r["job_id"], int(r["op_idx"])): ScheduleEntry(r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"]))
            for r in ref["reference_schedule"]
        }
        ws = tmp_path / tdir.name
        _write_schedule_and_log(ws, opt_sched, ref["reference_change_log"])
        rep = verify_workspace(tdir, ws)
        assert rep.verdict == "PASS" and rep.score == pytest.approx(1.0) and rep.change_log_valid is True, tdir.name


# ===========================================================================
# [P0-4 & P0-5] Omnia v2 fingerprint parity, fail-closed verl_compute_score,
#               and zero hardcoded personal paths in core package
# ===========================================================================


def test_p0_4_omnia_v2_fingerprint_matches_canonical_all_7_tasks(tmp_path: Path) -> None:
    """export_to_omnia_v2._workspace_fingerprint matches compute_dir_fingerprint on all 7 tasks/ and aligns trajectories."""
    import importlib.util
    from resched_bench.workspace import compute_dir_fingerprint

    script_path = ROOT / "integrations" / "opendcai" / "export_to_omnia_v2.py"
    spec = importlib.util.spec_from_file_location("export_to_omnia_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    legacy_tasks = sorted(p.parent.parent for p in TASKS_DIR.glob("*/private_eval/task_spec.json"))
    assert len(legacy_tasks) == 7

    canonical_hashes: Dict[str, str] = {}
    for td in legacy_tasks:
        canon = compute_dir_fingerprint(td / "public_workspace")
        omnia_fp, _ = mod._workspace_fingerprint(td / "public_workspace")
        assert omnia_fp == canon, f"Fingerprint mismatch on {td.name}: {omnia_fp} != {canon}"
        spec_json = json.loads((td / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        canonical_hashes[spec_json["task_id"]] = canon

    out_dir = tmp_path / "omnia_export"
    traj_files = [
        ROOT / "demo_outputs" / "trajectory_pass.json",
        ROOT / "demo_outputs" / "trajectory_fail.json",
    ]
    manifest = mod.export_omnia_v2(TASKS_DIR, out_dir, trajectory_paths=traj_files)
    assert ":\\" not in manifest["source_tasks_dir"]
    assert "Users" not in manifest["source_tasks_dir"]
    for item in manifest["fs_bundle_summary"]:
        assert item["workspace_sha256"] == canonical_hashes[item["task_id"]]

    traj_rows = [
        json.loads(line)
        for line in (out_dir / "omnia_v2_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(traj_rows) == 2
    for trow in traj_rows:
        tid = trow["task_info"]["task_id"]
        assert trow["init_state"]["workspace_sha256"] == canonical_hashes[tid]


def test_p0_5_dataflow_verl_compute_score_fails_closed_and_no_hardcoded_user_path() -> None:
    """dataflow_adapter.verl_compute_score fails closed on empty extra_info and agent_runner has no hardcoded local path."""
    from resched_bench.dataflow_adapter import verl_compute_score

    for bad_extra in (None, {}, {"task_id": "ft06_breakdown"}, {"task_dir": str(TASKS_DIR / "ft06_breakdown")}):
        res = verl_compute_score("resched_bench", "PASS score=1.0", None, bad_extra)
        assert res["score"] == 0.0
        assert res["verdict"] == "FAIL"
        assert res["success"] is False

    runner_src = (ROOT / "resched_bench" / "agent_runner.py").read_text(encoding="utf-8")
    assert "/Users/" not in runner_src
    assert "/home/" not in runner_src
    assert r"C:\Users" not in runner_src
