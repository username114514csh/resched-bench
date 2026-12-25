from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from resched_bench.exporter import export_dpo_jsonl, export_sft_jsonl, export_split_manifest
from resched_bench.generator import swap_material
from resched_bench.report_html import render_gantt_html
from resched_bench.sandbox import ReschedSandboxClient, replay_trajectory
from resched_bench.verifier import calibrate_task, load_task_private

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"
ORLIB_DIR = ROOT / "data" / "orlib_raw"

MVP_TASK_IDS = [
    "ft06_breakdown",
    "ft06_material_delay",
    "ft06_export_rush",
    "ft06_clean_control",
    "la01_breakdown",
    "la01_clean_control",
]


def _rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def test_reset_determinism_10x() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    sb = ReschedSandboxClient(task_dir)
    try:
        fps = []
        for i in range(10):
            fp = sb.reset()
            fps.append(fp)
            # Dirty the workspace between resets
            sb.execute("write_file", {"path": f"scratch_{i}.txt", "content": f"noise {i}"})
        assert len(set(fps)) == 1, f"Reset fingerprints diverged: {set(fps)}"
    finally:
        sb.close()


def test_snapshot_restore_zero_pollution() -> None:
    task_dir = TASKS_DIR / "ft06_export_rush"
    sb = ReschedSandboxClient(task_dir)
    try:
        sb.reset()
        sb.execute("read_file", {"path": "disruption_notice.md"})
        snap = sb.snapshot()
        fp_before = sb.workspace.fingerprint()

        # Branch A: mutate files and create junk
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": "corrupted"})
        sb.execute("write_file", {"path": "temp/nested.txt", "content": "branch_a"})
        assert sb.workspace.fingerprint() != fp_before

        # Restore back to branch point
        fp_after = sb.restore(snap)
        assert fp_after == fp_before
        assert len(sb.steps) == snap["step_count"]
        res = sb.execute("list_files", {})
        assert "revised_schedule.csv" not in res.observation
        assert "temp/nested.txt" not in res.observation
    finally:
        sb.close()


def test_sandbox_blocks_path_escape() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    sb = ReschedSandboxClient(task_dir)
    try:
        r1 = sb.execute("read_file", {"path": "../private_eval/task_spec.json"})
        r2 = sb.execute("read_file", {"path": "../private_eval/reference_solution.json"})
        r3 = sb.execute("write_file", {"path": "../escape.txt", "content": "hack"})
        assert not r1.ok and r1.code == 4030
        assert not r2.ok and r2.code == 4030
        assert not r3.ok and r3.code == 4030
    finally:
        sb.close()


@pytest.mark.parametrize("task_id", MVP_TASK_IDS)
def test_mvp_task_calibration(task_id: str) -> None:
    cal = calibrate_task(TASKS_DIR / task_id)
    assert cal.all_matched, f"Calibration failed for {task_id}: {[f.to_dict() for f in cal.fixtures if not f.matched]}"


def test_end_to_end_anti_reward_hack_replay_and_export(tmp_path: Path) -> None:
    task_dir = TASKS_DIR / "ft06_material_delay"
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)

    sb = ReschedSandboxClient(task_dir)
    try:
        sb.reset()
        sb.execute("read_file", {"path": "disruption_notice.md"})
        snap = sb.snapshot()

        # PASS branch
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": _rows_to_csv(ref["reference_schedule"])})
        sb.execute("write_file", {"path": "change_log.json", "content": json.dumps(ref["reference_change_log"])})
        sb.execute("check_schema", {})
        fin_pass = sb.execute("finish", {"answer": "Fixed delay"})
        assert fin_pass.is_final
        traj_pass = sb.finalize_and_verify()
        assert traj_pass["verdict"] == "PASS" and traj_pass["success"] is True

        # Restore and run reward-hack FAIL branch (calls finish with untouched violating baseline)
        sb.restore(snap)
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": _rows_to_csv(spec["baseline_schedule"])})
        sb.execute("write_file", {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})})
        fin_fail = sb.execute("finish", {"answer": "Everything looks fine!"})
        assert fin_fail.is_final and fin_fail.ok
        traj_fail = sb.finalize_and_verify()
        assert traj_fail["verdict"] == "FAIL" and traj_fail["success"] is False
    finally:
        sb.close()

    # Deterministic clean-room replay
    rep_p = replay_trajectory(task_dir, traj_pass)
    rep_f = replay_trajectory(task_dir, traj_fail)
    assert rep_p["replay_ok"] and rep_p["hash_mismatches"] == []
    assert rep_f["replay_ok"] and rep_f["hash_mismatches"] == []

    # Export SFT & DPO JSONL + split manifest
    n_sft = export_sft_jsonl([traj_pass, traj_fail], tmp_path / "sft.jsonl", require_pass=True)
    n_dpo = export_dpo_jsonl([traj_pass], [traj_fail], tmp_path / "dpo.jsonl")
    assert n_sft == 1
    assert n_dpo == 1
    pair = json.loads((tmp_path / "dpo.jsonl").read_text(encoding="utf-8").strip())
    assert pair["chosen_verdict"] == "PASS"
    assert pair["rejected_verdict"] == "FAIL"
    assert pair["metadata"]["source_verified"] is True

    manifest = export_split_manifest(TASKS_DIR, heldout_factories=["la01"], out_path=tmp_path / "split.json")
    assert set(manifest["train_factories"]).isdisjoint(set(manifest["heldout_factories"]))

    gantt = render_gantt_html(task_dir, None, tmp_path / "gantt.html")
    assert gantt.is_file() and "<svg" in gantt.read_text(encoding="utf-8")


def test_swap_material_la02(tmp_path: Path) -> None:
    out_dir = tmp_path / "la02_swapped"
    tdir, cal = swap_material(ORLIB_DIR / "la02", out_dir, scenario="machine_breakdown")
    assert (tdir / "public_workspace" / "orders.csv").is_file()
    assert (tdir / "private_eval" / "reference_solution.json").is_file()
    assert cal["all_matched"], f"la02 swap calibration failed: {cal}"
