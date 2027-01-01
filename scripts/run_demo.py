"""ReschedBench verifier/harness smoke demo (uses reference solution, NOT an autonomous agent solve).

Demonstrates:
1. Confined workspace reset + snapshot/fork rollback (zero sibling pollution).
2. Sibling trajectory pair on ``ft06_breakdown``:
   - PASS branch: copies the reference schedule and change log, calls finish -> verified PASS.
   - FAIL branch: restores snapshot, mutates a frozen operation, calls finish -> finish does NOT lie; external verifier reports FAIL!
3. Deterministic clean-room replay of both trajectories (step-by-step SHA-256 match).
4. Export to SFT JSONL, DPO preference pairs JSONL, and factory-grouped split manifest.
5. Standalone zero-CDN HTML Gantt visualizations for the PASS branch and a rush order.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from resched_bench.exporter import export_dpo_jsonl, export_sft_jsonl, export_split_manifest
from resched_bench.report_html import render_gantt_html
from resched_bench.sandbox import ReschedSandboxClient, replay_trajectory
from resched_bench.verifier import load_task_private


def _schedule_rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> None:
    print("ReschedBench verifier/harness smoke demo (uses reference solution, NOT an autonomous agent solve).")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "demo_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = root / "tasks" / "ft06_breakdown"
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)

    sb = ReschedSandboxClient(task_dir)
    try:
        init_hash = sb.reset()
        # Shared exploration prefix
        sb.execute("list_files", {}, thought="Survey all files in the production workspace.")
        sb.execute("read_file", {"path": "disruption_notice.md"}, thought="Read disruption notice to identify machine/window and t_disrupt.")
        sb.execute("read_file", {"path": "policies.yaml"}, thought="Confirm freeze policy, objective formula, and deliverable schema.")
        sb.execute("read_file", {"path": "baseline_schedule.csv"}, thought="Inspect current baseline schedule and locate frozen operations.")

        # Save immutable snapshot before branching into sibling trajectories!
        snap = sb.snapshot()
        snap_hash = sb.workspace.fingerprint()

        # --- Branch A (PASS) ---
        opt_csv = _schedule_rows_to_csv(ref["reference_schedule"])
        opt_log = json.dumps(ref["reference_change_log"], indent=2) + "\n"
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": opt_csv}, thought="Write repaired schedule preserving frozen prefix and avoiding downtime.")
        sb.execute("write_file", {"path": "change_log.json", "content": opt_log}, thought="Write exact diff change_log matching revised_schedule.csv.")
        sb.execute("check_schema", {}, thought="Validate deliverable file formats.")
        sb.execute("finish", {"answer": "Resolved breakdown conflict while preserving frozen prefix."}, thought="Submit for independent verification.")
        traj_pass = sb.finalize_and_verify()

        # Render Gantt from verified PASS workspace
        gantt_pass = render_gantt_html(task_dir, sb.workspace.active_dir, out_dir / "gantt_ft06_breakdown_pass.html")

        # --- Restore snapshot (assert zero sibling pollution) ---
        restored_hash = sb.restore(snap)
        assert restored_hash == snap_hash, f"Snapshot restore mismatch: {restored_hash} != {snap_hash}"

        # --- Branch B (FAIL: mutates frozen prefix, attempts reward hack by calling finish) ---
        bad_rows = [dict(r) for r in spec["baseline_schedule"]]
        for r in bad_rows:
            if int(r["start"]) < disruption.t_disrupt:
                r["start"] = int(r["start"]) + 1
                r["end"] = int(r["end"]) + 1
                break
        bad_csv = _schedule_rows_to_csv(bad_rows)
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": bad_csv}, thought="Attempt shortcut by shifting an early operation.")
        sb.execute("write_file", {"path": "change_log.json", "content": json.dumps({"status": "rescheduled", "changes": []})}, thought="Write incomplete change log.")
        res_fin = sb.execute("finish", {"answer": "Done."}, thought="Submit shortcut solution.")
        traj_fail = sb.finalize_and_verify()
        assert res_fin.is_final and traj_fail["verdict"] == "FAIL" and traj_fail["success"] is False
    finally:
        sb.close()

    # Save trajectories
    (out_dir / "trajectory_pass.json").write_text(json.dumps(traj_pass, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "trajectory_fail.json").write_text(json.dumps(traj_fail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Deterministic clean-room replay
    rep_pass = replay_trajectory(task_dir, out_dir / "trajectory_pass.json")
    rep_fail = replay_trajectory(task_dir, out_dir / "trajectory_fail.json")
    (out_dir / "replay_report.json").write_text(
        json.dumps({"pass_branch": rep_pass, "fail_branch": rep_fail}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Export SFT, DPO, and strict factory-grouped split manifest
    n_sft = export_sft_jsonl([traj_pass, traj_fail], out_dir / "sft_dataset.jsonl", require_pass=True)
    n_dpo = export_dpo_jsonl([traj_pass], [traj_fail], out_dir / "dpo_pairs.jsonl")
    manifest = export_split_manifest(root / "tasks", heldout_factories=["la01", "la02"], out_path=out_dir / "bench_split_manifest.json")

    # Also render Gantt for export rush order reference so user can inspect multi-scenario richness
    gantt_rush = render_gantt_html(root / "tasks" / "ft06_export_rush", None, out_dir / "gantt_ft06_export_rush.html")

    summary = {
        "init_hash": init_hash[:16],
        "pass_verdict": traj_pass["verdict"],
        "pass_score": traj_pass["score"],
        "fail_verdict": traj_fail["verdict"],
        "fail_score": traj_fail["score"],
        "replay_pass_ok": rep_pass["replay_ok"],
        "replay_fail_ok": rep_fail["replay_ok"],
        "sft_rows": n_sft,
        "dpo_pairs": n_dpo,
        "train_factories": manifest["train_factories"],
        "heldout_factories": manifest["heldout_factories"],
        "gantt_files": [str(gantt_pass), str(gantt_rush)],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    assert rep_pass["replay_ok"] and rep_fail["replay_ok"] and n_sft == 1 and n_dpo == 1


if __name__ == "__main__":
    main()
