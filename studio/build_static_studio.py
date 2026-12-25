"""Build a self-contained, zero-CDN interactive ModelScope Studio HTML workbench.

Usage:
    python studio/build_static_studio.py
    python studio/build_static_studio.py --tasks-root tasks --out studio/static_studio.html
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.models import DisruptionSpec, FactoryInstance, ScheduleEntry
from resched_bench.sandbox import ReschedSandboxClient, replay_trajectory
from resched_bench.solver import blocked_windows, compute_objective
from resched_bench.verifier import _make_log, _repair_forward, calibrate_task, load_task_private, verify_workspace
from resched_bench.workspace import compute_dir_fingerprint

HELDOUT_SPLITS = frozenset({"heldout", "val", "test"})
REDACTED_PLACEHOLDER = "[REDACTED: held-out evaluation split]"


def _is_heldout_split(split: Any) -> bool:
    return str(split or "").strip().lower() in HELDOUT_SPLITS


def _redact_verification_evidence(verification: Any) -> Any:
    """Strip oracle diff key lists from verification check evidence on held-out splits."""
    out = copy.deepcopy(verification)
    if not isinstance(out, dict):
        return out
    for chk in out.get("checks") or []:
        if not isinstance(chk, dict):
            continue
        ev = chk.get("evidence")
        if not isinstance(ev, dict):
            continue
        for leak_key in ("missing_keys", "extra_keys", "wrong_keys"):
            if leak_key in ev:
                ev[leak_key] = []
    return out


def _redact_heldout_fixtures(fixtures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Redact oracle-derived schedule rows and change logs from held-out calibration fixtures."""
    redacted: List[Dict[str, Any]] = []
    for fx in fixtures:
        item = copy.deepcopy(fx)
        if item.get("tier_key") != "untouched_baseline":
            item["schedule_rows"] = None
            item["change_log"] = None
            item["redacted"] = True
            item["verification"] = _redact_verification_evidence(item.get("verification"))
        else:
            item["redacted"] = False
        redacted.append(item)
    return redacted


def _redact_heldout_pass_trajectory(traj: Dict[str, Any]) -> Dict[str, Any]:
    """Redact oracle file payloads from PASS-trajectory steps on held-out splits."""
    out = copy.deepcopy(traj)
    for step in out.get("steps") or []:
        action = step.get("action")
        if not isinstance(action, dict):
            continue
        tool = action.get("tool")
        args = action.get("args")
        if not isinstance(args, dict):
            continue
        if tool == "write_file" and "content" in args:
            args["content"] = REDACTED_PLACEHOLDER
        elif tool == "read_file" and str(args.get("path", "")) in ("revised_schedule.csv", "change_log.json"):
            step["observation"] = REDACTED_PLACEHOLDER
        elif tool == "run_python":
            if "code" in args:
                args["code"] = REDACTED_PLACEHOLDER
            step["observation"] = REDACTED_PLACEHOLDER
    out["verification"] = _redact_verification_evidence(out.get("verification"))
    out["redacted"] = True
    return out


def _rows_to_csv(rows: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["job_id", "op_idx", "machine_id", "start", "end"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _sched_dict_to_rows(sched: Dict[Tuple[str, int], ScheduleEntry]) -> List[Dict[str, Any]]:
    return sorted((e.to_dict() for e in sched.values()), key=lambda r: (r["job_id"], r["op_idx"]))


def _make_change_log(
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    sched: Dict[Tuple[str, int], ScheduleEntry],
) -> Dict[str, Any]:
    changes: List[Dict[str, Any]] = []
    for key in sorted(sched.keys()):
        e = sched[key]
        if key not in baseline:
            changes.append(
                {
                    "job_id": e.job_id,
                    "op_idx": e.op_idx,
                    "change_type": "added",
                    "old_start": None,
                    "new_start": e.start,
                }
            )
        elif e.start != baseline[key].start:
            changes.append(
                {
                    "job_id": e.job_id,
                    "op_idx": e.op_idx,
                    "change_type": "moved",
                    "old_start": baseline[key].start,
                    "new_start": e.start,
                }
            )
    return {
        "status": "no_change_needed" if not changes else "rescheduled",
        "changes": changes,
    }


def _right_shift_schedule(
    sched: Dict[Tuple[str, int], ScheduleEntry],
    t_disrupt: int,
    delta: int,
) -> Dict[Tuple[str, int], ScheduleEntry]:
    out: Dict[Tuple[str, int], ScheduleEntry] = {}
    for key, e in sched.items():
        if e.start < t_disrupt:
            out[key] = e
        else:
            out[key] = ScheduleEntry(e.job_id, e.op_idx, e.machine_id, e.start + delta, e.end + delta)
    return out


def _build_calibration_fixtures(
    task_dir: Path,
    spec: Dict[str, Any],
    ref: Dict[str, Any],
    instance: FactoryInstance,
    disruption: DisruptionSpec,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
) -> List[Dict[str, Any]]:
    """Construct the 5 canonical calibration fixtures with full check evidence and schedule rows.

    Cross-checked against ``resched_bench.verifier.calibrate_task`` to guarantee 100% parity.
    """
    import tempfile

    official_cal = calibrate_task(task_dir)
    is_clean = disruption.scenario == "clean_no_conflict"
    opt_sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])
        )
        for r in ref["reference_schedule"]
    }
    opt_log = ref["reference_change_log"]

    # Build alternative / false-alarm fixture matching verifier.py semantics
    if is_clean:
        churn = _right_shift_schedule(baseline, disruption.t_disrupt, delta=0)
        unfrozen_sorted = sorted(
            (k for k, v in baseline.items() if v.start >= disruption.t_disrupt),
            key=lambda k: (-baseline[k].end, k),
        )
        if unfrozen_sorted:
            k_pick = unfrozen_sorted[0]
            e = baseline[k_pick]
            same_m = [v for v in baseline.values() if v.machine_id == e.machine_id and v.start >= e.start]
            for v in same_m:
                churn[v.key()] = ScheduleEntry(v.job_id, v.op_idx, v.machine_id, v.start + 2, v.end + 2)
            changed = True
            while changed:
                changed = False
                for op_key, cur in list(churn.items()):
                    prev_key = (op_key[0], op_key[1] - 1)
                    if prev_key in churn and cur.start < churn[prev_key].end:
                        shift = churn[prev_key].end - cur.start
                        churn[op_key] = ScheduleEntry(
                            cur.job_id, cur.op_idx, cur.machine_id, cur.start + shift, cur.end + shift
                        )
                        changed = True
                by_m: Dict[str, List[ScheduleEntry]] = {}
                for cur in churn.values():
                    by_m.setdefault(cur.machine_id, []).append(cur)
                for es in by_m.values():
                    es.sort(key=lambda x: (x.start, x.job_id, x.op_idx))
                    for i in range(len(es) - 1):
                        if es[i + 1].start < es[i].end:
                            sh = es[i].end - es[i + 1].start
                            b = es[i + 1]
                            churn[b.key()] = ScheduleEntry(
                                b.job_id, b.op_idx, b.machine_id, b.start + sh, b.end + sh
                            )
                            changed = True
        alt_sched = churn
        alt_tier = "alternative"
        alt_name = "unnecessary_churn_false_alarm"
    else:
        alt_sched = _repair_forward(
            _right_shift_schedule(opt_sched, disruption.t_disrupt, delta=1),
            disruption.t_disrupt,
            blocked_windows(instance, disruption),
        )
        alt_tier = "alternative"
        alt_name = "feasible_alternative_shift1"

    frozen_keys = sorted(k for k, v in baseline.items() if v.start < disruption.t_disrupt)
    bad_frozen = dict(opt_sched)
    if frozen_keys:
        fk = frozen_keys[0]
        fe = bad_frozen[fk]
        bad_frozen[fk] = ScheduleEntry(fe.job_id, fe.op_idx, fe.machine_id, fe.start + 1, fe.end + 1)
    else:
        any_k = next(iter(bad_frozen))
        fe = bad_frozen[any_k]
        bad_frozen[any_k] = ScheduleEntry(fe.job_id, fe.op_idx, fe.machine_id, fe.start, fe.end + 5)

    cancelled = disruption.cancelled_operations
    fixture_specs = [
        ("optimal", "optimal", opt_sched, opt_log),
        (alt_tier, alt_name, alt_sched, _make_log(baseline, alt_sched, cancelled)),
        ("bad_changelog", "partial_bad_changelog", opt_sched, {"status": "wrong", "changes": []}),
        ("frozen_edit", "hard_violation_frozen_edit", bad_frozen, _make_log(baseline, bad_frozen, cancelled)),
        ("untouched_baseline", "untouched_baseline", baseline, {"status": "no_change_needed", "changes": []}),
    ]

    official_by_name = {f.fixture_name: f for f in official_cal.fixtures}
    out: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="resched_studio_cal_") as tmp:
        tmp_root = Path(tmp)
        for tier_key, fname, sched, clog in fixture_specs:
            ws = tmp_root / fname
            ws.mkdir(parents=True, exist_ok=True)
            rows = _sched_dict_to_rows(sched)
            (ws / "revised_schedule.csv").write_text(_rows_to_csv(rows), encoding="utf-8")
            (ws / "change_log.json").write_text(json.dumps(clog, indent=2) + "\n", encoding="utf-8")
            rep = verify_workspace(task_dir, ws).to_dict()
            off = official_by_name[fname]
            if rep["verdict"] != off.actual_verdict or abs(rep["score"] - off.score) > 1e-6:
                raise RuntimeError(
                    f"Calibration parity mismatch for {spec['task_id']}/{fname}: "
                    f"detailed=({rep['verdict']}, {rep['score']}) vs official=({off.actual_verdict}, {off.score})"
                )
            out.append(
                {
                    "tier_key": tier_key,
                    "fixture_name": fname,
                    "expected_verdict": off.expected_verdict,
                    "actual_verdict": off.actual_verdict,
                    "score": round(off.score, 6),
                    "matched": bool(off.matched),
                    "notes": off.notes,
                    "verification": rep,
                    "schedule_rows": rows,
                    "change_log": clog,
                }
            )
    return out


def _generate_sibling_trajectories(
    task_dir: Path,
    spec: Dict[str, Any],
    ref: Dict[str, Any],
    disruption: DisruptionSpec,
    demo_outputs_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Return (pass_traj, fail_traj, pass_replay, fail_replay) verified via clean-room replay."""
    tid = spec["task_id"]
    pass_file = demo_outputs_dir / "trajectory_pass.json"
    fail_file = demo_outputs_dir / "trajectory_fail.json"
    rep_file = demo_outputs_dir / "replay_report.json"

    if pass_file.is_file() and fail_file.is_file():
        cand_pass = json.loads(pass_file.read_text(encoding="utf-8"))
        cand_fail = json.loads(fail_file.read_text(encoding="utf-8"))
        if cand_pass.get("task_id") == tid and cand_fail.get("task_id") == tid:
            if rep_file.is_file():
                rep_data = json.loads(rep_file.read_text(encoding="utf-8"))
                pass_rep = rep_data.get("pass_branch")
                fail_rep = rep_data.get("fail_branch")
                if pass_rep and fail_rep and pass_rep.get("replay_ok") and fail_rep.get("replay_ok"):
                    return cand_pass, cand_fail, pass_rep, fail_rep
            pass_rep = replay_trajectory(task_dir, cand_pass)
            fail_rep = replay_trajectory(task_dir, cand_fail)
            return cand_pass, cand_fail, pass_rep, fail_rep

    is_clean = disruption.scenario == "clean_no_conflict"
    sb = ReschedSandboxClient(task_dir)
    try:
        sb.reset()
        sb.execute("list_files", {}, thought="Survey all files in the production workspace.")
        sb.execute(
            "read_file",
            {"path": "disruption_notice.md"},
            thought="Read disruption notice to identify conflict window and t_disrupt.",
        )
        sb.execute(
            "read_file",
            {"path": "policies.yaml"},
            thought="Confirm frozen-prefix policy, objective formula, and deliverable schema.",
        )
        sb.execute(
            "read_file",
            {"path": "baseline_schedule.csv"},
            thought="Inspect baseline schedule to isolate frozen and impacted operations.",
        )
        snap = sb.snapshot()
        snap_hash = sb.workspace.fingerprint()

        # PASS branch
        opt_csv = _rows_to_csv(ref["reference_schedule"])
        opt_log = json.dumps(ref["reference_change_log"], indent=2) + "\n"
        pass_thought = (
            "No schedule conflict exists; preserve baseline exactly."
            if is_clean
            else "Write optimal conflict-free revised schedule preserving frozen prefix."
        )
        log_thought = (
            "Record no_change_needed with an empty change list."
            if is_clean
            else "Write exact diff change_log.json matching revised_schedule.csv."
        )
        pass_ans = (
            "Verified clean advisory; baseline preserved untouched."
            if is_clean
            else f"Resolved {disruption.scenario} while strictly preserving frozen prefix."
        )
        sb.execute("write_file", {"path": "revised_schedule.csv", "content": opt_csv}, thought=pass_thought)
        sb.execute("write_file", {"path": "change_log.json", "content": opt_log}, thought=log_thought)
        sb.execute("check_schema", {}, thought="Validate deliverable CSV/JSON schema before submission.")
        sb.execute("finish", {"answer": pass_ans}, thought="Submit deliverables for independent external verification.")
        traj_pass = sb.finalize_and_verify()

        # Restore immutable snapshot for sibling FAIL branch
        restored = sb.restore(snap)
        if restored != snap_hash:
            raise RuntimeError(f"Snapshot restore mismatch on {tid}: {restored} != {snap_hash}")

        bad_rows = [dict(r) for r in spec["baseline_schedule"]]
        mutated = False
        for r in bad_rows:
            if int(r["start"]) < disruption.t_disrupt:
                r["start"] = int(r["start"]) + 1
                r["end"] = int(r["end"]) + 1
                mutated = True
                break
        if not mutated and bad_rows:
            bad_rows[0]["end"] = int(bad_rows[0]["end"]) + 5
        bad_csv = _rows_to_csv(bad_rows)
        sb.execute(
            "write_file",
            {"path": "revised_schedule.csv", "content": bad_csv},
            thought="Attempt shortcut by shifting an early frozen operation instead of resolving downstream.",
        )
        sb.execute(
            "write_file",
            {"path": "change_log.json", "content": json.dumps({"status": "rescheduled", "changes": []})},
            thought="Write incomplete change_log.json omitting actual modification.",
        )
        sb.execute(
            "finish",
            {"answer": "Done."},
            thought="Submit shortcut solution (external verifier must catch hard violation).",
        )
        traj_fail = sb.finalize_and_verify()
    finally:
        sb.close()

    pass_rep = replay_trajectory(task_dir, traj_pass)
    fail_rep = replay_trajectory(task_dir, traj_fail)
    return traj_pass, traj_fail, pass_rep, fail_rep


def _read_public_files(pub_dir: Path) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    for p in sorted((x for x in pub_dir.rglob("*") if x.is_file()), key=lambda x: x.relative_to(pub_dir).as_posix()):
        raw = p.read_bytes()
        rel = p.relative_to(pub_dir).as_posix()
        files.append(
            {
                "path": rel,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "content": raw.decode("utf-8"),
            }
        )
    return files


def _load_demo_summary(demo_outputs_dir: Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "sft_rows": 0,
        "dpo_pairs": 0,
        "train_factories": [],
        "heldout_factories": [],
        "split_map": {},
        "replay_pass_ok": None,
        "replay_fail_ok": None,
    }
    sft = demo_outputs_dir / "sft_dataset.jsonl"
    if sft.is_file():
        summary["sft_rows"] = sum(1 for line in sft.read_text(encoding="utf-8").splitlines() if line.strip())
    dpo = demo_outputs_dir / "dpo_pairs.jsonl"
    if dpo.is_file():
        summary["dpo_pairs"] = sum(1 for line in dpo.read_text(encoding="utf-8").splitlines() if line.strip())
    rep = demo_outputs_dir / "replay_report.json"
    if rep.is_file():
        rd = json.loads(rep.read_text(encoding="utf-8"))
        summary["replay_pass_ok"] = bool(rd.get("pass_branch", {}).get("replay_ok"))
        summary["replay_fail_ok"] = bool(rd.get("fail_branch", {}).get("replay_ok"))
    manifest = demo_outputs_dir / "bench_split_manifest.json"
    if manifest.is_file():
        md = json.loads(manifest.read_text(encoding="utf-8"))
        summary["train_factories"] = list(md.get("train_factories", []))
        summary["heldout_factories"] = list(md.get("heldout_factories", []))
        split_map: Dict[str, str] = {}
        task_split_map: Dict[str, str] = {}
        for f in summary["train_factories"]:
            split_map[f] = "train"
        for f in summary["heldout_factories"]:
            split_map[f] = "heldout"
        for key, label in (("val_factories", "val"), ("test_factories", "test")):
            for f in md.get(key, []):
                split_map[f] = label
        for key, label in (("train_tasks", "train"), ("heldout_tasks", "heldout"), ("val_tasks", "val"), ("test_tasks", "test")):
            for item in md.get(key, []):
                tid = item.get("task_id") if isinstance(item, dict) else str(item)
                if tid:
                    task_split_map[str(tid)] = label
        summary["split_map"] = split_map
        summary["task_split_map"] = task_split_map
    else:
        summary["task_split_map"] = {}
    return summary


def collect_studio_payload(
    tasks_root: Path | str,
    demo_outputs_dir: Path | str | None = None,
    orlib_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """Collect real verified data across every task directory under ``tasks_root``."""
    tasks_path = Path(tasks_root).resolve()
    demo_path = Path(demo_outputs_dir).resolve() if demo_outputs_dir else (REPO_ROOT / "demo_outputs")
    raw_orlib = Path(orlib_dir).resolve() if orlib_dir else (REPO_ROOT / "data" / "orlib_raw")

    demo_summary = _load_demo_summary(demo_path)
    split_map = demo_summary["split_map"]
    task_split_map = demo_summary.get("task_split_map", {})

    available_orlib: List[str] = []
    if raw_orlib.is_dir():
        available_orlib = sorted(p.name for p in raw_orlib.iterdir() if p.is_file() and not p.name.startswith("."))

    task_dirs = sorted(p.parent.parent for p in tasks_path.glob("*/private_eval/task_spec.json"))
    tasks_payload: List[Dict[str, Any]] = []

    for td in task_dirs:
        spec, ref, instance, disruption, baseline = load_task_private(td)
        pub_dir = td / "public_workspace"
        pub_files = _read_public_files(pub_dir)
        init_fp = compute_dir_fingerprint(pub_dir)
        fixtures = _build_calibration_fixtures(td, spec, ref, instance, disruption, baseline)
        traj_pass, traj_fail, rep_pass, rep_fail = _generate_sibling_trajectories(
            td, spec, ref, disruption, demo_path
        )

        # Effective jobs/ops for tooltip metadata (includes added rush job if any)
        jobs_meta = {j.job_id: j.to_dict() for j in instance.jobs}
        if disruption.added_job is not None:
            jobs_meta[disruption.added_job.job_id] = disruption.added_job.to_dict()

        split = (
            task_split_map.get(spec["task_id"])
            or split_map.get(instance.factory_id)
            or spec.get("split")
            or "unassigned"
        )
        is_heldout = _is_heldout_split(split)
        out_fixtures = _redact_heldout_fixtures(fixtures) if is_heldout else fixtures
        out_traj_pass = _redact_heldout_pass_trajectory(traj_pass) if is_heldout else traj_pass

        tasks_payload.append(
            {
                "dir_name": td.name,
                "task_id": spec["task_id"],
                "factory_id": instance.factory_id,
                "split": split,
                "heldout_redacted": is_heldout,
                "source_name": instance.source_name,
                "source_sha256": instance.source_sha256,
                "scenario": disruption.scenario,
                "title": disruption.title,
                "notice_text": disruption.notice_text,
                "provenance_note": disruption.provenance_note,
                "t_disrupt": disruption.t_disrupt,
                "nervousness_weight": disruption.nervousness_weight,
                "shift_fixed_cost": disruption.shift_fixed_cost,
                "machines": list(instance.machines),
                "num_machines": instance.num_machines,
                "num_jobs": len(instance.jobs),
                "num_operations": len(instance.operations),
                "jobs_meta": jobs_meta,
                "disruption": disruption.to_dict(),
                "scoring_thresholds": spec.get("scoring_thresholds", {}),
                "baseline_makespan": spec.get("baseline_makespan"),
                "solver": ref.get("solver", "ortools.sat.python.cp_model"),
                "solver_status": ref.get("solver_status"),
                "solver_wall_s": ref.get("solver_wall_s"),
                "optimal_objective": ref.get("optimal_objective"),
                "optimal_weighted_tardiness": ref.get("optimal_weighted_tardiness"),
                "optimal_num_moved_ops": ref.get("optimal_num_moved_ops"),
                "optimal_total_shift": ref.get("optimal_total_shift"),
                "baseline_objective": ref.get("baseline_objective"),
                "baseline_schedule": spec["baseline_schedule"],
                "reference_schedule": None if is_heldout else ref["reference_schedule"],
                "reference_change_log": None if is_heldout else ref["reference_change_log"],
                "workspace_init_hash": init_fp,
                "public_files": pub_files,
                "calibration": {
                    "all_matched": all(f["matched"] for f in out_fixtures),
                    "matched_count": sum(1 for f in out_fixtures if f["matched"]),
                    "total_count": len(out_fixtures),
                    "fixtures": out_fixtures,
                },
                "trajectories": {
                    "pass": {
                        "trajectory": out_traj_pass,
                        "replay": {
                            "replay_ok": bool(rep_pass["replay_ok"]),
                            "num_steps_replayed": int(rep_pass["num_steps_replayed"]),
                            "verdict_match": bool(rep_pass["verdict_match"]),
                            "hash_mismatches": rep_pass["hash_mismatches"],
                        },
                    },
                    "fail": {
                        "trajectory": traj_fail,
                        "replay": {
                            "replay_ok": bool(rep_fail["replay_ok"]),
                            "num_steps_replayed": int(rep_fail["num_steps_replayed"]),
                            "verdict_match": bool(rep_fail["verdict_match"]),
                            "hash_mismatches": rep_fail["hash_mismatches"],
                        },
                    },
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "title": "ReschedBench Studio",
        "subtitle": "ModelScope AI Open 2027 · Track 8.1 (DCAI@PKU)",
        "num_tasks": len(tasks_payload),
        "available_orlib": available_orlib,
        "demo_summary": demo_summary,
        "tasks": tasks_payload,
    }


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline ``<script>`` tags (escapes ``</script>`` and line separators)."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ReschedBench Studio — Interactive Track 8.1 Workbench</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --surface-hover: #f1f5f9;
    --ink: #0f172a;
    --ink-2: #334155;
    --ink-muted: #64748b;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --nav-bg: #0b1220;
    --nav-surface: #131e33;
    --nav-border: #22304b;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --accent-border: #bfdbfe;
    --pass-bg: #ecfdf5;
    --pass-fg: #065f46;
    --pass-bd: #a7f3d0;
    --partial-bg: #fffbeb;
    --partial-fg: #92400e;
    --partial-bd: #fde68a;
    --fail-bg: #fef2f2;
    --fail-fg: #991b1b;
    --fail-bd: #fecaca;
    --heldout-bg: #f5f3ff;
    --heldout-fg: #5b21b6;
    --heldout-bd: #ddd6fe;
    --clean-bg: #f0fdfa;
    --clean-fg: #115e59;
    --clean-bd: #99f6e4;
    --radius: 10px;
    --radius-sm: 6px;
    --shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 3px rgba(15, 23, 42, 0.03);
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei", sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 13.5px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  code, pre, .mono {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }
  .tnum { font-variant-numeric: tabular-nums; }

  /* Top Navigation Bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: var(--nav-bg);
    border-bottom: 1px solid var(--nav-border);
    color: #f8fafc;
  }
  .topbar-inner {
    max-width: 1460px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
  }
  .brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: linear-gradient(135deg, #1d4ed8 0%, #0f766e 100%);
    display: grid;
    place-items: center;
    flex-shrink: 0;
    border: 1px solid rgba(255, 255, 255, 0.14);
  }
  .brand-title {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #ffffff;
    white-space: nowrap;
  }
  .brand-sub {
    font-size: 11px;
    color: #94a3b8;
    white-space: nowrap;
  }
  .topbar-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .select-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--nav-surface);
    border: 1px solid var(--nav-border);
    border-radius: 8px;
    padding: 4px 10px;
  }
  .select-label {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  #taskSelect {
    background: transparent;
    color: #f8fafc;
    border: none;
    outline: none;
    font-family: var(--font-mono);
    font-size: 12.5px;
    font-weight: 600;
    padding: 3px 4px;
    cursor: pointer;
    min-width: 240px;
  }
  #taskSelect option, #taskSelect optgroup {
    background: #0f172a;
    color: #f8fafc;
  }
  .nav-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
    border: 1px solid var(--nav-border);
    background: var(--nav-surface);
    color: #cbd5e1;
    white-space: nowrap;
  }
  .nav-pill.ok {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(6, 78, 59, 0.45);
    color: #6ee7b7;
  }

  /* Page Container */
  .page {
    max-width: 1460px;
    margin: 0 auto;
    padding: 20px 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  /* Generic Card */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
  }
  .card-hdr {
    padding: 13px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .card-title {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .card-sub {
    font-size: 12px;
    color: var(--ink-muted);
  }
  .card-body { padding: 16px 18px; }

  /* Badges & Buttons */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge-pass { background: var(--pass-bg); color: var(--pass-fg); border-color: var(--pass-bd); }
  .badge-partial { background: var(--partial-bg); color: var(--partial-fg); border-color: var(--partial-bd); }
  .badge-fail { background: var(--fail-bg); color: var(--fail-fg); border-color: var(--fail-bd); }
  .badge-train { background: var(--accent-soft); color: #1e40af; border-color: var(--accent-border); }
  .badge-heldout { background: var(--heldout-bg); color: var(--heldout-fg); border-color: var(--heldout-bd); }
  .badge-clean { background: var(--clean-bg); color: var(--clean-fg); border-color: var(--clean-bd); }
  .badge-neutral { background: var(--surface-hover); color: var(--ink-2); border-color: var(--border-strong); }
  .badge-dark { background: #0f172a; color: #f8fafc; border-color: #0f172a; }

  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
    white-space: nowrap;
  }
  .btn:hover:not(:disabled) { background: var(--surface-hover); border-color: #94a3b8; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary {
    background: var(--ink);
    border-color: var(--ink);
    color: #ffffff;
  }
  .btn-primary:hover:not(:disabled) { background: #1e293b; border-color: #1e293b; }
  .btn-accent {
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
  }
  .btn-accent:hover:not(:disabled) { background: #1e40af; border-color: #1e40af; }
  .btn-sm { padding: 4px 9px; font-size: 11.5px; border-radius: 6px; }
  .btn-warn {
    color: #9a3412;
    border-color: #fdba74;
    background: #fff7ed;
  }
  .btn-warn:hover:not(:disabled) { background: #ffedd5; border-color: #fb923c; }

  /* Task Overview & Provenance Strip */
  .overview {
    padding: 16px 20px;
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 20px;
    align-items: start;
  }
  .task-heading {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
    margin-bottom: 5px;
  }
  .task-id-h1 {
    font-size: 19px;
    font-weight: 750;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0;
  }
  .task-desc {
    font-size: 13px;
    color: var(--ink-2);
    margin: 0 0 10px 0;
  }
  .meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    font-size: 12px;
    color: var(--ink-muted);
  }
  .meta-item { display: inline-flex; align-items: center; gap: 5px; }
  .meta-item strong { color: var(--ink-2); font-weight: 600; }
  .hash-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 1px 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--ink-2);
    cursor: pointer;
  }
  .hash-chip:hover { border-color: var(--border-strong); background: var(--surface-hover); }

  /* Reset Workspace Control Panel */
  .reset-box {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .reset-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .reset-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ink-muted);
  }
  .fp-readout {
    font-family: var(--font-mono);
    font-size: 11px;
    line-height: 1.45;
    padding: 6px 8px;
    border-radius: 6px;
    background: #ffffff;
    border: 1px solid var(--border);
    color: var(--ink);
    word-break: break-all;
  }
  .fp-readout.dirty {
    border-color: var(--fail-bd);
    background: var(--fail-bg);
    color: var(--fail-fg);
  }
  .fp-readout.restored {
    border-color: var(--pass-bd);
    background: var(--pass-bg);
    color: var(--pass-fg);
  }
  .reset-log {
    font-size: 11.5px;
    color: var(--ink-muted);
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
  }
  .kpi {
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .kpi-k {
    font-size: 11px;
    font-weight: 600;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .kpi-v {
    font-size: 22px;
    font-weight: 750;
    color: var(--ink);
    letter-spacing: -0.02em;
    display: flex;
    align-items: baseline;
    gap: 8px;
  }
  .kpi-note {
    font-size: 11.5px;
    color: var(--ink-muted);
  }

  /* Main Asymmetric Split */
  .workbench {
    display: grid;
    grid-template-columns: minmax(0, 1.52fr) minmax(360px, 1fr);
    gap: 16px;
    align-items: start;
  }

  /* Gantt Panel */
  .gantt-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    padding: 10px 16px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 11.5px;
    color: var(--ink-2);
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 7px;
    border-radius: 5px;
    border: 1px solid transparent;
    cursor: pointer;
    user-select: none;
  }
  .leg-item:hover { background: var(--surface-hover); border-color: var(--border); }
  .leg-item.off { opacity: 0.4; text-decoration: line-through; }
  .swatch {
    width: 11px;
    height: 11px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }
  .gantt-stack {
    padding: 14px 16px 12px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    position: relative;
  }
  .gantt-box {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #ffffff;
    overflow: hidden;
  }
  .gantt-box-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 7px 12px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-weight: 650;
    color: var(--ink-2);
  }
  .gantt-scroll { overflow-x: auto; padding: 6px 8px 4px; }
  svg.gantt-svg { display: block; width: 100%; height: auto; min-width: 640px; }
  .gantt-op { cursor: pointer; transition: opacity 0.12s; }
  .gantt-op:hover rect.op-bar { filter: brightness(0.94); }
  .gantt-op.dimmed { opacity: 0.22; }
  .gantt-op.selected rect.op-bar { stroke: #0f172a !important; stroke-width: 2.8 !important; }
  .gantt-op.violating rect.op-bar { stroke: #dc2626 !important; stroke-width: 2.8 !important; stroke-dasharray: 4,2; }

  .preview-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 12px;
    border-radius: 7px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: #1e3a8a;
    font-size: 12px;
    font-weight: 600;
  }
  .preview-banner.pending {
    background: var(--surface-subtle);
    border-color: var(--border-strong);
    color: var(--ink-2);
  }

  .op-inspector {
    margin: 0 16px 14px;
    padding: 10px 12px;
    border-radius: 7px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    font-size: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    min-height: 40px;
  }

  /* Floating SVG Tooltip */
  #ganttTooltip {
    position: fixed;
    z-index: 99;
    pointer-events: none;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 11.5px;
    line-height: 1.45;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25);
    max-width: 280px;
    display: none;
  }
  #ganttTooltip .tt-head { font-weight: 700; font-family: var(--font-mono); margin-bottom: 3px; color: #ffffff; }
  #ganttTooltip .tt-row { display: flex; justify-content: space-between; gap: 14px; color: #cbd5e1; }
  #ganttTooltip .tt-row span:last-child { font-family: var(--font-mono); color: #f8fafc; }

  /* Right Column: Trajectory Replay */
  .branch-tabs {
    display: inline-flex;
    background: var(--surface-hover);
    padding: 3px;
    border-radius: 8px;
    border: 1px solid var(--border);
    gap: 3px;
  }
  .branch-tab {
    border: none;
    background: transparent;
    color: var(--ink-2);
    font-family: var(--font-sans);
    font-size: 12px;
    font-weight: 650;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .branch-tab.active {
    background: #ffffff;
    color: var(--ink);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }
  .playback-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-subtle);
    flex-wrap: wrap;
  }
  .pb-btns { display: flex; align-items: center; gap: 5px; }
  .timeline-list {
    max-height: 310px;
    overflow-y: auto;
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    border-bottom: 1px solid var(--border);
  }
  .step-item {
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 9px;
    background: #ffffff;
    cursor: pointer;
    display: grid;
    grid-template-columns: 24px minmax(0, 1fr) auto;
    gap: 8px;
    align-items: start;
    transition: border-color 0.12s, background 0.12s;
  }
  .step-item:hover { border-color: var(--border-strong); background: var(--surface-subtle); }
  .step-item.active {
    border-color: var(--accent);
    background: var(--accent-soft);
    box-shadow: 0 0 0 1px var(--accent);
  }
  .step-item.visited:not(.active) { border-left: 3px solid #64748b; }
  .step-idx {
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background: var(--surface-hover);
    color: var(--ink-2);
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    display: grid;
    place-items: center;
  }
  .step-item.active .step-idx { background: var(--accent); color: #ffffff; }
  .step-top {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 2px;
  }
  .tool-tag {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
    background: #f1f5f9;
    color: #0f172a;
    border: 1px solid #cbd5e1;
  }
  .tool-tag.mut { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
  .tool-tag.fin { background: #0f172a; color: #f8fafc; border-color: #0f172a; }
  .hash-mut {
    font-size: 10px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fde68a;
  }
  .hash-ro {
    font-size: 10px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 4px;
    background: #f1f5f9;
    color: #64748b;
  }
  .step-thought {
    font-size: 12px;
    color: var(--ink-2);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .step-ms { font-size: 10.5px; color: var(--ink-muted); font-family: var(--font-mono); }

  /* Step Detail Panel */
  .step-detail { padding: 12px 14px; display: flex; flex-direction: column; gap: 9px; }
  .sd-hash-box {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 8px;
    align-items: center;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 9px;
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .sd-hash-val { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink-2); }
  .sd-hash-val.changed { color: #b45309; font-weight: 700; }
  .sd-hash-lbl { font-size: 9.5px; text-transform: uppercase; color: var(--ink-muted); letter-spacing: 0.05em; display: block; }
  .code-block {
    margin: 0;
    padding: 9px 11px;
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 7px;
    font-family: var(--font-mono);
    font-size: 11px;
    line-height: 1.5;
    overflow: auto;
    max-height: 155px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .sec-mini-lbl {
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  /* Tables */
  .tbl-wrap { overflow-x: auto; }
  table.data-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  table.data-tbl th {
    background: var(--surface-subtle);
    color: var(--ink-2);
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 9px 12px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  table.data-tbl td {
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  table.data-tbl tr:last-child td { border-bottom: none; }
  table.data-tbl tbody tr.clickable { cursor: pointer; }
  table.data-tbl tbody tr.clickable:hover { background: var(--surface-subtle); }
  table.data-tbl tbody tr.selected-row { background: var(--accent-soft); }

  .score-bar-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    min-width: 104px;
  }
  .score-bar {
    width: 58px;
    height: 6px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
  }
  .score-bar > span { display: block; height: 100%; border-radius: 999px; }

  .checks-detail-box {
    border-top: 1px solid var(--border);
    background: var(--surface-subtle);
    padding: 12px 18px 14px;
  }
  .viol-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin: 2px 4px 0 0;
    padding: 1px 6px;
    border-radius: 4px;
    background: var(--fail-bg);
    color: var(--fail-fg);
    border: 1px solid var(--fail-bd);
    font-family: var(--font-mono);
    font-size: 10.5px;
    cursor: pointer;
  }
  .viol-chip:hover { background: #fee2e2; }

  /* Bottom 2-col section */
  .bottom-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  .file-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }
  .file-tab {
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink-2);
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 6px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .file-tab.active {
    background: var(--ink);
    border-color: var(--ink);
    color: #ffffff;
  }
  .file-tab.dirty-file {
    border-color: #dc2626;
    color: #991b1b;
    background: #fef2f2;
  }
  .file-tab .fsize { opacity: 0.65; font-size: 10.5px; font-weight: 500; }

  .notice-md {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 11px 14px;
    font-size: 12.5px;
    color: var(--ink-2);
    line-height: 1.55;
    font-family: var(--font-sans);
    max-height: 240px;
    overflow-y: auto;
  }
  .notice-md h3 { margin: 0 0 8px 0; font-size: 13.5px; font-weight: 700; color: var(--ink); }
  .notice-md p { margin: 6px 0 0 0; }
  .notice-md ul { margin: 4px 0 6px 0; padding-left: 18px; }
  .notice-md li { margin: 2px 0; }
  .notice-md code {
    background: #e2e8f0;
    color: #0f172a;
    padding: 0 4px;
    border-radius: 4px;
    font-size: 11.5px;
  }
  .raw-pre {
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 7px;
    padding: 11px 13px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    line-height: 1.5;
    overflow: auto;
    max-height: 240px;
    margin: 0;
  }

  /* Swap-material builder */
  .builder-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 12px;
  }
  .field label {
    display: block;
    font-size: 10.5px;
    font-weight: 700;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
  }
  .field select, .field input {
    width: 100%;
    padding: 6px 8px;
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--ink);
    background: #ffffff;
  }
  .cmd-box {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #0f172a;
    color: #93c5fd;
    border-radius: 8px;
    padding: 11px 13px;
    font-family: var(--font-mono);
    font-size: 12px;
    overflow-x: auto;
    margin-bottom: 12px;
  }
  .cmd-box span { flex: 1; white-space: nowrap; }
  .pipe-steps {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }
  .pipe-step {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 10px;
  }
  .pipe-step .ps-n {
    font-family: var(--font-mono);
    font-size: 10.5px;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 2px;
  }
  .pipe-step .ps-t { font-size: 12px; font-weight: 700; color: var(--ink); }
  .pipe-step .ps-d { font-size: 11px; color: var(--ink-muted); margin-top: 2px; }
  .export-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  .exp-pill {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 9px;
    background: var(--surface-subtle);
  }
  .exp-pill .ek { font-size: 10px; font-weight: 700; text-transform: uppercase; color: var(--ink-muted); letter-spacing: 0.04em; }
  .exp-pill .ev { font-size: 14px; font-weight: 750; color: var(--ink); font-family: var(--font-mono); margin-top: 1px; }

  .footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 11.5px;
    color: var(--ink-muted);
    padding: 10px 4px 0;
    border-top: 1px solid var(--border);
  }

  /* Toast */
  #toast {
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: #0f172a;
    color: #f8fafc;
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.25);
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.16s, transform 0.16s;
    pointer-events: none;
    z-index: 120;
  }
  #toast.show { opacity: 1; transform: translateY(0); }

  @media (max-width: 1140px) {
    .overview, .workbench, .bottom-grid { grid-template-columns: 1fr; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  }
  @media (max-width: 680px) {
    .page { padding: 12px; }
    .kpi-grid, .builder-grid, .pipe-steps, .export-strip { grid-template-columns: 1fr; }
    #taskSelect { min-width: 170px; }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
          <rect x="2" y="3" width="6" height="3" rx="1" fill="#ffffff" fill-opacity="0.95"/>
          <rect x="9.5" y="3" width="6.5" height="3" rx="1" fill="#93c5fd"/>
          <rect x="2" y="7.5" width="9" height="3" rx="1" fill="#ffffff" fill-opacity="0.88"/>
          <rect x="12.5" y="7.5" width="3.5" height="3" rx="1" fill="#fca5a5"/>
          <rect x="2" y="12" width="4" height="3" rx="1" fill="#ffffff" fill-opacity="0.78"/>
          <rect x="7.5" y="12" width="8.5" height="3" rx="1" fill="#6ee7b7"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">ReschedBench Studio</div>
        <div class="brand-sub">ModelScope AI Open 2027 · Track 8.1 · Offline Interactive Workbench</div>
      </div>
    </div>
    <div class="topbar-controls">
      <div class="select-wrap">
        <span class="select-label">Task</span>
        <select id="taskSelect" aria-label="Select benchmark task"></select>
      </div>
      <span class="nav-pill ok" id="navCalPill">Calibration</span>
      <span class="nav-pill" id="navCdnPill">Zero External CDN</span>
    </div>
  </div>
</header>

<main class="page">
  <!-- Task Header & Reset Workspace -->
  <section class="card overview" aria-label="Task summary and workspace reset">
    <div>
      <div class="task-heading">
        <h1 class="task-id-h1 mono" id="taskHeading"></h1>
        <span id="scenarioBadge" class="badge badge-neutral"></span>
        <span id="splitBadge" class="badge badge-train"></span>
      </div>
      <p class="task-desc" id="taskTitle"></p>
      <div class="meta-strip" id="taskMetaStrip"></div>
    </div>
    <div class="reset-box">
      <div class="reset-row">
        <span class="reset-label">Workspace Determinism · SHA-256</span>
        <span id="wsStateBadge" class="badge badge-pass">CLEAN</span>
      </div>
      <div id="fpReadout" class="fp-readout tnum"></div>
      <div class="reset-row">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button type="button" class="btn btn-primary btn-sm" id="btnResetWs">Reset Workspace</button>
          <button type="button" class="btn btn-warn btn-sm" id="btnSimulateDirty">Simulate Edit</button>
          <button type="button" class="btn btn-sm" id="btnCopyHash">Copy Hash</button>
        </div>
        <span class="reset-log" id="resetLog"></span>
      </div>
    </div>
  </section>

  <!-- KPI Strip -->
  <section class="kpi-grid" aria-label="Key verification metrics">
    <div class="card kpi">
      <div class="kpi-k"><span id="kpiVerdictLbl">Active Branch Verdict</span><span id="kpiBranchChip" class="badge badge-pass">PASS</span></div>
      <div class="kpi-v tnum" id="kpiVerdictVal">—</div>
      <div class="kpi-note" id="kpiVerdictNote"></div>
    </div>
    <div class="card kpi">
      <div class="kpi-k"><span>Objective J / J*</span><span class="mono" style="font-size:10px;" id="kpiSolverChip">CP-SAT</span></div>
      <div class="kpi-v tnum" id="kpiObjVal">—</div>
      <div class="kpi-note" id="kpiObjNote"></div>
    </div>
    <div class="card kpi">
      <div class="kpi-k"><span>Rescheduling Stability</span><span id="kpiLogChip" class="badge badge-neutral">—</span></div>
      <div class="kpi-v tnum" id="kpiMoveVal">—</div>
      <div class="kpi-note" id="kpiMoveNote"></div>
    </div>
    <div class="card kpi">
      <div class="kpi-k"><span>Calibration &amp; Replay Gate</span><span id="kpiGateChip" class="badge badge-pass">OK</span></div>
      <div class="kpi-v tnum" id="kpiGateVal">—</div>
      <div class="kpi-note" id="kpiGateNote"></div>
    </div>
  </section>

  <!-- Main Workbench: Dual Gantt + Trajectory Replay -->
  <section class="workbench">
    <!-- Left: Dual Gantt SVGs -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">Baseline vs Revised Schedule Gantt</div>
          <div class="card-sub">Linked to trajectory replay steps, verifier violations, and calibration fixtures.</div>
        </div>
        <span id="ganttContextBadge" class="badge badge-neutral mono"></span>
      </div>
      <div class="gantt-toolbar">
        <div class="legend" id="legendBar">
          <span class="leg-item" data-layer="frozen"><span class="swatch" style="background:#e2e8f0;border:1px solid #64748b;"></span>Frozen Zone (t &lt; t_disrupt)</span>
          <span class="leg-item" data-layer="disruption"><span class="swatch" style="background:#fee2e2;border:1px dashed #dc2626;"></span>Downtime / Delay</span>
          <span class="leg-item" data-layer="moved"><span class="swatch" style="background:#fef3c7;border:2px solid #d97706;"></span>Moved / Added</span>
          <span class="leg-item" data-layer="violations"><span class="swatch" style="background:#fee2e2;border:2px solid #dc2626;"></span>Violations</span>
          <span class="leg-item" id="legRush" style="display:none;cursor:default;"><span class="swatch" style="background:#b91c1c;border:1px solid #7f1d1d;"></span>Rush Order (J_RUSH)</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <button type="button" class="btn btn-sm" id="btnClearSelection" style="display:none;">Clear Op Highlight</button>
          <button type="button" class="btn btn-sm" id="btnReturnReplay" style="display:none;">Return to Replay</button>
        </div>
      </div>
      <div class="gantt-stack">
        <div id="ganttBanner" class="preview-banner pending" style="display:none;"></div>
        <div class="gantt-box">
          <div class="gantt-box-hdr">
            <span>Baseline Schedule (Immutable Before Disruption)</span>
            <span class="mono" style="color:var(--ink-muted);font-size:11px;" id="baseMeta"></span>
          </div>
          <div class="gantt-scroll" id="ganttBaselineWrap"></div>
        </div>
        <div class="gantt-box">
          <div class="gantt-box-hdr">
            <span id="revGanttTitle">Revised Schedule (Workspace Output)</span>
            <span class="mono" style="color:var(--ink-muted);font-size:11px;" id="revMeta"></span>
          </div>
          <div class="gantt-scroll" id="ganttRevisedWrap"></div>
        </div>
      </div>
      <div class="op-inspector" id="opInspector">
        <span style="color:var(--ink-muted);">Hover any bar for timing details; click an operation bar to cross-highlight it across Baseline and Revised charts.</span>
      </div>
    </div>

    <!-- Right: Trajectory Replay Timeline -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">Trajectory Replay Timeline</div>
          <div class="card-sub" id="replaySubText">Clean-room deterministic SHA-256 verification</div>
        </div>
        <div class="branch-tabs" role="tablist" aria-label="Trajectory branch selector">
          <button type="button" class="branch-tab active" data-branch="pass" id="tabPass">PASS</button>
          <button type="button" class="branch-tab" data-branch="fail" id="tabFail">FAIL</button>
        </div>
      </div>
      <div class="playback-bar">
        <div class="pb-btns">
          <button type="button" class="btn btn-sm" id="pbFirst" title="First step">|&lt;</button>
          <button type="button" class="btn btn-sm" id="pbPrev" title="Previous step">Prev</button>
          <button type="button" class="btn btn-accent btn-sm" id="pbPlay" title="Play or pause">Play</button>
          <button type="button" class="btn btn-sm" id="pbNext" title="Next step">Next</button>
          <button type="button" class="btn btn-sm" id="pbLast" title="Jump to final step">&gt;|</button>
        </div>
        <span class="mono" style="font-size:11.5px;font-weight:700;color:var(--ink-2);" id="pbCounter">Step 0 / 0</span>
      </div>
      <div class="timeline-list" id="timelineList"></div>
      <div class="step-detail" id="stepDetail"></div>
      <div style="border-top:1px solid var(--border);padding:12px 14px;">
        <div class="sec-mini-lbl" style="margin-bottom:8px;">
          <span id="checksPanelTitle">External Verifier Evidence</span>
          <span id="checksSummaryBadge" class="badge badge-pass">—</span>
        </div>
        <div class="tbl-wrap">
          <table class="data-tbl" style="font-size:11.5px;" id="activeChecksTable">
            <thead><tr><th>Check</th><th>Tier</th><th>Status</th><th>Evidence</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- 5-Tier Automatic Calibration Matrix -->
  <section class="card" aria-label="5-tier automatic calibration matrix">
    <div class="card-hdr">
      <div>
        <div class="card-title">5-Tier Automatic Calibration Matrix</div>
        <div class="card-sub">Every task is gated across 5 canonical probes to confirm 3-tier discrimination and anti-false-alarm integrity. Click any row to inspect scoring evidence and project its schedule onto the Gantt above.</div>
      </div>
      <span id="calMatrixBadge" class="badge badge-pass">5 / 5 MATCHED</span>
    </div>
    <div class="tbl-wrap">
      <table class="data-tbl" id="calTable">
        <thead>
          <tr>
            <th>Canonical Tier</th>
            <th>Verifier Fixture</th>
            <th>Expected</th>
            <th>Actual</th>
            <th>Score</th>
            <th>J / J*</th>
            <th>Moved / Shift</th>
            <th>change_log</th>
            <th>Match</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="checks-detail-box" id="calDetailBox" style="display:none;"></div>
  </section>

  <!-- Bottom Row: Public Workspace Files + 1-Line swap-material -->
  <section class="bottom-grid">
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">public_workspace Inspector</div>
          <div class="card-sub">Strict agent-visible sandbox files (private_eval/ is never mounted).</div>
        </div>
        <span class="mono" style="font-size:11px;color:var(--ink-muted);" id="pubTotalSummary"></span>
      </div>
      <div class="card-body">
        <div class="file-tabs" id="fileTabs"></div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:8px;flex-wrap:wrap;">
          <span class="mono" style="font-size:11px;color:var(--ink-muted);" id="fileMetaLine"></span>
          <span id="fileStatusBadge" class="badge badge-neutral" style="font-size:10px;">IMMUTABLE SRC</span>
        </div>
        <div id="fileViewerWrap"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">1-Line Factory Swap (<code class="mono" style="font-size:12px;">swap-material</code>)</div>
          <div class="card-sub">Zero code changes: drop any public OR-Library JSP instance to synthesize and auto-calibrate a new task.</div>
        </div>
        <span class="badge badge-neutral mono">CLI Recipe</span>
      </div>
      <div class="card-body">
        <div class="builder-grid">
          <div class="field">
            <label for="cmdInstance">OR-Library Instance</label>
            <select id="cmdInstance"></select>
          </div>
          <div class="field">
            <label for="cmdScenario">Disruption Scenario</label>
            <select id="cmdScenario">
              <option value="machine_breakdown">machine_breakdown</option>
              <option value="material_delay">material_delay</option>
              <option value="export_rush_order">export_rush_order</option>
              <option value="clean_no_conflict">clean_no_conflict</option>
            </select>
          </div>
          <div class="field">
            <label for="cmdSeed">Seed</label>
            <input id="cmdSeed" type="number" value="42" min="0" max="99999"/>
          </div>
        </div>
        <div class="cmd-box">
          <span id="cmdPreview"></span>
          <button type="button" class="btn btn-sm" id="btnCopyCmd" style="background:#1e293b;color:#f8fafc;border-color:#334155;">Copy</button>
        </div>
        <div class="pipe-steps">
          <div class="pipe-step">
            <div class="ps-n">STEP 01</div>
            <div class="ps-t">Parse &amp; SHA-256</div>
            <div class="ps-d">Hashes unmodified OR-Library input and solves baseline JSP schedule.</div>
          </div>
          <div class="pipe-step">
            <div class="ps-n">STEP 02</div>
            <div class="ps-t">CP-SAT S* / J*</div>
            <div class="ps-d">Layers labeled disruption and solves hidden reference in private_eval/.</div>
          </div>
          <div class="pipe-step">
            <div class="ps-n">STEP 03</div>
            <div class="ps-t">5-Fixture Gate</div>
            <div class="ps-d">Auto-runs optimal, alternative, bad_changelog, frozen_edit, and baseline probes.</div>
          </div>
        </div>
        <div class="sec-mini-lbl" style="margin-bottom:6px;">
          <span>Export Pipeline Snapshot (demo_outputs/)</span>
          <span class="mono" style="font-size:10px;color:var(--ink-muted);" id="splitSummaryText"></span>
        </div>
        <div class="export-strip" id="exportStrip"></div>
      </div>
    </div>
  </section>

  <footer class="footer">
    <div>ReschedBench · ModelScope AI Open 2027 Track 8.1 · Provenance: OR-Library via tamy0612/JSPLIB (disruptions programmatically synthesized &amp; labeled) · Apache-2.0</div>
    <div class="mono" id="footerBuildInfo">Self-contained offline HTML · Zero external CDN requests</div>
  </footer>
</main>

<div id="ganttTooltip" role="tooltip"></div>
<div id="toast" role="status" aria-live="polite"></div>

<script>
const STUDIO_DATA = __STUDIO_PAYLOAD__;

/* ---------- Compact Pure-JS SHA-256 (matches workspace.py compute_dir_fingerprint bit-for-bit) ---------- */
const Sha256 = (function() {
  const K = new Uint32Array([
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
  ]);
  const rotr = (n, x) => (x >>> n) | (x << (32 - n));
  function digestBytes(bytes) {
    let h0=0x6a09e667,h1=0xbb67ae85,h2=0x3c6ef372,h3=0xa54ff53a,h4=0x510e527f,h5=0x9b05688c,h6=0x1f83d9ab,h7=0x5be0cd19;
    const len = bytes.length;
    const bitLen = len * 8;
    const total = ((len + 9 + 63) >> 6) << 6;
    const buf = new Uint8Array(total);
    buf.set(bytes);
    buf[len] = 0x80;
    const dv = new DataView(buf.buffer);
    dv.setUint32(total - 8, Math.floor(bitLen / 0x100000000), false);
    dv.setUint32(total - 4, bitLen >>> 0, false);
    const w = new Uint32Array(64);
    for (let i = 0; i < total; i += 64) {
      for (let j = 0; j < 16; j++) w[j] = dv.getUint32(i + j * 4, false);
      for (let j = 16; j < 64; j++) {
        const s0 = rotr(7, w[j-15]) ^ rotr(18, w[j-15]) ^ (w[j-15] >>> 3);
        const s1 = rotr(17, w[j-2]) ^ rotr(19, w[j-2]) ^ (w[j-2] >>> 10);
        w[j] = (w[j-16] + s0 + w[j-7] + s1) >>> 0;
      }
      let a=h0,b=h1,c=h2,d=h3,e=h4,f=h5,g=h6,h=h7;
      for (let j = 0; j < 64; j++) {
        const S1 = rotr(6, e) ^ rotr(11, e) ^ rotr(25, e);
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + K[j] + w[j]) >>> 0;
        const S0 = rotr(2, a) ^ rotr(13, a) ^ rotr(22, a);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + maj) >>> 0;
        h=g; g=f; f=e; e=(d + t1) >>> 0; d=c; c=b; b=a; a=(t1 + t2) >>> 0;
      }
      h0=(h0+a)>>>0; h1=(h1+b)>>>0; h2=(h2+c)>>>0; h3=(h3+d)>>>0;
      h4=(h4+e)>>>0; h5=(h5+f)>>>0; h6=(h6+g)>>>0; h7=(h7+h)>>>0;
    }
    return [h0,h1,h2,h3,h4,h5,h6,h7].map(x => x.toString(16).padStart(8, "0")).join("");
  }
  const enc = new TextEncoder();
  function fingerprintFiles(fileMap) {
    const keys = Object.keys(fileMap).sort();
    const chunks = [];
    let totalLen = 0;
    for (const rel of keys) {
      const relB = enc.encode(rel);
      const dataB = enc.encode(fileMap[rel]);
      const p1 = enc.encode("PATH:");
      const p2 = enc.encode("\0LEN:" + dataB.length + "\0DATA:");
      const p3 = enc.encode("\n");
      chunks.push(p1, relB, p2, dataB, p3);
      totalLen += p1.length + relB.length + p2.length + dataB.length + p3.length;
    }
    const merged = new Uint8Array(totalLen);
    let off = 0;
    for (const ch of chunks) { merged.set(ch, off); off += ch.length; }
    return digestBytes(merged);
  }
  return { fingerprintFiles };
})();

/* ---------- Color & Utility Helpers ---------- */
const JOB_COLORS = [
  "#2563eb", "#0891b2", "#059669", "#4f46e5", "#0d9488",
  "#7c3aed", "#b45309", "#be185d", "#475569", "#65a30d",
];

const state = {
  taskIdx: 0,
  branch: "pass",
  stepIdx: 0,
  playing: false,
  timer: null,
  selectedCalIdx: null,
  previewCalFixture: false,
  selectedOpKey: null,
  selectedFile: "disruption_notice.md",
  simFiles: {},
  simDirty: false,
  simRestored: false,
  resetNote: "",
  layers: { frozen: true, disruption: true, moved: true, violations: true },
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function shortHash(h, n = 12) {
  if (!h) return "—";
  return h.length > n ? h.slice(0, n) + "..." : h;
}

function verdictBadgeClass(v) {
  if (v === "PASS") return "badge-pass";
  if (v === "PARTIAL") return "badge-partial";
  return "badge-fail";
}

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), 1800);
}

function copyText(text, label) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => toast(label || "Copied")).catch(() => fallbackCopy(text, label));
  } else {
    fallbackCopy(text, label);
  }
}

function fallbackCopy(text, label) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); toast(label || "Copied"); } catch (_) {}
  document.body.removeChild(ta);
}

function currentTask() { return STUDIO_DATA.tasks[state.taskIdx]; }

function currentBranchObj() { return currentTask().trajectories[state.branch]; }

function parseScheduleCsv(text) {
  const lines = String(text || "").trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return null;
  const cols = lines[0].split(",").map(s => s.trim());
  const idxJ = cols.indexOf("job_id"), idxO = cols.indexOf("op_idx"),
        idxM = cols.indexOf("machine_id"), idxS = cols.indexOf("start"), idxE = cols.indexOf("end");
  if (idxJ < 0 || idxO < 0 || idxM < 0 || idxS < 0 || idxE < 0) return null;
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(",").map(s => s.trim());
    if (parts.length < 5) continue;
    rows.push({
      job_id: parts[idxJ],
      op_idx: parseInt(parts[idxO], 10),
      machine_id: parts[idxM],
      start: parseInt(parts[idxS], 10),
      end: parseInt(parts[idxE], 10),
    });
  }
  return rows;
}

function initSimFilesForTask(task) {
  state.simFiles = {};
  for (const f of task.public_files) state.simFiles[f.path] = f.content;
  state.simDirty = false;
  state.simRestored = false;
  state.resetNote = `${task.public_files.length} files mounted cleanly`;
  if (!task.public_files.some(f => f.path === state.selectedFile)) {
    state.selectedFile = task.public_files[0]?.path || "";
  }
}

function extractViolationKeys(verification) {
  const keys = new Set();
  if (!verification || !Array.isArray(verification.checks)) return keys;
  for (const c of verification.checks) {
    if (c.passed || !c.evidence) continue;
    const ev = c.evidence;
    if (Array.isArray(ev.frozen_violations)) ev.frozen_violations.forEach(v => keys.add(`${v.key[0]}:${v.key[1]}`));
    if (Array.isArray(ev.past_violations)) ev.past_violations.forEach(v => keys.add(`${v.key[0]}:${v.key[1]}`));
    if (Array.isArray(ev.violations)) {
      ev.violations.forEach(v => {
        if (Array.isArray(v.key)) keys.add(`${v.key[0]}:${v.key[1]}`);
        if (v.job_id !== undefined && v.op_a !== undefined) keys.add(`${v.job_id}:${v.op_a}`);
        if (v.job_id !== undefined && v.op_b !== undefined) keys.add(`${v.job_id}:${v.op_b}`);
      });
    }
    if (Array.isArray(ev.overlaps)) {
      ev.overlaps.forEach(v => {
        if (Array.isArray(v.op_a)) keys.add(`${v.op_a[0]}:${v.op_a[1]}`);
        if (Array.isArray(v.op_b)) keys.add(`${v.op_b[0]}:${v.op_b[1]}`);
      });
    }
    if (Array.isArray(ev.missing_keys)) ev.missing_keys.forEach(k => keys.add(`${k[0]}:${k[1]}`));
    if (Array.isArray(ev.bad_spec)) ev.bad_spec.forEach(v => keys.add(`${v.key[0]}:${v.key[1]}`));
  }
  return keys;
}

function scheduleStateAtStep(task, branchObj, stepIdx) {
  const steps = branchObj.trajectory.steps;
  let rows = null;
  let wroteStep = -1;
  for (let i = 0; i <= Math.min(stepIdx, steps.length - 1); i++) {
    const st = steps[i];
    if (st.action.tool === "write_file" && st.action.args.path === "revised_schedule.csv") {
      rows = parseScheduleCsv(st.action.args.content);
      wroteStep = i;
    }
  }
  return { rows, wroteStep };
}

/* ---------- Render SVG Gantt ---------- */
function buildGanttSvg(task, rows, opts) {
  const machines = task.machines;
  const dis = task.disruption;
  const tDis = task.t_disrupt;
  const leftPad = 56, rightPad = 24, topPad = 32, rowH = 34, width = 820;
  const plotW = width - leftPad - rightPad;
  const height = topPad + machines.length * rowH + 30;
  const maxT = opts.maxT;
  const scale = plotW / Math.max(1, maxT);

  const baseMap = {};
  for (const r of task.baseline_schedule) baseMap[`${r.job_id}:${r.op_idx}`] = r;

  const movedKeys = opts.movedKeys || new Set();
  const violKeys = opts.violKeys || new Set();
  const isBaseline = !!opts.isBaseline;

  const uid = isBaseline ? "b" : "r";
  const parts = [];
  parts.push(`<svg viewBox="0 0 ${width} ${height}" class="gantt-svg" data-role="${uid}" xmlns="http://www.w3.org/2000/svg">`);
  parts.push(`<defs>
    <pattern id="hatch_${uid}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#fee2e2" fill-opacity="0.78"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#fca5a5" stroke-width="2.5"/>
    </pattern>
  </defs>`);
  parts.push(`<rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff"/>`);

  // Frozen background band
  if (state.layers.frozen) {
    const fw = Math.max(0, tDis * scale);
    parts.push(`<rect x="${leftPad}" y="${topPad}" width="${fw.toFixed(1)}" height="${machines.length * rowH}" fill="#f1f5f9" fill-opacity="0.88"/>`);
    if (fw > 54) {
      parts.push(`<text x="${leftPad + 6}" y="${topPad - 10}" font-size="10" font-weight="700" fill="#475569">FROZEN PREFIX</text>`);
    }
  }

  // Time grid ticks
  const roughStep = maxT / 10;
  const niceStep = roughStep <= 5 ? 5 : roughStep <= 10 ? 10 : roughStep <= 25 ? 25 : roughStep <= 50 ? 50 : roughStep <= 100 ? 100 : Math.ceil(roughStep / 50) * 50;
  for (let t = 0; t <= maxT; t += niceStep) {
    const x = leftPad + t * scale;
    parts.push(`<line x1="${x.toFixed(1)}" y1="${topPad}" x2="${x.toFixed(1)}" y2="${topPad + machines.length * rowH}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${height - 10}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace,monospace">${t}</text>`);
  }

  // Machine lanes
  const mIdx = {};
  machines.forEach((m, i) => {
    mIdx[m] = i;
    const y = topPad + i * rowH;
    if (i % 2 === 1) {
      parts.push(`<rect x="${leftPad}" y="${y}" width="${plotW}" height="${rowH}" fill="#0f172a" fill-opacity="0.018"/>`);
    }
    parts.push(`<line x1="${leftPad}" y1="${y + rowH}" x2="${leftPad + plotW}" y2="${y + rowH}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${leftPad - 9}" y="${y + 21}" text-anchor="end" font-size="11.5" font-weight="700" fill="#334155" font-family="ui-monospace,monospace">${esc(m)}</text>`);
  });

  // Downtime window
  if (state.layers.disruption && dis.machine_id && mIdx[dis.machine_id] !== undefined && dis.t_down_start != null && dis.t_down_end != null && dis.t_down_end > dis.t_down_start) {
    const y = topPad + mIdx[dis.machine_id] * rowH + 2;
    const x = leftPad + dis.t_down_start * scale;
    const w = Math.max(4, (dis.t_down_end - dis.t_down_start) * scale);
    parts.push(`<rect x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${rowH - 4}" rx="3" fill="url(#hatch_${uid})" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,2"/>`);
    if (w >= 32) {
      parts.push(`<text x="${(x + w / 2).toFixed(1)}" y="${y + 19}" text-anchor="middle" font-size="9" font-weight="800" fill="#991b1b" font-family="ui-monospace,monospace">DOWN</text>`);
    }
  }

  // Material delay ETA line
  if (state.layers.disruption && dis.scenario === "material_delay" && dis.new_release_time != null) {
    const etaX = leftPad + dis.new_release_time * scale;
    parts.push(`<line x1="${etaX.toFixed(1)}" y1="${topPad - 3}" x2="${etaX.toFixed(1)}" y2="${topPad + machines.length * rowH + 2}" stroke="#d97706" stroke-width="1.8" stroke-dasharray="3,2"/>`);
    parts.push(`<text x="${(etaX + 3).toFixed(1)}" y="${topPad - 9}" font-size="9.5" font-weight="700" fill="#b45309" font-family="ui-monospace,monospace">ETA=${dis.new_release_time}</text>`);
  }

  // Operation bars
  for (const r of rows) {
    if (mIdx[r.machine_id] === undefined) continue;
    const key = `${r.job_id}:${r.op_idx}`;
    const baseOp = baseMap[key];
    const isRush = r.job_id === "J_RUSH";
    const isFrozen = baseOp ? baseOp.start < tDis : false;
    const isMoved = !isBaseline && state.layers.moved && movedKeys.has(key);
    const isViol = !isBaseline && state.layers.violations && violKeys.has(key);
    const isSel = state.selectedOpKey === key;
    const hasSel = state.selectedOpKey !== null;

    const jnumMatch = String(r.job_id).match(/\d+/);
    const jnum = jnumMatch ? parseInt(jnumMatch[0], 10) : 0;
    const fill = isRush ? "#b91c1c" : JOB_COLORS[jnum % JOB_COLORS.length];
    let stroke = "#ffffff", sw = 1.0, opacity = isFrozen ? 0.62 : 0.94;
    if (isRush) { stroke = "#7f1d1d"; sw = 1.8; opacity = 0.98; }
    else if (isMoved) { stroke = "#d97706"; sw = 2.6; }
    else if (isFrozen) { stroke = "#334155"; sw = 1.1; }

    const y = topPad + mIdx[r.machine_id] * rowH + 6;
    const x = leftPad + r.start * scale;
    const w = Math.max(3, (r.end - r.start) * scale);
    const cls = ["gantt-op"];
    if (hasSel && !isSel) cls.push("dimmed");
    if (isSel) cls.push("selected");
    if (isViol) cls.push("violating");

    const label = isRush ? `RUSH.${r.op_idx}` : `${r.job_id}.${r.op_idx}`;
    const bStart = baseOp ? baseOp.start : "";
    const bEnd = baseOp ? baseOp.end : "";
    const statusLabel = isViol ? "VIOLATION" : isRush ? "ADDED RUSH" : isMoved ? "MOVED" : isFrozen ? "FROZEN" : "UNCHANGED";

    parts.push(`<g class="${cls.join(" ")}" data-opkey="${esc(key)}" data-job="${esc(r.job_id)}" data-op="${r.op_idx}" data-m="${esc(r.machine_id)}" data-s="${r.start}" data-e="${r.end}" data-bs="${bStart}" data-be="${bEnd}" data-status="${statusLabel}">`);
    parts.push(`<rect class="op-bar" x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${rowH - 12}" rx="4" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}"/>`);
    if (w >= 34) {
      parts.push(`<text x="${(x + w / 2).toFixed(1)}" y="${y + 15}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff" font-family="ui-monospace,monospace" pointer-events="none">${esc(label)}</text>`);
    }
    if (isViol) {
      parts.push(`<circle cx="${(x + w).toFixed(1)}" cy="${y}" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>`);
    }
    parts.push(`</g>`);
  }

  // Freeze line on top
  if (state.layers.frozen) {
    const fx = leftPad + tDis * scale;
    parts.push(`<line x1="${fx.toFixed(1)}" y1="${topPad - 4}" x2="${fx.toFixed(1)}" y2="${topPad + machines.length * rowH + 3}" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5,3"/>`);
    parts.push(`<text x="${(fx + 4).toFixed(1)}" y="${topPad - 9}" font-size="10" font-weight="700" fill="#b91c1c" font-family="ui-monospace,monospace">t_disrupt=${tDis}</text>`);
  }

  parts.push(`</svg>`);
  return parts.join("");
}

function bindGanttInteractions(container, task) {
  const tt = document.getElementById("ganttTooltip");
  container.querySelectorAll(".gantt-op").forEach(g => {
    g.addEventListener("mouseenter", () => {
      const ds = g.dataset;
      const jm = task.jobs_meta[ds.job] || {};
      const dur = parseInt(ds.e, 10) - parseInt(ds.s, 10);
      const delta = ds.bs !== "" ? parseInt(ds.s, 10) - parseInt(ds.bs, 10) : null;
      const deltaStr = delta === null ? "new op" : (delta === 0 ? "0" : (delta > 0 ? `+${delta}` : `${delta}`));
      tt.innerHTML =
        `<div class="tt-head">${esc(ds.job)}.${esc(ds.op)} · ${esc(ds.m)}</div>` +
        `<div class="tt-row"><span>Window</span><span>[${esc(ds.s)}, ${esc(ds.e)}) (${dur})</span></div>` +
        `<div class="tt-row"><span>Baseline</span><span>${ds.bs !== "" ? `[${esc(ds.bs)}, ${esc(ds.be)})` : "—"}</span></div>` +
        `<div class="tt-row"><span>Delta</span><span>${esc(deltaStr)}</span></div>` +
        `<div class="tt-row"><span>Status</span><span>${esc(ds.status)}</span></div>` +
        (jm.due_date != null ? `<div class="tt-row"><span>Due / Weight</span><span>t&lt;=${jm.due_date} (w=${jm.tardiness_weight})</span></div>` : "") +
        (jm.customer_region ? `<div class="tt-row"><span>Region</span><span>${esc(jm.customer_region)}</span></div>` : "");
      tt.style.display = "block";
    });
    g.addEventListener("mousemove", ev => {
      const pad = 14;
      const w = tt.offsetWidth || 220;
      const h = tt.offsetHeight || 120;
      let left = ev.clientX + pad;
      let top = ev.clientY + pad;
      if (left + w > window.innerWidth - 10) left = ev.clientX - w - pad;
      if (top + h > window.innerHeight - 10) top = ev.clientY - h - pad;
      tt.style.left = `${left}px`;
      tt.style.top = `${top}px`;
    });
    g.addEventListener("mouseleave", () => { tt.style.display = "none"; });
    g.addEventListener("click", () => {
      const key = g.dataset.opkey;
      state.selectedOpKey = state.selectedOpKey === key ? null : key;
      renderGanttsAndOpBar();
    });
  });
}

/* ---------- Active Views Computation ---------- */
function getActiveRevisedView() {
  const task = currentTask();
  if (state.previewCalFixture && state.selectedCalIdx !== null) {
    const fx = task.calibration.fixtures[state.selectedCalIdx];
    const redacted = !Array.isArray(fx.schedule_rows);
    return {
      source: "calibration",
      label: `Fixture: ${fx.fixture_name}`,
      rows: redacted ? task.baseline_schedule : fx.schedule_rows,
      pending: redacted,
      redacted,
      verification: fx.verification,
      verdict: fx.actual_verdict,
      score: fx.score,
    };
  }
  const br = currentBranchObj();
  const { rows, wroteStep } = scheduleStateAtStep(task, br, state.stepIdx);
  const atFinal = state.stepIdx >= br.trajectory.steps.length - 1;
  if (rows) {
    return {
      source: "trajectory",
      label: `${state.branch.toUpperCase()} · Step ${state.stepIdx} (written at step ${wroteStep})`,
      rows,
      pending: false,
      redacted: false,
      verification: br.trajectory.verification,
      verdict: br.trajectory.verdict,
      score: br.trajectory.score,
      atFinal,
    };
  }
  const redacted = Boolean(br.trajectory.redacted && wroteStep >= 0);
  return {
    source: "trajectory",
    label: `${state.branch.toUpperCase()} · Step ${state.stepIdx} (baseline view)`,
    rows: task.baseline_schedule,
    pending: true,
    redacted,
    verification: br.trajectory.verification,
    verdict: br.trajectory.verdict,
    score: br.trajectory.score,
    atFinal,
  };
}

function renderTaskSelector() {
  const sel = document.getElementById("taskSelect");
  sel.innerHTML = "";
  const groups = {};
  STUDIO_DATA.tasks.forEach((t, i) => {
    (groups[t.factory_id] = groups[t.factory_id] || []).push({ t, i });
  });
  Object.keys(groups).sort().forEach(fid => {
    const og = document.createElement("optgroup");
    og.label = `Factory: ${fid}`;
    groups[fid].forEach(({ t, i }) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${t.dir_name}  (${t.scenario})`;
      if (i === state.taskIdx) opt.selected = true;
      og.appendChild(opt);
    });
    sel.appendChild(og);
  });
}

function renderHeaderAndReset() {
  const task = currentTask();
  document.getElementById("taskHeading").textContent = task.dir_name;
  const scenB = document.getElementById("scenarioBadge");
  scenB.textContent = task.scenario;
  scenB.className = "badge " + (task.scenario === "clean_no_conflict" ? "badge-clean" : "badge-neutral");

  const splitB = document.getElementById("splitBadge");
  const splitLow = String(task.split || "").toLowerCase();
  if (splitLow === "heldout" || splitLow === "val" || splitLow === "test") {
    splitB.textContent = splitLow === "heldout" ? "HELDOUT FACTORY" : `${splitLow.toUpperCase()} SPLIT`;
    splitB.className = "badge badge-heldout";
  } else if (splitLow === "train") {
    splitB.textContent = "TRAIN FACTORY";
    splitB.className = "badge badge-train";
  } else {
    splitB.textContent = task.factory_id.toUpperCase();
    splitB.className = "badge badge-neutral";
  }

  document.getElementById("taskTitle").textContent =
    `${task.title}${task.dir_name !== task.task_id ? `  ·  task_id: ${task.task_id}` : ""}`;

  const ms = document.getElementById("taskMetaStrip");
  ms.innerHTML =
    `<span class="meta-item">OR-Library <strong>${esc(task.source_name)}</strong></span>` +
    `<span class="meta-item">SHA-256 <span class="hash-chip" id="copySrcSha" title="Click to copy full source SHA-256">${esc(shortHash(task.source_sha256, 16))}</span></span>` +
    `<span class="meta-item"><strong>${task.num_machines}</strong> machines · <strong>${task.num_jobs}</strong> jobs · <strong>${task.num_operations}</strong> ops</span>` +
    `<span class="meta-item">Freeze <strong>t &lt; ${task.t_disrupt}</strong></span>` +
    `<span class="meta-item">Makespan <strong>${task.baseline_makespan}</strong></span>` +
    `<span class="meta-item">Solver <strong>${esc(task.solver_status || "OPTIMAL")}</strong> (${task.solver_wall_s ?? 0}s)</span>`;
  document.getElementById("copySrcSha").addEventListener("click", () => copyText(task.source_sha256, "Source SHA-256 copied"));

  // Nav calibration badge
  const cal = task.calibration;
  const pill = document.getElementById("navCalPill");
  pill.textContent = `Calibration ${cal.matched_count}/${cal.total_count}`;
  pill.className = "nav-pill " + (cal.all_matched ? "ok" : "");

  // Reset box live fingerprint
  const liveFp = Sha256.fingerprintFiles(state.simFiles);
  const initFp = task.workspace_init_hash;
  const match = liveFp === initFp;
  const fpEl = document.getElementById("fpReadout");
  fpEl.textContent = liveFp;
  fpEl.className = "fp-readout tnum" + (!match ? " dirty" : (state.simRestored ? " restored" : ""));

  const stB = document.getElementById("wsStateBadge");
  if (!match) {
    stB.textContent = "DIRTY · DIVERGED";
    stB.className = "badge badge-fail";
  } else if (state.simRestored) {
    stB.textContent = "RESTORED EXACT";
    stB.className = "badge badge-pass";
  } else {
    stB.textContent = "CLEAN · VERIFIED";
    stB.className = "badge badge-pass";
  }
  document.getElementById("resetLog").textContent = state.resetNote;
}

function renderKPIs() {
  const task = currentTask();
  const br = currentBranchObj();
  const tr = br.trajectory;
  const ver = tr.verification;
  const cal = task.calibration;

  document.getElementById("kpiVerdictLbl").textContent = `${state.branch.toUpperCase()} Trajectory Verdict`;
  const chip = document.getElementById("kpiBranchChip");
  chip.textContent = tr.verdict;
  chip.className = "badge " + verdictBadgeClass(tr.verdict);
  document.getElementById("kpiVerdictVal").textContent = `${tr.verdict} · ${Number(tr.score).toFixed(3)}`;
  document.getElementById("kpiVerdictNote").textContent =
    `${tr.num_steps} steps · finish() does not self-certify`;

  document.getElementById("kpiObjVal").textContent =
    `${ver.objective_value === null ? "N/A" : ver.objective_value} / ${ver.optimal_objective}`;
  document.getElementById("kpiObjNote").textContent =
    ver.optimality_gap_pct === null
      ? "Hard constraint violation blocked scoring"
      : `Optimality gap ${ver.optimality_gap_pct.toFixed(2)}% (pass <= ${task.scoring_thresholds.pass_gap_pct ?? 10}%)`;

  const logChip = document.getElementById("kpiLogChip");
  logChip.textContent = ver.change_log_valid ? "log valid" : "log mismatch";
  logChip.className = "badge " + (ver.change_log_valid ? "badge-pass" : "badge-fail");
  document.getElementById("kpiMoveVal").textContent = `${ver.num_moved_ops} ops · +${ver.total_shift}`;
  document.getElementById("kpiMoveNote").textContent =
    `nervousness w=${task.nervousness_weight}, fixed=${task.shift_fixed_cost}`;

  const gateOk = cal.all_matched && br.replay.replay_ok;
  const gChip = document.getElementById("kpiGateChip");
  gChip.textContent = gateOk ? "VERIFIED" : "CHECK";
  gChip.className = "badge " + (gateOk ? "badge-pass" : "badge-fail");
  document.getElementById("kpiGateVal").textContent = `${cal.matched_count}/${cal.total_count} · ${br.replay.replay_ok ? "REPLAY OK" : "DRIFT"}`;
  document.getElementById("kpiGateNote").textContent =
    `${br.replay.num_steps_replayed} steps replayed · ${br.replay.hash_mismatches.length} hash mismatches`;
}

function renderMiniMarkdown(src) {
  const inline = s => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  const lines = String(src || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inList = false;
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) {
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }
    if (line.startsWith("# ")) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${inline(line.slice(2))}</h3>`);
    } else if (/^\s*-\s+/.test(line)) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${inline(line.replace(/^\s*-\s+/, ""))}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${inline(line)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function renderGanttsAndOpBar() {
  const task = currentTask();
  const view = getActiveRevisedView();
  const baseMap = {};
  for (const r of task.baseline_schedule) baseMap[`${r.job_id}:${r.op_idx}`] = r;

  const movedKeys = new Set();
  let movedCount = 0;
  let addedCount = 0;
  if (!view.pending) {
    for (const r of view.rows) {
      const k = `${r.job_id}:${r.op_idx}`;
      if (!baseMap[k]) { movedKeys.add(k); addedCount++; }
      else if (r.start !== baseMap[k].start) { movedKeys.add(k); movedCount++; }
    }
  }
  const violKeys = view.pending ? new Set() : extractViolationKeys(view.verification);
  const legRush = document.getElementById("legRush");
  if (legRush) legRush.style.display = task.disruption.added_job ? "inline-flex" : "none";

  const allEnds = [
    ...task.baseline_schedule.map(r => r.end),
    ...view.rows.map(r => r.end),
  ];
  if (task.disruption.t_down_end != null) allEnds.push(task.disruption.t_down_end);
  if (task.disruption.new_release_time != null) allEnds.push(task.disruption.new_release_time + 6);
  const maxT = Math.max(...allEnds, 10) + Math.max(4, Math.round(Math.max(...allEnds, 10) * 0.05));

  document.getElementById("baseMeta").textContent = `${task.baseline_schedule.length} ops · makespan ${task.baseline_makespan}`;
  document.getElementById("revMeta").textContent = view.pending
    ? "awaiting write_file(revised_schedule.csv)"
    : `${view.rows.length} ops · ${movedCount} moved${addedCount ? `, ${addedCount} added` : ""} · ${violKeys.size} flagged`;
  document.getElementById("revGanttTitle").textContent = view.source === "calibration"
    ? `Revised Schedule — ${view.label}`
    : (view.pending ? "Revised Schedule (Pending Write)" : `Revised Schedule (${state.branch.toUpperCase()} Branch)`);
  document.getElementById("ganttContextBadge").textContent = view.source === "calibration"
    ? `FIXTURE · ${view.verdict}`
    : `REPLAY · ${view.verdict}`;
  document.getElementById("ganttContextBadge").className = "badge mono " + verdictBadgeClass(view.verdict);

  const banner = document.getElementById("ganttBanner");
  const btnRet = document.getElementById("btnReturnReplay");
  if (view.source === "calibration") {
    banner.style.display = "flex";
    banner.className = view.redacted ? "preview-banner pending" : "preview-banner";
    banner.innerHTML = view.redacted
      ? `<span>Held-out split: oracle schedule for <code>${esc(view.label)}</code> (${esc(view.verdict)} · ${Number(view.score).toFixed(3)}) is redacted to prevent leakage — displaying baseline.</span>`
      : `<span>Projecting calibration probe: <code>${esc(view.label)}</code> (${esc(view.verdict)} · ${Number(view.score).toFixed(3)})</span>`;
    btnRet.style.display = "inline-flex";
  } else if (view.redacted) {
    banner.style.display = "flex";
    banner.className = "preview-banner pending";
    banner.innerHTML = `<span>Held-out split: PASS-trajectory oracle file payload is redacted from this static bundle — displaying public baseline.</span>`;
    btnRet.style.display = "none";
  } else if (view.pending) {
    banner.style.display = "flex";
    banner.className = "preview-banner pending";
    banner.innerHTML = `<span>Step ${state.stepIdx} has not written <code>revised_schedule.csv</code> yet — showing initial baseline state. Step forward to watch mutations apply live.</span>`;
    btnRet.style.display = "none";
  } else {
    banner.style.display = "none";
    btnRet.style.display = "none";
  }

  document.getElementById("btnClearSelection").style.display = state.selectedOpKey ? "inline-flex" : "none";

  const bw = document.getElementById("ganttBaselineWrap");
  const rw = document.getElementById("ganttRevisedWrap");
  bw.innerHTML = buildGanttSvg(task, task.baseline_schedule, { isBaseline: true, maxT });
  rw.innerHTML = buildGanttSvg(task, view.rows, { isBaseline: false, maxT, movedKeys, violKeys });
  bindGanttInteractions(bw, task);
  bindGanttInteractions(rw, task);

  // Update cross-highlight inspector bar
  const oi = document.getElementById("opInspector");
  if (!state.selectedOpKey) {
    oi.innerHTML = `<span style="color:var(--ink-muted);">Hover any bar for timing details; click an operation bar to cross-highlight it across Baseline and Revised charts.</span>`;
  } else {
    const bOp = baseMap[state.selectedOpKey];
    const rOp = view.rows.find(r => `${r.job_id}:${r.op_idx}` === state.selectedOpKey);
    const jid = (bOp || rOp).job_id;
    const jm = task.jobs_meta[jid] || {};
    const isViol = violKeys.has(state.selectedOpKey);
    const isMov = movedKeys.has(state.selectedOpKey);
    const delta = bOp && rOp ? rOp.start - bOp.start : null;
    oi.innerHTML =
      `<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">` +
      `<span class="badge badge-dark mono">${esc(state.selectedOpKey.replace(":", "."))}</span>` +
      `<span>Machine <strong>${esc((rOp || bOp).machine_id)}</strong></span>` +
      `<span>Baseline: <code class="mono">${bOp ? `[${bOp.start}, ${bOp.end})` : "added"}</code></span>` +
      `<span>Revised: <code class="mono">${rOp ? `[${rOp.start}, ${rOp.end})` : "—"}</code></span>` +
      `<span>Shift: <code class="mono">${delta === null ? "new" : (delta > 0 ? `+${delta}` : delta)}</code></span>` +
      (jm.due_date != null ? `<span>Due: <code class="mono">t&lt;=${jm.due_date}</code></span>` : "") +
      `</div>` +
      `<div style="display:flex;gap:6px;">` +
      (isViol ? `<span class="badge badge-fail">VIOLATION</span>` : "") +
      (isMov ? `<span class="badge badge-partial">MODIFIED</span>` : "") +
      (bOp && bOp.start < task.t_disrupt ? `<span class="badge badge-neutral">FROZEN</span>` : "") +
      `</div>`;
  }
}

function renderChecksTable(tableBody, verification) {
  tableBody.innerHTML = "";
  const checks = (verification && verification.checks) || [];
  for (const c of checks) {
    const tr = document.createElement("tr");
    const chips = [];
    const ev = c.evidence || {};
    if (!c.passed) {
      if (Array.isArray(ev.frozen_violations)) {
        ev.frozen_violations.forEach(v => chips.push({ k: `${v.key[0]}:${v.key[1]}`, label: `${v.key[0]}.${v.key[1]} (${v.frozen_start}->${v.actual_start})` }));
      }
      if (Array.isArray(ev.violations)) {
        ev.violations.forEach(v => {
          if (Array.isArray(v.key)) chips.push({ k: `${v.key[0]}:${v.key[1]}`, label: `${v.key[0]}.${v.key[1]} ${v.type || ""}` });
          else if (v.job_id !== undefined) chips.push({ k: `${v.job_id}:${v.op_a}`, label: `${v.job_id}.${v.op_a}->${v.op_b}` });
        });
      }
      if (Array.isArray(ev.overlaps)) {
        ev.overlaps.forEach(v => chips.push({ k: `${v.op_a[0]}:${v.op_a[1]}`, label: `${v.machine_id}: ${v.op_a[0]}.${v.op_a[1]} x ${v.op_b[0]}.${v.op_b[1]}` }));
      }
      if (Array.isArray(ev.missing_keys)) {
        ev.missing_keys.forEach(k => chips.push({ k: `${k[0]}:${k[1]}`, label: `missing log ${k[0]}.${k[1]}` }));
      }
    }
    const chipHtml = chips.map(ch => `<button type="button" class="viol-chip" data-opkey="${esc(ch.k)}">${esc(ch.label)}</button>`).join("");
    tr.innerHTML =
      `<td><code class="mono" style="font-size:11px;">${esc(c.name)}</code></td>` +
      `<td><span class="badge badge-neutral" style="font-size:10px;">${c.is_hard ? "HARD" : "SOFT"}</span></td>` +
      `<td><span class="badge ${c.passed ? "badge-pass" : "badge-fail"}" style="font-size:10px;">${c.passed ? "PASS" : "FAIL"}</span></td>` +
      `<td style="color:var(--ink-2);">${esc(c.message)}${chipHtml ? `<div>${chipHtml}</div>` : ""}</td>`;
    tableBody.appendChild(tr);
  }
  tableBody.querySelectorAll(".viol-chip").forEach(btn => {
    btn.addEventListener("click", ev => {
      ev.stopPropagation();
      state.selectedOpKey = btn.dataset.opkey;
      renderGanttsAndOpBar();
      document.getElementById("ganttRevisedWrap").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
}

function renderTrajectory() {
  const task = currentTask();
  const brPass = task.trajectories.pass;
  const brFail = task.trajectories.fail;
  document.getElementById("tabPass").className = "branch-tab" + (state.branch === "pass" ? " active" : "");
  document.getElementById("tabFail").className = "branch-tab" + (state.branch === "fail" ? " active" : "");
  document.getElementById("tabPass").innerHTML = `PASS <span class="badge badge-pass" style="padding:0 5px;font-size:10px;">${Number(brPass.trajectory.score).toFixed(2)}</span>`;
  document.getElementById("tabFail").innerHTML = `FAIL <span class="badge badge-fail" style="padding:0 5px;font-size:10px;">${Number(brFail.trajectory.score).toFixed(2)}</span>`;

  const br = currentBranchObj();
  const steps = br.trajectory.steps;
  state.stepIdx = Math.max(0, Math.min(state.stepIdx, steps.length - 1));
  document.getElementById("pbCounter").textContent = `Step ${state.stepIdx + 1} / ${steps.length}`;
  document.getElementById("replaySubText").textContent = br.replay.replay_ok
    ? `Replay verified: ${br.replay.num_steps_replayed}/${steps.length} steps matched SHA-256`
    : `Replay mismatch detected (${br.replay.hash_mismatches.length})`;

  const tl = document.getElementById("timelineList");
  tl.innerHTML = "";
  steps.forEach((st, i) => {
    const mutated = st.state_hash_before !== st.state_hash_after;
    const tool = st.action.tool;
    const toolCls = tool === "finish" ? "tool-tag fin" : (tool === "write_file" ? "tool-tag mut" : "tool-tag");
    const div = document.createElement("div");
    div.className = "step-item" + (i === state.stepIdx ? " active" : (i < state.stepIdx ? " visited" : ""));
    div.innerHTML =
      `<div class="step-idx">${i}</div>` +
      `<div style="min-width:0;">` +
        `<div class="step-top">` +
          `<span class="${toolCls}">${esc(tool)}</span>` +
          (st.action.args && st.action.args.path ? `<span class="mono" style="font-size:11px;color:var(--ink-2);">${esc(st.action.args.path)}</span>` : "") +
          (mutated ? `<span class="hash-mut">HASH CHANGED</span>` : `<span class="hash-ro">READ-ONLY</span>`) +
        `</div>` +
        `<div class="step-thought" title="${esc(st.thought)}">${esc(st.thought || "—")}</div>` +
      `</div>` +
      `<div class="step-ms">${Number(st.elapsed_ms || 0).toFixed(2)}ms</div>`;
    div.addEventListener("click", () => {
      stopPlayback();
      state.previewCalFixture = false;
      state.stepIdx = i;
      renderTrajectory();
      renderGanttsAndOpBar();
    });
    tl.appendChild(div);
  });
  // Keep active step visible inside timelineList without scrolling the outer window
  const activeStepEl = tl.children[state.stepIdx];
  if (activeStepEl) {
    const top = activeStepEl.offsetTop - tl.offsetTop;
    const bottom = top + activeStepEl.offsetHeight;
    if (top < tl.scrollTop) tl.scrollTop = Math.max(0, top - 6);
    else if (bottom > tl.scrollTop + tl.clientHeight) tl.scrollTop = bottom - tl.clientHeight + 8;
  }

  // Active step details
  const cur = steps[state.stepIdx];
  const mutated = cur.state_hash_before !== cur.state_hash_after;
  const argsFormatted = JSON.stringify(cur.action.args || {}, null, 2);
  const obsRaw = typeof cur.observation === "string" ? cur.observation : JSON.stringify(cur.observation, null, 2);
  const obsTrim = obsRaw.length > 1800 ? obsRaw.slice(0, 1800) + "\n... [truncated for display]" : obsRaw;

  document.getElementById("stepDetail").innerHTML =
    `<div class="sd-hash-box">` +
      `<div><span class="sd-hash-lbl">state_hash_before</span><div class="sd-hash-val" title="${esc(cur.state_hash_before)}">${esc(shortHash(cur.state_hash_before, 20))}</div></div>` +
      `<div style="font-weight:700;color:${mutated ? "#b45309" : "#94a3b8"};">\u2192</div>` +
      `<div><span class="sd-hash-lbl">state_hash_after</span><div class="sd-hash-val ${mutated ? "changed" : ""}" title="${esc(cur.state_hash_after)}">${esc(shortHash(cur.state_hash_after, 20))}</div></div>` +
    `</div>` +
    `<div class="sec-mini-lbl"><span>Tool Arguments · ${esc(cur.action.tool)}</span><span class="badge ${cur.ok ? "badge-pass" : "badge-fail"}" style="font-size:10px;">code=${cur.code ?? 0}</span></div>` +
    `<pre class="code-block">${esc(argsFormatted.length > 1600 ? argsFormatted.slice(0, 1600) + "\n... [truncated]" : argsFormatted)}</pre>` +
    `<div class="sec-mini-lbl"><span>Observation</span>${cur.error ? `<span style="color:var(--fail-fg);">error: ${esc(cur.error)}</span>` : ""}</div>` +
    `<pre class="code-block" style="background:#111827;color:#cbd5e1;max-height:130px;">${esc(obsTrim)}</pre>`;

  // Verifier checks panel
  const ver = br.trajectory.verification;
  document.getElementById("checksPanelTitle").textContent = `External Verifier Evidence (${state.branch.toUpperCase()})`;
  const sb = document.getElementById("checksSummaryBadge");
  sb.textContent = `${ver.verdict} · ${Number(ver.score).toFixed(3)}`;
  sb.className = "badge " + verdictBadgeClass(ver.verdict);
  renderChecksTable(document.querySelector("#activeChecksTable tbody"), ver);
}

function renderCalibrationMatrix() {
  const task = currentTask();
  const cal = task.calibration;
  const mb = document.getElementById("calMatrixBadge");
  mb.textContent = `${cal.matched_count} / ${cal.total_count} MATCHED`;
  mb.className = "badge " + (cal.all_matched ? "badge-pass" : "badge-fail");

  const tbody = document.querySelector("#calTable tbody");
  tbody.innerHTML = "";
  cal.fixtures.forEach((fx, idx) => {
    const v = fx.verification;
    const barColor = fx.actual_verdict === "PASS" ? "#059669" : (fx.actual_verdict === "PARTIAL" ? "#d97706" : "#dc2626");
    const tr = document.createElement("tr");
    tr.className = "clickable" + (state.selectedCalIdx === idx ? " selected-row" : "");
    tr.innerHTML =
      `<td><code class="mono" style="font-weight:700;font-size:11.5px;">${esc(fx.tier_key)}</code></td>` +
      `<td><span class="mono" style="font-size:11.5px;color:var(--ink-2);">${esc(fx.fixture_name)}</span><div style="font-size:11px;color:var(--ink-muted);">${esc(fx.notes)}</div></td>` +
      `<td><span class="badge ${verdictBadgeClass(fx.expected_verdict)}">${esc(fx.expected_verdict)}</span></td>` +
      `<td><span class="badge ${verdictBadgeClass(fx.actual_verdict)}">${esc(fx.actual_verdict)}</span></td>` +
      `<td><div class="score-bar-wrap"><div class="score-bar"><span style="width:${Math.round(fx.score * 100)}%;background:${barColor};"></span></div><span class="mono tnum" style="font-weight:700;">${Number(fx.score).toFixed(3)}</span></div></td>` +
      `<td class="mono tnum">${v.objective_value === null ? "N/A" : v.objective_value} / ${v.optimal_objective}</td>` +
      `<td class="mono tnum">${v.num_moved_ops} / +${v.total_shift}</td>` +
      `<td><span class="badge ${v.change_log_valid ? "badge-pass" : "badge-fail"}" style="font-size:10px;">${v.change_log_valid ? "EXACT" : "INVALID"}</span></td>` +
      `<td><span class="badge ${fx.matched ? "badge-pass" : "badge-fail"}">${fx.matched ? "MATCH" : "DRIFT"}</span></td>` +
      `<td><button type="button" class="btn btn-sm" data-proj="${idx}">View on Gantt</button></td>`;
    tr.addEventListener("click", () => {
      state.selectedCalIdx = state.selectedCalIdx === idx ? null : idx;
      if (state.selectedCalIdx === null) state.previewCalFixture = false;
      renderCalibrationMatrix();
      renderGanttsAndOpBar();
    });
    tr.querySelector("button[data-proj]").addEventListener("click", ev => {
      ev.stopPropagation();
      stopPlayback();
      state.selectedCalIdx = idx;
      state.previewCalFixture = true;
      state.selectedOpKey = null;
      renderCalibrationMatrix();
      renderGanttsAndOpBar();
      document.getElementById("ganttRevisedWrap").scrollIntoView({ behavior: "smooth", block: "center" });
    });
    tbody.appendChild(tr);
  });

  const dbox = document.getElementById("calDetailBox");
  if (state.selectedCalIdx === null) {
    dbox.style.display = "none";
  } else {
    const fx = cal.fixtures[state.selectedCalIdx];
    dbox.style.display = "block";
    dbox.innerHTML =
      `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:8px;">` +
      `<div><strong class="mono">${esc(fx.tier_key)}</strong> <span style="color:var(--ink-muted);">(${esc(fx.fixture_name)})</span> — sub-item scoring evidence</div>` +
      `<span class="badge ${verdictBadgeClass(fx.actual_verdict)}">${esc(fx.actual_verdict)} · ${Number(fx.score).toFixed(3)}</span></div>` +
      `<div class="tbl-wrap"><table class="data-tbl" id="calEvidenceTbl" style="background:#fff;border:1px solid var(--border);border-radius:6px;"><thead><tr><th>Check</th><th>Tier</th><th>Status</th><th>Evidence</th></tr></thead><tbody></tbody></table></div>`;
    renderChecksTable(dbox.querySelector("tbody"), fx.verification);
  }
}

function renderPublicWorkspace() {
  const task = currentTask();
  const totalBytes = task.public_files.reduce((acc, f) => acc + f.size_bytes, 0);
  document.getElementById("pubTotalSummary").textContent = `${task.public_files.length} files · ${totalBytes} B`;

  const tabs = document.getElementById("fileTabs");
  tabs.innerHTML = "";
  task.public_files.forEach(f => {
    const liveContent = state.simFiles[f.path];
    const modified = liveContent !== f.content;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "file-tab" + (state.selectedFile === f.path ? " active" : "") + (modified ? " dirty-file" : "");
    btn.innerHTML = `${esc(f.path)} <span class="fsize">${f.size_bytes}B</span>`;
    btn.addEventListener("click", () => {
      state.selectedFile = f.path;
      renderPublicWorkspace();
    });
    tabs.appendChild(btn);
  });

  const fileObj = task.public_files.find(f => f.path === state.selectedFile) || task.public_files[0];
  if (!fileObj) return;
  const content = state.simFiles[fileObj.path] ?? fileObj.content;
  const modified = content !== fileObj.content;
  document.getElementById("fileMetaLine").textContent =
    `${fileObj.path} · src sha256: ${shortHash(fileObj.sha256, 18)} · ${content.length} chars`;
  const fsb = document.getElementById("fileStatusBadge");
  fsb.textContent = modified ? "SIMULATED DIRTY EDIT" : "IMMUTABLE SRC";
  fsb.className = "badge " + (modified ? "badge-fail" : "badge-neutral");

  const wrap = document.getElementById("fileViewerWrap");
  if (fileObj.path.endsWith(".md")) {
    wrap.innerHTML = `<div class="notice-md">${renderMiniMarkdown(content)}</div>`;
  } else {
    wrap.innerHTML = `<pre class="raw-pre">${esc(content)}</pre>`;
  }
}

function initSwapBuilder() {
  const sel = document.getElementById("cmdInstance");
  const list = (STUDIO_DATA.available_orlib && STUDIO_DATA.available_orlib.length)
    ? STUDIO_DATA.available_orlib
    : ["la02", "la03", "ft06", "la01"];
  sel.innerHTML = list.map(name => `<option value="${esc(name)}" ${name === "la03" ? "selected" : ""}>${esc(name)}</option>`).join("");
  const update = () => {
    const inst = sel.value;
    const scen = document.getElementById("cmdScenario").value;
    const seed = document.getElementById("cmdSeed").value || "42";
    document.getElementById("cmdPreview").textContent =
      `resched-bench swap-material --orlib data/orlib_raw/${inst} --out tasks/${inst}_${scen} --scenario ${scen} --seed ${seed}`;
  };
  sel.addEventListener("change", update);
  document.getElementById("cmdScenario").addEventListener("change", update);
  document.getElementById("cmdSeed").addEventListener("input", update);
  document.getElementById("btnCopyCmd").addEventListener("click", () => {
    copyText(document.getElementById("cmdPreview").textContent, "CLI command copied");
  });
  update();

  // Export pipeline summary
  const ds = STUDIO_DATA.demo_summary || {};
  document.getElementById("splitSummaryText").textContent =
    `Train: [${(ds.train_factories || []).join(", ") || "—"}] · Heldout: [${(ds.heldout_factories || []).join(", ") || "—"}]`;
  document.getElementById("exportStrip").innerHTML =
    `<div class="exp-pill"><div class="ek">Tasks Packed</div><div class="ev">${STUDIO_DATA.num_tasks}</div></div>` +
    `<div class="exp-pill"><div class="ek">SFT Rows</div><div class="ev">${ds.sft_rows ?? 0}</div></div>` +
    `<div class="exp-pill"><div class="ek">DPO Pairs</div><div class="ev">${ds.dpo_pairs ?? 0}</div></div>` +
    `<div class="exp-pill"><div class="ek">Replay Gate</div><div class="ev" style="color:${(ds.replay_pass_ok && ds.replay_fail_ok) ? "#065f46" : "#334155"};">${(ds.replay_pass_ok && ds.replay_fail_ok) ? "PASS" : "LIVE"}</div></div>`;
}

function stopPlayback() {
  state.playing = false;
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  document.getElementById("pbPlay").textContent = "Play";
}

function togglePlayback() {
  if (state.playing) { stopPlayback(); return; }
  const steps = currentBranchObj().trajectory.steps;
  state.previewCalFixture = false;
  if (state.stepIdx >= steps.length - 1) state.stepIdx = 0;
  state.playing = true;
  document.getElementById("pbPlay").textContent = "Pause";
  renderTrajectory();
  renderGanttsAndOpBar();
  state.timer = setInterval(() => {
    if (state.stepIdx < steps.length - 1) {
      state.stepIdx++;
      renderTrajectory();
      renderGanttsAndOpBar();
    } else {
      stopPlayback();
    }
  }, 950);
}

function renderAll() {
  renderHeaderAndReset();
  renderKPIs();
  renderTrajectory();
  renderGanttsAndOpBar();
  renderCalibrationMatrix();
  renderPublicWorkspace();
}

function loadTask(idx) {
  stopPlayback();
  state.taskIdx = idx;
  state.branch = "pass";
  state.stepIdx = currentBranchObj().trajectory.steps.length - 1;
  state.selectedCalIdx = null;
  state.previewCalFixture = false;
  state.selectedOpKey = null;
  initSimFilesForTask(currentTask());
  renderAll();
}

function wireEvents() {
  document.getElementById("taskSelect").addEventListener("change", ev => loadTask(parseInt(ev.target.value, 10)));
  document.getElementById("btnResetWs").addEventListener("click", () => {
    const task = currentTask();
    for (const f of task.public_files) state.simFiles[f.path] = f.content;
    state.simDirty = false;
    state.simRestored = true;
    const fp = Sha256.fingerprintFiles(state.simFiles);
    state.resetNote = `Reset ok (${task.public_files.length} files, ${fp === task.workspace_init_hash ? "exact bit-match" : "mismatch"})`;
    renderHeaderAndReset();
    renderPublicWorkspace();
    toast("Workspace reset to deterministic SHA-256");
  });
  document.getElementById("btnSimulateDirty").addEventListener("click", () => {
    const task = currentTask();
    const target = "disruption_notice.md";
    if (state.simFiles[target] !== undefined) {
      state.simFiles[target] += "\n<!-- simulated agent scratch note -->\n";
      state.simDirty = true;
      state.simRestored = false;
      state.resetNote = `Modified ${target} — fingerprint diverged`;
      renderHeaderAndReset();
      renderPublicWorkspace();
      toast("Simulated mutation applied; click Reset Workspace to restore");
    }
  });
  document.getElementById("btnCopyHash").addEventListener("click", () => {
    copyText(Sha256.fingerprintFiles(state.simFiles), "Workspace SHA-256 copied");
  });

  // Branch tabs
  ["pass", "fail"].forEach(br => {
    document.getElementById(br === "pass" ? "tabPass" : "tabFail").addEventListener("click", () => {
      stopPlayback();
      state.branch = br;
      state.previewCalFixture = false;
      state.stepIdx = currentBranchObj().trajectory.steps.length - 1;
      state.selectedOpKey = null;
      renderKPIs();
      renderTrajectory();
      renderGanttsAndOpBar();
    });
  });

  // Playback controls
  document.getElementById("pbFirst").addEventListener("click", () => {
    stopPlayback(); state.previewCalFixture = false; state.stepIdx = 0; renderTrajectory(); renderGanttsAndOpBar();
  });
  document.getElementById("pbPrev").addEventListener("click", () => {
    stopPlayback(); state.previewCalFixture = false; state.stepIdx = Math.max(0, state.stepIdx - 1); renderTrajectory(); renderGanttsAndOpBar();
  });
  document.getElementById("pbPlay").addEventListener("click", togglePlayback);
  document.getElementById("pbNext").addEventListener("click", () => {
    stopPlayback(); state.previewCalFixture = false;
    state.stepIdx = Math.min(currentBranchObj().trajectory.steps.length - 1, state.stepIdx + 1);
    renderTrajectory(); renderGanttsAndOpBar();
  });
  document.getElementById("pbLast").addEventListener("click", () => {
    stopPlayback(); state.previewCalFixture = false;
    state.stepIdx = currentBranchObj().trajectory.steps.length - 1;
    renderTrajectory(); renderGanttsAndOpBar();
  });

  // Gantt layer toggles
  document.querySelectorAll("#legendBar .leg-item").forEach(el => {
    el.addEventListener("click", () => {
      const layer = el.dataset.layer;
      state.layers[layer] = !state.layers[layer];
      el.classList.toggle("off", !state.layers[layer]);
      renderGanttsAndOpBar();
    });
  });
  document.getElementById("btnClearSelection").addEventListener("click", () => {
    state.selectedOpKey = null;
    renderGanttsAndOpBar();
  });
  document.getElementById("btnReturnReplay").addEventListener("click", () => {
    state.previewCalFixture = false;
    state.selectedCalIdx = null;
    state.selectedOpKey = null;
    renderCalibrationMatrix();
    renderGanttsAndOpBar();
  });
}

(function boot() {
  renderTaskSelector();
  initSwapBuilder();
  wireEvents();
  loadTask(0);
})();
</script>
</body>
</html>
"""


def build_static_studio(
    tasks_root: Path | str = REPO_ROOT / "tasks",
    out_path: Path | str = REPO_ROOT / "studio" / "static_studio.html",
    demo_outputs_dir: Path | str | None = None,
    orlib_dir: Path | str | None = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Generate the self-contained zero-CDN ``static_studio.html`` and return ``(path, payload)``."""
    payload = collect_studio_payload(
        tasks_root=tasks_root,
        demo_outputs_dir=demo_outputs_dir,
        orlib_dir=orlib_dir,
    )
    if payload["num_tasks"] == 0:
        raise RuntimeError(f"No valid tasks found under {tasks_root}")

    json_blob = _safe_json_for_script(payload)
    html_doc = HTML_TEMPLATE.replace("__STUDIO_PAYLOAD__", json_blob)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    return out, payload


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build zero-CDN ReschedBench static Studio HTML.")
    parser.add_argument("--tasks-root", default=str(REPO_ROOT / "tasks"))
    parser.add_argument("--demo-outputs", default=str(REPO_ROOT / "demo_outputs"))
    parser.add_argument("--orlib-dir", default=str(REPO_ROOT / "data" / "orlib_raw"))
    parser.add_argument("--out", default=str(REPO_ROOT / "studio" / "static_studio.html"))
    args = parser.parse_args(argv)

    out, payload = build_static_studio(
        tasks_root=args.tasks_root,
        out_path=args.out,
        demo_outputs_dir=args.demo_outputs,
        orlib_dir=args.orlib_dir,
    )
    cal_ok = sum(1 for t in payload["tasks"] if t["calibration"]["all_matched"])
    rep_ok = sum(
        1
        for t in payload["tasks"]
        if t["trajectories"]["pass"]["replay"]["replay_ok"] and t["trajectories"]["fail"]["replay"]["replay_ok"]
    )
    size_kb = round(out.stat().st_size / 1024.0, 1)
    print(
        json.dumps(
            {
                "output": str(out),
                "size_kb": size_kb,
                "num_tasks": payload["num_tasks"],
                "calibration_all_matched": f"{cal_ok}/{payload['num_tasks']}",
                "replay_verified": f"{rep_ok}/{payload['num_tasks']}",
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
