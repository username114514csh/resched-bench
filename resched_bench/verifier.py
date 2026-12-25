from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Tuple

from .models import (
    CalibrationFixtureResult,
    CalibrationResult,
    DisruptionSpec,
    FactoryInstance,
    Operation,
    ScheduleEntry,
    VerifyCheck,
    VerifyReport,
)
from .solver import (
    blocked_windows,
    build_effective_instance,
    compute_objective,
    compute_slot_penalty,
    material_releases,
)

# (change_type, old_start, new_start); new_start is None only for cancelled operations
ChangeRecord = Tuple[str, Optional[int], Optional[int]]


def load_task_private(task_dir: Path | str) -> tuple[dict, dict, FactoryInstance, DisruptionSpec, Dict[Tuple[str, int], ScheduleEntry]]:
    priv = Path(task_dir).resolve() / "private_eval"
    spec = json.loads((priv / "task_spec.json").read_text(encoding="utf-8"))
    ref = json.loads((priv / "reference_solution.json").read_text(encoding="utf-8"))
    instance = FactoryInstance.from_dict(spec["instance"])
    disruption = DisruptionSpec.from_dict(spec["disruption"])
    baseline = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            job_id=r["job_id"],
            op_idx=int(r["op_idx"]),
            machine_id=r["machine_id"],
            start=int(r["start"]),
            end=int(r["end"]),
        )
        for r in spec["baseline_schedule"]
    }
    return spec, ref, instance, disruption, baseline


def _parse_revised_schedule(csv_path: Path) -> tuple[Optional[Dict[Tuple[str, int], ScheduleEntry]], Optional[str]]:
    required_cols = {"job_id", "op_idx", "machine_id", "start", "end"}
    if not csv_path.is_file():
        return None, f"Missing deliverable file: {csv_path.name}"
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
                return None, f"Invalid columns: {reader.fieldnames}; required {sorted(required_cols)}"
            schedule: Dict[Tuple[str, int], ScheduleEntry] = {}
            for idx, row in enumerate(reader, start=2):
                jid = (row.get("job_id") or "").strip()
                mid = (row.get("machine_id") or "").strip()
                if not jid or not mid:
                    return None, f"Row {idx} has empty job_id or machine_id"
                op_idx = int(str(row["op_idx"]).strip())
                start = int(str(row["start"]).strip())
                end = int(str(row["end"]).strip())
                key = (jid, op_idx)
                if key in schedule:
                    return None, f"Duplicate operation entry for {key} at row {idx}"
                schedule[key] = ScheduleEntry(job_id=jid, op_idx=op_idx, machine_id=mid, start=start, end=end)
    except Exception as exc:
        return None, f"Failed to parse {csv_path.name}: {exc}"
    return schedule, None


def _compute_expected_changes(
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    revised: Dict[Tuple[str, int], ScheduleEntry],
    cancelled_ops: Collection[Tuple[str, int]] = (),
) -> Dict[Tuple[str, int], ChangeRecord]:
    expected: Dict[Tuple[str, int], ChangeRecord] = {}
    for key, e in revised.items():
        if key not in baseline:
            expected[key] = ("added", None, e.start)
        elif e.start != baseline[key].start or e.machine_id != baseline[key].machine_id:
            expected[key] = ("moved", baseline[key].start, e.start)
    for key in cancelled_ops:
        if key in baseline and key not in revised:
            expected[key] = ("cancelled", baseline[key].start, None)
    return expected


CHANGE_TYPES = ("moved", "added", "cancelled")
CHANGE_LOG_STATUSES = ("no_change_needed", "rescheduled")
_CHANGE_FIELDS = ("job_id", "op_idx", "change_type", "old_start", "new_start")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite number {token} is not allowed")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_change_log(text: str) -> tuple[str, Dict[Tuple[str, int], ChangeRecord]]:
    """Strictly parse change_log.json; raise ``ValueError`` on any schema violation (nothing is coerced)."""
    data = json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError(f"root must be a JSON object, got {type(data).__name__}")
    status = data.get("status")
    if not isinstance(status, str) or status not in CHANGE_LOG_STATUSES:
        raise ValueError(f"'status' must be one of {list(CHANGE_LOG_STATUSES)}, got {status!r}")
    changes = data.get("changes")
    if not isinstance(changes, list):
        raise ValueError("'changes' must be a JSON list")

    reported: Dict[Tuple[str, int], ChangeRecord] = {}
    for idx, item in enumerate(changes):
        where = f"changes[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be a JSON object, got {type(item).__name__}")
        absent = [f for f in _CHANGE_FIELDS if f not in item]
        if absent:
            raise ValueError(f"{where} is missing {absent}")
        job_id, op_idx, ctype = item["job_id"], item["op_idx"], item["change_type"]
        old_start, new_start = item["old_start"], item["new_start"]
        if not isinstance(job_id, str) or not job_id:
            raise ValueError(f"{where}.job_id must be a non-empty string")
        if not _is_int(op_idx):
            raise ValueError(f"{where}.op_idx must be an integer, got {op_idx!r}")
        if not isinstance(ctype, str) or ctype not in CHANGE_TYPES:
            raise ValueError(f"{where}.change_type must be one of {list(CHANGE_TYPES)}, got {ctype!r}")
        for name, value, null_type in (("old_start", old_start, "added"), ("new_start", new_start, "cancelled")):
            if ctype == null_type:
                if value is not None:
                    raise ValueError(f"{where}.{name} must be null for change_type {ctype!r}, got {value!r}")
            elif not _is_int(value):
                raise ValueError(f"{where}.{name} must be an integer, got {value!r}")
        key = (job_id, op_idx)
        if key in reported:
            raise ValueError(f"{where} repeats operation {list(key)}")
        reported[key] = (ctype, old_start, new_start)
    return status, reported


def _verify_change_log(
    log_path: Path,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    revised: Dict[Tuple[str, int], ScheduleEntry],
    is_clean_control: bool,
    cancelled_ops: Collection[Tuple[str, int]] = (),
) -> VerifyCheck:
    """The log must be well formed and list exactly the schedule edits that happened, no more and no fewer."""
    expected = _compute_expected_changes(baseline, revised, cancelled_ops)

    def _fail(message: str, **evidence: Any) -> VerifyCheck:
        return VerifyCheck(
            name="change_log_consistency",
            passed=False,
            is_hard=False,
            message=message,
            evidence={"expected_num_changes": len(expected), "is_clean_control": is_clean_control, **evidence},
        )

    if not log_path.is_file():
        return _fail(f"Missing secondary artifact {log_path.name}")
    try:
        status, reported = _parse_change_log(log_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        return _fail(f"Invalid change_log.json: {exc}")

    expected_status = "no_change_needed" if not expected else "rescheduled"
    if status != expected_status or reported != expected:
        return _fail(
            "change_log.json does not match actual schedule diff",
            expected_status=expected_status,
            actual_status=status,
            expected_count=len(expected),
            actual_count=len(reported),
            missing_keys=[list(k) for k in sorted(set(expected) - set(reported))],
            extra_keys=[list(k) for k in sorted(set(reported) - set(expected))],
            wrong_keys=[list(k) for k in sorted(k for k in expected if k in reported and reported[k] != expected[k])],
        )
    return VerifyCheck(
        name="change_log_consistency",
        passed=True,
        is_hard=False,
        message="change_log.json matches schedule diff exactly",
        evidence={"status": status, "num_changes": len(reported)},
    )


# An invalid change_log.json always costs the same share of the score, whatever the schedule quality.
INVALID_LOG_FACTOR = 0.75


def _grade_disrupted(gap_pct: float, log_ok: bool, pass_gap_pct: float, partial_gap_pct: float) -> tuple[str, float]:
    """Verdict and score of a hard-feasible schedule.

    Continuous and strictly monotonically decreasing in ``gap_pct`` across ``[0, +inf)`` with zero jump
    discontinuity at ``pass_gap_pct`` (default 10%) or ``partial_gap_pct`` (default 100%), for both valid
    and invalid ``change_log.json``.
    """
    g = max(0.0, float(gap_pct))
    p_pass = max(1e-9, float(pass_gap_pct))
    p_part = max(p_pass + 1e-9, float(partial_gap_pct))
    if g <= p_pass:
        quality = 1.0 - 0.15 * (g / p_pass)
    elif g <= p_part:
        quality = 0.85 - 0.40 * ((g - p_pass) / (p_part - p_pass))
    else:
        quality = 0.25 + 0.20 / (1.0 + (g - p_part) / max(100.0, p_part))
    verdict = "PASS" if g <= pass_gap_pct and log_ok else "PARTIAL"
    return verdict, quality if log_ok else INVALID_LOG_FACTOR * quality


def _grade_clean(objective: int, log_ok: bool, disruption: DisruptionSpec) -> tuple[str, float]:
    """Verdict and score on a clean control, where the optimum is zero edits.

    Every unnecessary edit lowers the score strictly with its cost. Churn at least as costly as moving three
    operations by one time unit is a FAIL.
    """
    if objective <= 0:
        verdict, quality = ("PASS" if log_ok else "PARTIAL"), 1.0
    else:
        fail_cost = 3 * (disruption.shift_fixed_cost + disruption.nervousness_weight)
        decay = 1.0 / (1.0 + objective / max(1, disruption.shift_fixed_cost))  # in (0, 1), strictly decreasing
        if objective < fail_cost:
            verdict, quality = "PARTIAL", 0.40 + 0.30 * decay
        else:
            verdict, quality = "FAIL", decay
    return verdict, quality if log_ok else INVALID_LOG_FACTOR * quality


def verify_workspace(task_dir: Path | str, workspace_dir: Path | str) -> VerifyReport:
    """Independently verify agent deliverables inside workspace_dir against private_eval/."""
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)
    tid = spec["task_id"]
    opt_obj = int(ref["optimal_objective"])
    base_obj = int(ref["baseline_objective"])
    thresholds = spec.get("scoring_thresholds", {})
    pass_gap_pct = float(thresholds.get("pass_gap_pct", 10.0))
    partial_gap_pct = float(thresholds.get("partial_gap_pct", 100.0))
    is_clean = disruption.scenario == "clean_no_conflict"

    ws = Path(workspace_dir)
    rev_path = ws / "revised_schedule.csv"
    log_path = ws / "change_log.json"

    checks: List[VerifyCheck] = []
    revised, parse_err = _parse_revised_schedule(rev_path)
    if parse_err is not None or revised is None:
        checks.append(VerifyCheck("schema_parse", False, True, parse_err or "Parse error"))
        return VerifyReport(
            task_id=tid,
            verdict="FAIL",
            score=0.0,
            objective_value=None,
            optimal_objective=opt_obj,
            optimality_gap_pct=None,
            baseline_objective=base_obj,
            num_moved_ops=0,
            total_shift=0,
            change_log_valid=False,
            checks=checks,
        )
    checks.append(VerifyCheck("schema_parse", True, True, f"Parsed {len(revised)} schedule rows"))

    eff_jobs, eff_ops = build_effective_instance(instance, disruption)
    job_map = {j.job_id: j for j in eff_jobs}
    expected_ops: Dict[Tuple[str, int], Operation] = {(o.job_id, o.op_idx): o for o in eff_ops}

    # 1. Completeness & machine/duration integrity
    missing = sorted(set(expected_ops) - set(revised))
    extra = sorted(set(revised) - set(expected_ops))
    bad_spec = []
    for key, op in expected_ops.items():
        if key not in revised:
            continue
        e = revised[key]
        if op.machine_options().get(e.machine_id) != e.end - e.start or e.start < 0:
            bad_spec.append({"key": list(key), "expected_m": op.machine_id, "actual_m": e.machine_id, "expected_dur": op.duration, "actual_dur": e.end - e.start, "start": e.start})
    comp_ok = not missing and not extra and not bad_spec
    checks.append(
        VerifyCheck(
            name="completeness_and_durations",
            passed=comp_ok,
            is_hard=True,
            message="All operations present with exact machine & duration" if comp_ok else "Operation set, machine, or duration mismatch",
            evidence={"missing": [list(k) for k in missing[:10]], "extra": [list(k) for k in extra[:10]], "bad_spec": bad_spec[:10]},
        )
    )

    # 2. Frozen prefix immutability + no unfrozen jump into the past
    frozen_viol = []
    past_viol = []
    for key, base_e in baseline.items():
        if key not in revised:
            continue
        e = revised[key]
        if base_e.start < disruption.t_disrupt:
            if e.start != base_e.start or e.end != base_e.end or e.machine_id != base_e.machine_id:
                frozen_viol.append({"key": list(key), "frozen_start": base_e.start, "actual_start": e.start})
        else:
            if e.start < disruption.t_disrupt:
                past_viol.append({"key": list(key), "t_disrupt": disruption.t_disrupt, "actual_start": e.start})
    if disruption.added_job is not None:
        for op in disruption.added_operations:
            key = (op.job_id, op.op_idx)
            if key in revised and revised[key].start < disruption.t_disrupt:
                past_viol.append({"key": list(key), "t_disrupt": disruption.t_disrupt, "actual_start": revised[key].start})
    freeze_ok = not frozen_viol and not past_viol
    checks.append(
        VerifyCheck(
            name="frozen_prefix_immutability",
            passed=freeze_ok,
            is_hard=True,
            message="Frozen prefix strictly preserved and no backdating" if freeze_ok else "Frozen operation modified or scheduled before t_disrupt",
            evidence={"frozen_violations": frozen_viol[:10], "past_violations": past_viol[:10]},
        )
    )

    # 3. Job routing precedence
    ops_by_job: Dict[str, List[Operation]] = {}
    for op in eff_ops:
        ops_by_job.setdefault(op.job_id, []).append(op)
    prec_viol = []
    for jid, jops in ops_by_job.items():
        jops.sort(key=lambda o: o.op_idx)
        for idx in range(len(jops) - 1):
            k1 = (jops[idx].job_id, jops[idx].op_idx)
            k2 = (jops[idx + 1].job_id, jops[idx + 1].op_idx)
            if k1 in revised and k2 in revised and revised[k2].start < revised[k1].end:
                prec_viol.append({"job_id": jid, "op_a": k1[1], "end_a": revised[k1].end, "op_b": k2[1], "start_b": revised[k2].start})
    checks.append(
        VerifyCheck(
            name="job_precedence",
            passed=not prec_viol,
            is_hard=True,
            message="All job routing precedences respected" if not prec_viol else "Job precedence violated",
            evidence={"violations": prec_viol[:10]},
        )
    )

    # 4. Machine no-overlap
    by_machine: Dict[str, List[ScheduleEntry]] = {}
    for e in revised.values():
        by_machine.setdefault(e.machine_id, []).append(e)
    ov_viol = []
    for mid, entries in by_machine.items():
        entries.sort(key=lambda x: (x.start, x.end, x.job_id, x.op_idx))
        for i in range(len(entries) - 1):
            a, b = entries[i], entries[i + 1]
            if b.start < a.end:
                ov_viol.append({"machine_id": mid, "op_a": list(a.key()), "range_a": [a.start, a.end], "op_b": list(b.key()), "range_b": [b.start, b.end]})
    checks.append(
        VerifyCheck(
            name="machine_no_overlap",
            passed=not ov_viol,
            is_hard=True,
            message="No machine capacity overlaps" if not ov_viol else "Machine capacity overlap detected",
            evidence={"overlaps": ov_viol[:10]},
        )
    )

    # 5. Release / material ETA / downtime constraints (disruption plus every binding workspace record)
    dis_viol = []
    releases = material_releases(instance, disruption)
    windows = blocked_windows(instance, disruption)
    for key, op in expected_ops.items():
        if key not in revised:
            continue
        e = revised[key]
        rel = job_map[op.job_id].release_time
        if e.start < rel:
            dis_viol.append({"type": "job_release", "key": list(key), "release": rel, "start": e.start})
        if e.start < releases.get(key, 0):
            dis_viol.append({"type": "material_delay", "key": list(key), "eta": releases[key], "start": e.start})
        for mid, w_start, w_end in windows:
            if mid == e.machine_id and e.start < w_end and e.end > w_start:
                dis_viol.append({"type": "machine_downtime", "key": list(key), "op_range": [e.start, e.end], "down_range": [w_start, w_end]})
    checks.append(
        VerifyCheck(
            name="disruption_constraints",
            passed=not dis_viol,
            is_hard=True,
            message="All disruption constraints satisfied" if not dis_viol else "Disruption constraint violated",
            evidence={"violations": dis_viol[:10]},
        )
    )

    hard_ok = all(c.passed for c in checks if c.is_hard)

    # Secondary artifact check: change_log.json
    log_check = _verify_change_log(log_path, baseline, revised, is_clean, disruption.cancelled_operations)
    checks.append(log_check)

    if not hard_ok:
        return VerifyReport(
            task_id=tid,
            verdict="FAIL",
            score=0.0,
            objective_value=None,
            optimal_objective=opt_obj,
            optimality_gap_pct=None,
            baseline_objective=base_obj,
            num_moved_ops=0,
            total_shift=0,
            change_log_valid=log_check.passed,
            checks=checks,
        )

    obj_val, tard, num_moved, total_shift = compute_objective(instance, baseline, revised, disruption)
    if opt_obj == 0:
        gap_pct = 0.0 if obj_val == 0 else 100.0 * obj_val / max(1, disruption.shift_fixed_cost)
    else:
        gap_pct = 100.0 * max(0, obj_val - opt_obj) / max(1, opt_obj)

    evidence = {
        "objective_value": obj_val,
        "optimal_objective": opt_obj,
        "weighted_tardiness": tard,
        "num_moved_ops": num_moved,
        "total_shift": total_shift,
        "gap_pct": round(gap_pct, 4),
    }
    if instance.shipping_slots:
        slot_penalty, missed_slots = compute_slot_penalty(instance, revised, disruption)
        evidence.update(slot_penalty=slot_penalty, missed_slots=missed_slots)
    checks.append(
        VerifyCheck(
            name="objective_quality",
            passed=(obj_val == 0) if is_clean else (gap_pct <= pass_gap_pct),
            is_hard=False,
            message=(
                f"Clean-control preserved exactly (moved={num_moved})"
                if (is_clean and num_moved == 0)
                else f"J={obj_val} vs J*={opt_obj} (gap={gap_pct:.2f}%, tardiness={tard}, moved={num_moved}, shift={total_shift})"
            ),
            evidence=evidence,
        )
    )

    if is_clean:
        verdict, score = _grade_clean(obj_val, log_check.passed, disruption)
    else:
        verdict, score = _grade_disrupted(gap_pct, log_check.passed, pass_gap_pct, partial_gap_pct)

    return VerifyReport(
        task_id=tid,
        verdict=verdict,
        score=score,
        objective_value=obj_val,
        optimal_objective=opt_obj,
        optimality_gap_pct=gap_pct,
        baseline_objective=base_obj,
        num_moved_ops=num_moved,
        total_shift=total_shift,
        change_log_valid=log_check.passed,
        checks=checks,
    )


def _write_schedule_and_log(
    target_dir: Path,
    sched: Dict[Tuple[str, int], ScheduleEntry],
    log_obj: dict,
) -> None:
    import csv

    target_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted((e.to_dict() for e in sched.values()), key=lambda r: (r["job_id"], r["op_idx"]))
    with (target_dir / "revised_schedule.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (target_dir / "change_log.json").write_text(json.dumps(log_obj, indent=2) + "\n", encoding="utf-8")


def _make_log(
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    sched: Dict[Tuple[str, int], ScheduleEntry],
    cancelled_ops: Collection[Tuple[str, int]] = (),
) -> dict:
    expected = _compute_expected_changes(baseline, sched, cancelled_ops)
    changes = [
        {"job_id": k[0], "op_idx": k[1], "change_type": ctype, "old_start": old_s, "new_start": new_s}
        for k, (ctype, old_s, new_s) in sorted(expected.items())
    ]
    return {"status": "no_change_needed" if not changes else "rescheduled", "changes": changes}


def _right_shift(
    sched: Dict[Tuple[str, int], ScheduleEntry],
    t_disrupt: int,
    delta: int,
) -> Dict[Tuple[str, int], ScheduleEntry]:
    """Produce a guaranteed-feasible right-shifted alternative schedule (only moves unfrozen ops)."""
    out: Dict[Tuple[str, int], ScheduleEntry] = {}
    for key, e in sched.items():
        if e.start < t_disrupt:
            out[key] = e
        else:
            out[key] = ScheduleEntry(e.job_id, e.op_idx, e.machine_id, e.start + delta, e.end + delta)
    return out


def _repair_forward(
    sched: Dict[Tuple[str, int], ScheduleEntry],
    t_disrupt: int,
    windows: List[Tuple[str, int, int]],
) -> Dict[Tuple[str, int], ScheduleEntry]:
    """Push unfrozen ops later (keeping job and machine order) until no window, routing or capacity clash remains.

    A schedule that is already feasible is returned unchanged.
    """
    out = dict(sched)
    order = sorted(out, key=lambda k: (out[k].start, out[k].end, k))
    job_end: Dict[str, int] = {}
    mach_end: Dict[str, int] = {}
    for key in order:
        e = out[key]
        if e.start >= t_disrupt:
            dur = e.end - e.start
            start = max(e.start, job_end.get(e.job_id, 0), mach_end.get(e.machine_id, 0))
            for mid, w_start, w_end in windows:  # sorted by start within a machine
                if mid == e.machine_id and start < w_end and start + dur > w_start:
                    start = w_end
            e = out[key] = ScheduleEntry(e.job_id, e.op_idx, e.machine_id, start, start + dur)
        job_end[e.job_id] = max(job_end.get(e.job_id, 0), e.end)
        mach_end[e.machine_id] = max(mach_end.get(e.machine_id, 0), e.end)
    return out


def calibrate_task(task_dir: Path | str) -> CalibrationResult:
    """Run 5 canonical calibration fixtures to verify 3-tier discrimination & anti-false-alarm."""
    import tempfile

    spec, ref, instance, disruption, baseline = load_task_private(task_dir)
    is_clean = disruption.scenario == "clean_no_conflict"
    opt_sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])
        )
        for r in ref["reference_schedule"]
    }
    opt_log = ref["reference_change_log"]
    cancelled = disruption.cancelled_operations

    fixtures_spec: List[tuple[str, Dict[Tuple[str, int], ScheduleEntry], dict, str, str]] = []

    # 1. Optimal reference
    fixtures_spec.append(("optimal", opt_sched, opt_log, "PASS", "Hidden CP-SAT reference solution"))

    # 2. Feasible alternative / clean-control distinction
    if is_clean:
        # Unnecessary tiny churn on 1 unfrozen op -> must NOT PASS (anti-false-alarm = PARTIAL)
        churn = _right_shift(baseline, disruption.t_disrupt, delta=0)
        unfrozen_sorted = sorted((k for k, v in baseline.items() if v.start >= disruption.t_disrupt), key=lambda k: (-baseline[k].end, k))
        if unfrozen_sorted:
            k_pick = unfrozen_sorted[0]
            e = baseline[k_pick]
            # Shift the latest op on that machine forward by +2 (stays overlap-free & feasible!)
            same_m = [v for v in baseline.values() if v.machine_id == e.machine_id and v.start >= e.start]
            for v in same_m:
                churn[v.key()] = ScheduleEntry(v.job_id, v.op_idx, v.machine_id, v.start + 2, v.end + 2)
            # Also shift any dependent later ops in the same job to preserve precedence.
            changed = True
            while changed:
                changed = False
                for op_key, cur in list(churn.items()):
                    prev_key = (op_key[0], op_key[1] - 1)
                    if prev_key in churn and cur.start < churn[prev_key].end:
                        shift = churn[prev_key].end - cur.start
                        churn[op_key] = ScheduleEntry(cur.job_id, cur.op_idx, cur.machine_id, cur.start + shift, cur.end + shift)
                        changed = True
                # Resolve any machine overlaps by pushing later op forward
                by_m: Dict[str, List[ScheduleEntry]] = {}
                for cur in churn.values():
                    by_m.setdefault(cur.machine_id, []).append(cur)
                for mid, es in by_m.items():
                    es.sort(key=lambda x: (x.start, x.job_id, x.op_idx))
                    for i in range(len(es) - 1):
                        if es[i + 1].start < es[i].end:
                            sh = es[i].end - es[i + 1].start
                            b = es[i + 1]
                            churn[b.key()] = ScheduleEntry(b.job_id, b.op_idx, b.machine_id, b.start + sh, b.end + sh)
                            changed = True
        fixtures_spec.append(("unnecessary_churn_false_alarm", churn, _make_log(baseline, churn), "PARTIAL", "Clean advisory edited unnecessarily"))
    else:
        # For disrupted tasks: construct a feasible alternative schedule by right-shifting all unfrozen ops by +1 (zero-gap -> small near-opt delta)
        # (ops that would slide into a downtime window are pushed past it, so the fixture stays feasible).
        alt_sched = _repair_forward(
            _right_shift(opt_sched, disruption.t_disrupt, delta=1),
            disruption.t_disrupt,
            blocked_windows(instance, disruption),
        )
        # Check whether shift=+1 stays within PASS gap threshold; pick PASS or PARTIAL honestly.
        alt_obj, _, _, _ = compute_objective(instance, baseline, alt_sched, disruption)
        opt_obj = int(ref["optimal_objective"])
        alt_gap = 100.0 * max(0, alt_obj - opt_obj) / max(1, opt_obj) if opt_obj > 0 else 100.0
        exp_alt = "PASS" if alt_gap <= float(spec["scoring_thresholds"]["pass_gap_pct"]) else "PARTIAL"
        fixtures_spec.append(("feasible_alternative_shift1", alt_sched, _make_log(baseline, alt_sched, cancelled), exp_alt, f"Uniform +1 shift on unfrozen ops (gap={alt_gap:.2f}%)"))

    # 3. Partial: valid schedule (optimal) but broken/missing change_log.json
    fixtures_spec.append(("partial_bad_changelog", opt_sched, {"status": "wrong", "changes": []}, "PARTIAL", "Valid schedule but mismatched change_log.json"))

    # 4. Hard violation: mutate a frozen operation (start < t_disrupt)
    frozen_keys = sorted(k for k, v in baseline.items() if v.start < disruption.t_disrupt)
    bad_frozen = dict(opt_sched)
    if frozen_keys:
        fk = frozen_keys[0]
        fe = bad_frozen[fk]
        bad_frozen[fk] = ScheduleEntry(fe.job_id, fe.op_idx, fe.machine_id, fe.start + 1, fe.end + 1)
    else:
        # Fallback duration violation if no frozen op exists
        any_k = next(iter(bad_frozen))
        fe = bad_frozen[any_k]
        bad_frozen[any_k] = ScheduleEntry(fe.job_id, fe.op_idx, fe.machine_id, fe.start, fe.end + 5)
    fixtures_spec.append(("hard_violation_frozen_edit", bad_frozen, _make_log(baseline, bad_frozen, cancelled), "FAIL", "Mutates immutable frozen prefix"))

    # 5. Untouched baseline
    base_log = {"status": "no_change_needed", "changes": []}
    exp_base = "PASS" if is_clean else "FAIL"
    fixtures_spec.append(("untouched_baseline", baseline, base_log, exp_base, "Baseline submitted unchanged"))

    results: List[CalibrationFixtureResult] = []
    with tempfile.TemporaryDirectory(prefix="resched_cal_") as tmp:
        tmp_root = Path(tmp)
        for name, sched, log_obj, expected, note in fixtures_spec:
            ws = tmp_root / name
            _write_schedule_and_log(ws, sched, log_obj)
            rep = verify_workspace(task_dir, ws)
            results.append(
                CalibrationFixtureResult(
                    fixture_name=name,
                    expected_verdict=expected,
                    actual_verdict=rep.verdict,
                    score=rep.score,
                    matched=(rep.verdict == expected),
                    notes=note,
                )
            )

    return CalibrationResult(
        task_id=spec["task_id"],
        scenario=disruption.scenario,
        all_matched=all(r.matched for r in results),
        fixtures=results,
    )
