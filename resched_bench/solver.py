from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None  # Verifier-only mode; CP-SAT solving requires ortools

from .models import (
    MAINT_BINDING_STATUS,
    DisruptionSpec,
    FactoryInstance,
    Job,
    Operation,
    ScheduleEntry,
    ShippingSlot,
)


def build_effective_instance(
    instance: FactoryInstance,
    disruption: DisruptionSpec,
) -> tuple[List[Job], List[Operation]]:
    """Apply disruption-added rush jobs, tightened LC due dates and order cancellations.

    A cancelled order loses its unstarted operations; already started ones stay as frozen history, but the
    order no longer accrues tardiness or vessel penalties (see ``active_job_ids``).
    """
    jobs: List[Job] = []
    cancelled_ops = set(disruption.cancelled_operations)
    for j in instance.jobs:
        new_due = disruption.tightened_due_dates.get(j.job_id, j.due_date)
        jobs.append(
            Job(
                job_id=j.job_id,
                order_code=j.order_code,
                customer_region=j.customer_region,
                release_time=j.release_time,
                due_date=new_due,
                tardiness_weight=j.tardiness_weight,
                is_rush=j.is_rush,
                shipping_slot_id=j.shipping_slot_id,
            )
        )
    ops: List[Operation] = [o for o in instance.operations if (o.job_id, o.op_idx) not in cancelled_ops]

    if disruption.added_job is not None:
        jobs.append(disruption.added_job)
        ops.extend(disruption.added_operations)

    return jobs, ops


def active_job_ids(jobs: List[Job], disruption: DisruptionSpec) -> set[str]:
    return {j.job_id for j in jobs} - set(disruption.cancelled_job_ids)


def blocked_windows(instance: FactoryInstance, disruption: DisruptionSpec) -> List[Tuple[str, int, int]]:
    """All binding machine-unavailable windows as sorted ``(machine_id, start, end)`` (exclusive end)."""
    out = set()
    if disruption.machine_id and disruption.t_down_start is not None and disruption.t_down_end is not None:
        out.add((disruption.machine_id, disruption.t_down_start, disruption.t_down_end))
    for m in instance.maintenance_log:
        if m.status == MAINT_BINDING_STATUS:
            out.add((m.machine_id, m.window_start, m.window_end))
    return sorted(w for w in out if w[2] > w[1])


def material_releases(instance: FactoryInstance, disruption: DisruptionSpec) -> Dict[Tuple[str, int], int]:
    """Earliest material-feasible start per operation; a disruption ETA overrides the original lot ETA."""
    out: Dict[Tuple[str, int], int] = {}
    for lot in instance.inventory_lots:
        key = (lot.job_id, lot.op_idx)
        out[key] = max(out.get(key, 0), lot.eta_time)
    if disruption.affected_job_id is not None and disruption.new_release_time is not None:
        out[(disruption.affected_job_id, int(disruption.affected_op_idx or 0))] = disruption.new_release_time
    return out


def effective_slots(instance: FactoryInstance, disruption: DisruptionSpec) -> Dict[str, ShippingSlot]:
    """Vessel slots with any revised cut-off applied."""
    return {
        s.slot_id: ShippingSlot(
            s.slot_id,
            s.vessel_name,
            s.destination_region,
            disruption.revised_slot_cutoffs.get(s.slot_id, s.cutoff_time),
            s.missed_cutoff_penalty,
        )
        for s in instance.shipping_slots
    }


def compute_slot_penalty(
    instance: FactoryInstance,
    schedule: Dict[Tuple[str, int], ScheduleEntry],
    disruption: DisruptionSpec,
) -> tuple[int, List[Dict[str, Any]]]:
    """Step penalty: each active job completing strictly after its vessel cut-off pays the flat slot fee."""
    slots = effective_slots(instance, disruption)
    if not slots:
        return 0, []
    jobs, ops = build_effective_instance(instance, disruption)
    active = active_job_ids(jobs, disruption)
    last: Dict[str, int] = {}
    for op in ops:
        last[op.job_id] = max(last.get(op.job_id, -1), op.op_idx)
    total, missed = 0, []
    for j in jobs:
        slot = slots.get(j.shipping_slot_id or "")
        if slot is None or j.job_id not in active:
            continue
        comp = schedule[(j.job_id, last[j.job_id])].end
        if comp > slot.cutoff_time:
            total += slot.missed_cutoff_penalty
            missed.append(
                {
                    "job_id": j.job_id,
                    "slot_id": slot.slot_id,
                    "completion": comp,
                    "cutoff_time": slot.cutoff_time,
                    "penalty": slot.missed_cutoff_penalty,
                }
            )
    return total, missed


def _horizon(jobs: List[Job], ops: List[Operation], disruption: DisruptionSpec | None = None) -> int:
    total_dur = sum(o.duration for o in ops)
    max_rel = max((j.release_time for j in jobs), default=0)
    extra = 0
    if disruption is not None:
        if disruption.t_down_end is not None:
            extra = max(extra, disruption.t_down_end)
        if disruption.new_release_time is not None:
            extra = max(extra, disruption.new_release_time)
    return max(100, total_dur + max_rel + extra + 50)


def _add_operation(
    model: cp_model.CpModel,
    op: Operation,
    start: Any,
    end: Any,
    machine_intervals: Dict[str, List[cp_model.IntervalVar]],
) -> Dict[str, Any]:
    """Post the interval(s) of one unfrozen operation; returns machine -> presence literal for flexible ops."""
    tag = f"{op.job_id}_{op.op_idx}"
    options = op.machine_options()
    if len(options) == 1:
        ((mid, dur),) = options.items()
        machine_intervals.setdefault(mid, []).append(model.NewIntervalVar(start, dur, end, f"iv_{tag}"))
        return {}
    lits: Dict[str, Any] = {}
    for mid, dur in options.items():
        lit = model.NewBoolVar(f"on_{tag}_{mid}")
        iv = model.NewOptionalIntervalVar(start, dur, end, lit, f"iv_{tag}_{mid}")
        machine_intervals.setdefault(mid, []).append(iv)
        lits[mid] = lit
    model.AddExactlyOne(lits.values())
    return lits


def _chosen_machine(solver: cp_model.CpSolver, op: Operation, lits: Dict[str, Any]) -> str:
    for mid, lit in lits.items():
        if solver.BooleanValue(lit):
            return mid
    return next(iter(op.machine_options()))


def solve_baseline(
    instance: FactoryInstance,
    time_limit_s: float = 10.0,
    seed: int = 42,
    deterministic_time: Optional[float] = None,
) -> tuple[Dict[Tuple[str, int], ScheduleEntry], int, str, float]:
    """Solve baseline (F)JSP minimizing makespan (with tiny start-time tie break).

    With ``deterministic_time`` set (v0.3 packs) the solve runs in two phases: makespan first, then earliest
    starts at that makespan. Each phase is capped by CP-SAT's machine-independent work counter, so a run that
    stops early still returns the same schedule on every machine; ``time_limit_s`` stays as a wall-clock
    safety net. The returned status then refers to the makespan phase.
    """
    t0 = time.perf_counter()
    model = cp_model.CpModel()
    hor = _horizon(instance.jobs, instance.operations)

    starts: Dict[Tuple[str, int], cp_model.IntVar] = {}
    ends: Dict[Tuple[str, int], cp_model.IntVar] = {}
    choice: Dict[Tuple[str, int], Dict[str, Any]] = {}
    machine_intervals: Dict[str, List[cp_model.IntervalVar]] = {m: [] for m in instance.machines}
    job_map = instance.job_map()
    ops_by_job = instance.ops_by_job()

    for jid, jops in ops_by_job.items():
        rel = job_map[jid].release_time
        for op in jops:
            key = (op.job_id, op.op_idx)
            s = model.NewIntVar(rel, hor, f"s_{op.job_id}_{op.op_idx}")
            e = model.NewIntVar(rel, hor, f"e_{op.job_id}_{op.op_idx}")
            starts[key] = s
            ends[key] = e
            choice[key] = _add_operation(model, op, s, e, machine_intervals)
        for idx in range(len(jops) - 1):
            k_cur = (jops[idx].job_id, jops[idx].op_idx)
            k_nxt = (jops[idx + 1].job_id, jops[idx + 1].op_idx)
            model.Add(starts[k_nxt] >= ends[k_cur])

    for mid, ivs in machine_intervals.items():
        if ivs:
            model.AddNoOverlap(ivs)

    makespan = model.NewIntVar(0, hor, "makespan")
    model.AddMaxEquality(
        makespan,
        [ends[(jid, jops[-1].op_idx)] for jid, jops in ops_by_job.items()],
    )
    sum_starts = sum(starts.values())
    if deterministic_time is None:
        # Deterministic small tie-break favoring earlier starts (left-shifted)
        model.Minimize(makespan * 1000 + sum_starts)
    else:
        model.Minimize(makespan)

    def _run() -> tuple[cp_model.CpSolver, Any]:
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = time_limit_s
        if deterministic_time is not None:
            sv.parameters.max_deterministic_time = deterministic_time
        sv.parameters.num_search_workers = 1
        sv.parameters.random_seed = seed
        return sv, sv.Solve(model)

    solver, status = _run()
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Baseline solve failed for {instance.factory_id}: {status_name}")
    if deterministic_time is not None:
        model.Add(makespan <= int(solver.Value(makespan)))
        for var in starts.values():
            model.AddHint(var, solver.Value(var))
        model.Minimize(sum_starts)
        polished, polish_status = _run()
        if polish_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            solver = polished
    wall = time.perf_counter() - t0

    schedule: Dict[Tuple[str, int], ScheduleEntry] = {}
    for op in instance.operations:
        key = (op.job_id, op.op_idx)
        schedule[key] = ScheduleEntry(
            job_id=op.job_id,
            op_idx=op.op_idx,
            machine_id=_chosen_machine(solver, op, choice[key]),
            start=int(solver.Value(starts[key])),
            end=int(solver.Value(ends[key])),
        )
    return schedule, int(solver.Value(makespan)), status_name, wall


def compute_objective(
    instance: FactoryInstance,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    schedule: Dict[Tuple[str, int], ScheduleEntry],
    disruption: DisruptionSpec,
) -> tuple[int, int, int, int]:
    """Return (objective_J, weighted_tardiness, num_moved_ops, total_shift) using exact integer math.

    ``objective_J`` also contains the vessel step penalty when the instance has shipping slots (0 otherwise).
    """
    jobs, ops = build_effective_instance(instance, disruption)
    job_map = {j.job_id: j for j in jobs}
    ops_by_job: Dict[str, List[Operation]] = {}
    for op in ops:
        ops_by_job.setdefault(op.job_id, []).append(op)

    active = active_job_ids(jobs, disruption)
    weighted_tardiness = 0
    for jid, jops in ops_by_job.items():
        if jid not in active:
            continue
        last_op = max(jops, key=lambda o: o.op_idx)
        comp = schedule[(jid, last_op.op_idx)].end
        tard = max(0, comp - job_map[jid].due_date)
        weighted_tardiness += job_map[jid].tardiness_weight * tard

    num_moved = 0
    total_shift = 0
    for key, base_entry in baseline.items():
        if key not in schedule:
            continue
        delta = abs(schedule[key].start - base_entry.start)
        if delta > 0 or schedule[key].machine_id != base_entry.machine_id:
            num_moved += 1
            total_shift += delta

    nervousness = (
        disruption.nervousness_weight * total_shift
        + disruption.shift_fixed_cost * num_moved
    )
    slot_penalty, _ = compute_slot_penalty(instance, schedule, disruption)
    return weighted_tardiness + nervousness + slot_penalty, weighted_tardiness, num_moved, total_shift


def solve_reschedule(
    instance: FactoryInstance,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    disruption: DisruptionSpec,
    time_limit_s: float = 15.0,
    seed: int = 42,
    deterministic_time: Optional[float] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[Tuple[str, int], ScheduleEntry], int, str, float]:
    """Hidden evaluator-only CP-SAT solver for optimal disruption rescheduling.

    ``deterministic_time``: see ``solve_baseline``. ``stats``, when given, is filled with the CP-SAT
    objective, proven lower bound and gap so callers can report non-optimal solves honestly.
    """
    t0 = time.perf_counter()
    jobs, ops = build_effective_instance(instance, disruption)
    job_map = {j.job_id: j for j in jobs}
    active = active_job_ids(jobs, disruption)
    windows = blocked_windows(instance, disruption)
    releases = material_releases(instance, disruption)
    slots = effective_slots(instance, disruption)
    coupled = bool(slots or instance.inventory_lots or instance.maintenance_log)
    ops_by_job: Dict[str, List[Operation]] = {}
    for op in ops:
        ops_by_job.setdefault(op.job_id, []).append(op)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda o: o.op_idx)

    model = cp_model.CpModel()
    hor = _horizon(jobs, ops, disruption)
    hor += sum(e - s for _, s, e in windows) + max([e for _, _, e in windows] + list(releases.values()), default=0) if coupled else 0

    starts: Dict[Tuple[str, int], cp_model.IntVar] = {}
    ends: Dict[Tuple[str, int], cp_model.IntVar] = {}
    choice: Dict[Tuple[str, int], Dict[str, Any]] = {}
    fixed_machine: Dict[Tuple[str, int], str] = {}
    machine_intervals: Dict[str, List[cp_model.IntervalVar]] = {m: [] for m in instance.machines}

    # Block every binding machine-unavailable window (breakdown, confirmed maintenance, clean advisory)
    for idx, (mid, w_start, w_end) in enumerate(windows):
        machine_intervals.setdefault(mid, []).append(
            model.NewFixedSizeIntervalVar(w_start, w_end - w_start, f"downtime_{mid}_{idx}")
        )

    for jid, jops in ops_by_job.items():
        job = job_map[jid]
        for op in jops:
            key = (op.job_id, op.op_idx)
            if key in baseline and baseline[key].start < disruption.t_disrupt:
                # Frozen prefix: strictly immutable (start, end and machine)
                base = baseline[key]
                s = model.NewConstant(base.start)
                e = model.NewConstant(base.end)
                iv = model.NewIntervalVar(s, base.end - base.start, e, f"iv_{op.job_id}_{op.op_idx}")
                machine_intervals.setdefault(base.machine_id, []).append(iv)
                fixed_machine[key] = base.machine_id
            else:
                # Unfrozen and newly added operations cannot start before t_disrupt, job release or material ETA
                lb = max(0, job.release_time, disruption.t_disrupt, releases.get(key, 0))
                s = model.NewIntVar(lb, hor, f"s_{op.job_id}_{op.op_idx}")
                e = model.NewIntVar(lb, hor, f"e_{op.job_id}_{op.op_idx}")
                choice[key] = _add_operation(model, op, s, e, machine_intervals)
                if coupled and key in baseline:
                    model.AddHint(s, baseline[key].start)
            starts[key] = s
            ends[key] = e

        for idx in range(len(jops) - 1):
            k_cur = (jops[idx].job_id, jops[idx].op_idx)
            k_nxt = (jops[idx + 1].job_id, jops[idx + 1].op_idx)
            model.Add(starts[k_nxt] >= ends[k_cur])

    for mid, ivs in machine_intervals.items():
        if ivs:
            model.AddNoOverlap(ivs)

    obj_terms = []
    # Weighted tardiness + vessel cut-off step penalty
    for jid, jops in ops_by_job.items():
        if jid not in active:
            continue
        job = job_map[jid]
        last_key = (jid, jops[-1].op_idx)
        tard = model.NewIntVar(0, hor, f"tard_{jid}")
        model.Add(tard >= ends[last_key] - job.due_date)
        obj_terms.append(job.tardiness_weight * tard)
        slot = slots.get(job.shipping_slot_id or "")
        if slot is not None and slot.missed_cutoff_penalty:
            missed = model.NewBoolVar(f"missed_{jid}")
            model.Add(ends[last_key] <= slot.cutoff_time).OnlyEnforceIf(missed.Not())
            model.Add(ends[last_key] >= slot.cutoff_time + 1).OnlyEnforceIf(missed)
            obj_terms.append(slot.missed_cutoff_penalty * missed)

    # Nervousness (delta + fixed cost for moving any baseline operation)
    for key, base_entry in baseline.items():
        if base_entry.start < disruption.t_disrupt or key not in starts:
            continue
        diff = model.NewIntVar(-hor, hor, f"diff_{key[0]}_{key[1]}")
        model.Add(diff == starts[key] - base_entry.start)
        abs_diff = model.NewIntVar(0, hor, f"abs_{key[0]}_{key[1]}")
        model.AddAbsEquality(abs_diff, diff)
        moved = model.NewBoolVar(f"moved_{key[0]}_{key[1]}")
        stay = choice[key].get(base_entry.machine_id)
        if stay is None:
            model.Add(abs_diff >= 1).OnlyEnforceIf(moved)
        else:
            model.AddImplication(moved.Not(), stay)  # a machine change alone also counts as a move
        model.Add(abs_diff == 0).OnlyEnforceIf(moved.Not())
        obj_terms.append(disruption.nervousness_weight * abs_diff)
        obj_terms.append(disruption.shift_fixed_cost * moved)

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    if deterministic_time is not None:
        solver.parameters.max_deterministic_time = deterministic_time
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    wall = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Reschedule solve failed ({disruption.scenario}): {status_name}")

    schedule: Dict[Tuple[str, int], ScheduleEntry] = {}
    for op in ops:
        key = (op.job_id, op.op_idx)
        schedule[key] = ScheduleEntry(
            job_id=op.job_id,
            op_idx=op.op_idx,
            machine_id=fixed_machine[key] if key in fixed_machine else _chosen_machine(solver, op, choice[key]),
            start=int(solver.Value(starts[key])),
            end=int(solver.Value(ends[key])),
        )
    obj_val, _, _, _ = compute_objective(instance, baseline, schedule, disruption)
    cp_obj = int(round(solver.ObjectiveValue()))
    if status == cp_model.OPTIMAL and cp_obj != obj_val:
        raise RuntimeError(f"Objective mismatch: CP-SAT {cp_obj} != recomputed {obj_val}")
    if stats is not None:
        bound = int(round(solver.BestObjectiveBound()))
        stats.update(
            cp_sat_objective=cp_obj,
            best_bound=bound,
            proven_gap_pct=round(100.0 * max(0, obj_val - bound) / max(1, obj_val), 4),
        )
    return schedule, obj_val, status_name, wall
