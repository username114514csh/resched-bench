"""Two-query material dispatch for fixed-routing Train JSPs.

Only a frozen Workspace and an optional check_dispatch callback reach the
planner. The evaluator owns the late lots, active world and optimal costs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from random import Random
from typing import Callable

from ortools.sat.python import cp_model

from .generator import _assign_export_due_dates
from .models import DisruptionSpec, FactoryInstance, InventoryLot, Job, ScheduleEntry
from .orlib_parser import parse_orlib_instance
from .solver import compute_objective, solve_baseline, solve_reschedule

Key = tuple[str, int]
Schedule = dict[Key, ScheduleEntry]
Dispatch = Callable[[Schedule], dict]
DEV_FACTORIES = ("abz5", "ft06", "la01", "la02", "la03", "la04")
WORLDS = ("00", "01", "10", "11")
CHECK_LIMIT = 2
SOLVE_SECONDS = 10.0
SOLVE_DET_TIME = 2.0
SOLVE_SEED = 42


@dataclass(frozen=True)
class Workspace:
    """Each baseline row also specifies the fixed machine and processing time."""

    jobs: tuple[Job, ...]
    baseline: tuple[ScheduleEntry, ...]
    t_disrupt: int
    nervousness_weight: int
    shift_fixed_cost: int


@dataclass(frozen=True)
class Case:
    """Evaluator-only data. Each bit activates one independent release bound."""

    instance: FactoryInstance
    baseline: Schedule
    disruption: DisruptionSpec
    late_lots: tuple[InventoryLot, ...]

    def observe(self) -> Workspace:
        d = self.disruption
        return Workspace(tuple(self.instance.jobs), tuple(self.baseline.values()),
                         d.t_disrupt, d.nervousness_weight, d.shift_fixed_cost)

    def lots(self, world: str) -> list[InventoryLot]:
        if world not in WORLDS:
            raise ValueError("Expected a two-bit world")
        return [lot for bit, lot in zip(world, self.late_lots, strict=True) if bit == "1"]

    def releases(self, world: str) -> dict[Key, int]:
        return {(lot.job_id, lot.op_idx): lot.eta_time for lot in self.lots(world)}


def make_case(factory: str, rng: Random) -> Case:
    """Fixed selection rule, independent of solver scores or agent results."""
    if factory not in DEV_FACTORIES:
        raise ValueError("Factory outside the six-instance Train dev set")
    path = Path(__file__).resolve().parents[1] / "data" / "orlib_raw" / factory
    raw = parse_orlib_instance(path)
    baseline, span, _, _ = solve_baseline(raw, deterministic_time=0.2, seed=SOLVE_SEED)
    instance = _assign_export_due_dates(raw, baseline)
    disruption = DisruptionSpec("material_delay", t_disrupt=3 * span // 10)

    # Nonterminal operations near 60% of the horizon on distinct jobs and machines.
    candidates = sorted(
        (e for e in baseline.values()
         if e.start >= disruption.t_disrupt and (e.job_id, e.op_idx + 1) in baseline),
        key=lambda e: (abs(5 * e.start - 3 * span), e.key()),
    )
    first = candidates[0]
    second = next(e for e in candidates
                  if e.job_id != first.job_id and e.machine_id != first.machine_id)
    lots = tuple(
        InventoryLot(f"lot-{i}", e.job_id, e.op_idx, "component",
                     e.start + rng.randint(15 * span // 100, 25 * span // 100), "DELAYED")
        for i, e in enumerate((first, second), start=1)
    )
    return Case(instance, baseline, disruption, lots)


def frozen_prefix_violations(view: Workspace, schedule: Schedule) -> int:
    """Count modified/missing frozen rows and unfrozen operations moved into the past."""
    count = 0
    for base in view.baseline:
        row = schedule.get(base.key())
        if base.start < view.t_disrupt:
            count += row != base
        elif row is not None and type(row.start) is int and row.start < view.t_disrupt:
            count += 1
    return count


def _first_conflict(
    view: Workspace, schedule: Schedule, releases: dict[Key, int]
) -> tuple[Key, int | None] | None:
    """Report the first error in dispatch order (start, job, operation).

    The reported bound is the exact release or the earliest start after
    committed predecessors. Missing or unreadable rows are checked in their
    baseline position. An extraneous operation has no legal start.
    """
    baseline = {e.key(): e for e in view.baseline}
    extra = schedule.keys() - baseline.keys()
    if extra:
        return min(extra), None
    rows = {}
    malformed = set()
    for k, base in baseline.items():
        row = schedule.get(k)
        if (row is None or row.key() != k or type(row.start) is not int
                or type(row.end) is not int):
            malformed.add(k)
            row = base
        if row.machine_id != base.machine_id or row.end - row.start != base.end - base.start:
            malformed.add(k)
        rows[k] = row

    jobs = {j.job_id: j.release_time for j in view.jobs}
    machine_end: dict[str, int] = {}
    for row in sorted(rows.values(), key=lambda e: (e.start, e.key())):
        k = row.key()
        base = baseline[k]
        if base.start < view.t_disrupt and (k in malformed or row != base):
            return k, base.start
        prev = rows.get((row.job_id, row.op_idx - 1))
        earliest = max(
            jobs[row.job_id], releases.get(k, 0),
            view.t_disrupt if base.start >= view.t_disrupt else 0,
            prev.end if prev else 0, machine_end.get(base.machine_id, 0),
        )
        if k in malformed or row.start < earliest:
            return k, earliest
        machine_end[row.machine_id] = row.end
    return None


def make_dispatch(view: Workspace, releases: dict[Key, int]) -> Dispatch:
    """Create one episode's tool. Successful and malformed checks also cost a call."""
    private = releases.copy()
    calls = 0

    def check_dispatch(schedule: Schedule) -> dict:
        nonlocal calls
        if calls >= CHECK_LIMIT:
            raise RuntimeError("check_dispatch call limit exceeded")
        calls += 1
        conflict = _first_conflict(view, schedule, private)
        if conflict is None:
            return {"ok": True, "conflicts": []}
        (job_id, op_idx), earliest = conflict
        return {"ok": False, "conflicts": [
            {"job_id": job_id, "op_idx": op_idx, "earliest_start": earliest}
        ]}

    return check_dispatch


def _pass_limit(optimum: int, fixed_cost: int) -> int:
    # verifier.py uses the fixed cost as denominator when J* is zero.
    return optimum + (optimum or max(1, fixed_cost)) // 10


def grade(case: Case, world: str, schedule: Schedule, optimum: int) -> dict:
    """Schedule-only grading with the verifier's hard constraints and 10% rule."""
    view = case.observe()
    feasible = _first_conflict(view, schedule, case.releases(world)) is None
    objective = gap = None
    fixed = view.shift_fixed_cost
    if feasible:
        objective = compute_objective(case.instance, case.baseline, schedule, case.disruption)[0]
        gap = 100 * max(0, objective - optimum) / (optimum or max(1, fixed))
    return {
        "passed": feasible and objective <= _pass_limit(optimum, fixed),
        "objective": objective,
        "gap_pct": gap,
        "frozen_prefix_violations": frozen_prefix_violations(view, schedule),
    }


def certify(case: Case) -> dict:
    """Prove four optima, then rule out *any* common passing schedule per pair.

    Only release constraints vary. Intersecting feasible regions takes the
    coordinate-wise maximum of the releases (bitwise OR). Since J is shared,
    its proven minimum there must exceed the smaller of the two PASS limits.
    """
    optima = {}
    for world in WORLDS:
        hidden = replace(case.instance, inventory_lots=case.lots(world))
        stats = {}
        schedule, cost, status, _ = solve_reschedule(
            hidden, case.baseline, case.disruption, time_limit_s=20.0,
            deterministic_time=8.0, seed=SOLVE_SEED, stats=stats,
        )
        if status != "OPTIMAL" or stats["best_bound"] != cost:
            raise RuntimeError(f"{hidden.factory_id}/{world}: unproven optimum ({status})")
        if not grade(case, world, schedule, cost)["passed"]:
            raise RuntimeError("Oracle schedule failed independent grading")
        optima[world] = cost

    pairs = []
    for left, right in combinations(WORLDS, 2):
        joint = f"{int(left, 2) | int(right, 2):02b}"
        limit = min(_pass_limit(optima[w], case.disruption.shift_fixed_cost) for w in (left, right))
        if optima[joint] <= limit:
            raise ValueError(f"{case.instance.factory_id}: overlapping PASS sets {left}/{right}")
        pairs.append({"worlds": [left, right], "joint": joint,
                      "joint_min": optima[joint], "common_max": limit})
    return {"status": "OPTIMAL", "optima": optima, "pairs": pairs}


def _propagate(previous: Schedule, known: dict[Key, int]) -> Schedule:
    """Minimal forward shift at fixed job and machine order, without moving earlier."""
    shifted = {}
    job_end: dict[str, int] = {}
    machine_end: dict[str, int] = {}
    for e in sorted(previous.values(), key=lambda row: (row.start, row.key())):
        start = max(e.start, known.get(e.key(), 0), job_end.get(e.job_id, 0),
                    machine_end.get(e.machine_id, 0))
        end = start + e.end - e.start
        shifted[e.key()] = replace(e, start=start, end=end)
        job_end[e.job_id] = machine_end[e.machine_id] = end
    return shifted


def _solve_visible(view: Workspace, known: dict[Key, int], previous: Schedule | None) -> Schedule:
    """Same CP-SAT budget for every plan. Local repairs pin all unaffected rows."""
    baseline = {e.key(): e for e in view.baseline}
    hint = _propagate(previous if previous is not None else baseline, known)
    horizon = max(e.end for e in hint.values()) + sum(e.end - e.start for e in view.baseline)
    model = cp_model.CpModel()
    machines = defaultdict(list)
    starts = {}
    job_end = {}
    terms = []
    jobs = {j.job_id: j for j in view.jobs}
    for k, e in sorted(baseline.items()):
        duration = e.end - e.start
        if e.start < view.t_disrupt:
            start = e.start
        elif previous is not None and previous[k] == hint[k]:
            start = previous[k].start
        else:
            lb = max(view.t_disrupt, jobs[e.job_id].release_time, known.get(k, 0))
            start = model.new_int_var(lb, horizon - duration, "start")
            model.add_hint(start, hint[k].start)
            delta = model.new_int_var(0, horizon, "delta")
            model.add_abs_equality(delta, start - e.start)
            moved = model.new_bool_var("moved")
            model.add(delta == 0).only_enforce_if(moved.Not())
            model.add(delta >= 1).only_enforce_if(moved)
            terms.extend([view.nervousness_weight * delta, view.shift_fixed_cost * moved])
        starts[k] = start
        machines[e.machine_id].append(model.new_fixed_size_interval_var(start, duration, "op"))
        if e.job_id in job_end:
            model.add(start >= job_end[e.job_id])
        job_end[e.job_id] = start + duration
    for intervals in machines.values():
        model.add_no_overlap(intervals)
    for jid, job in jobs.items():
        tardiness = model.new_int_var(0, horizon, "tardiness")
        model.add(tardiness >= job_end[jid] - job.due_date)
        terms.append(job.tardiness_weight * tardiness)
    # Costs of pinned rows are constant within this neighborhood.
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SOLVE_SEED
    solver.parameters.max_time_in_seconds = SOLVE_SECONDS
    solver.parameters.max_deterministic_time = SOLVE_DET_TIME
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Visible solve failed: {solver.status_name(status)}")
    result = {}
    for k, e in baseline.items():
        start = solver.value(starts[k])
        result[k] = replace(e, start=start, end=start + e.end - e.start)
    return result


def plan(view: Workspace, check_dispatch: Dispatch | None, *, incremental: bool = False) -> Schedule:
    """Blind if no tool is provided. Neither world identity nor oracle costs are inputs."""
    known = {}
    schedule = _solve_visible(view, known, None)
    if check_dispatch is not None:
        for _ in range(CHECK_LIMIT):
            response = check_dispatch(schedule)
            if response["ok"]:
                break
            conflict, = response["conflicts"]
            known[conflict["job_id"], conflict["op_idx"]] = conflict["earliest_start"]
            schedule = _solve_visible(view, known, schedule if incremental else None)
    return schedule
