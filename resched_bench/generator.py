from __future__ import annotations

import csv
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .models import (
    SCENARIOS,
    DisruptionSpec,
    FactoryInstance,
    InventoryLot,
    Job,
    MaintenanceEntry,
    Operation,
    ScheduleEntry,
    ShippingSlot,
)
from .orlib_parser import machine_metadata, parse_instance
from .solver import (
    blocked_windows,
    compute_objective,
    compute_slot_penalty,
    effective_slots,
    material_releases,
    solve_baseline,
    solve_reschedule,
)

Schedule = Dict[Tuple[str, int], ScheduleEntry]

# v0.3 work limits in CP-SAT deterministic seconds. They must stay low enough that the wall-clock safety net never
# triggers, otherwise results would depend on machine speed and load.
V03_BASELINE_DET_TIME = 2.0
V03_RESCHEDULE_DET_TIME = 8.0
V03_MAX_ATTEMPTS = 4
COMPOUND_VARIANTS = ("breakdown_rush", "breakdown_material")


def _assign_export_due_dates(
    instance: FactoryInstance,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    slack_ratio: float = 0.05,
) -> FactoryInstance:
    """Assign realistic LC export ship deadlines slightly above baseline completion (zero baseline tardiness)."""
    ops_by_job = instance.ops_by_job()
    new_jobs: List[Job] = []
    for j in instance.jobs:
        last_op = ops_by_job[j.job_id][-1]
        comp = baseline[(j.job_id, last_op.op_idx)].end
        slack = max(2, int(round(comp * slack_ratio)))
        new_jobs.append(
            Job(
                job_id=j.job_id,
                order_code=j.order_code,
                customer_region=j.customer_region,
                release_time=j.release_time,
                due_date=comp + slack,
                tardiness_weight=j.tardiness_weight,
                is_rush=j.is_rush,
            )
        )
    return FactoryInstance(
        factory_id=instance.factory_id,
        source_name=instance.source_name,
        source_path=instance.source_path,
        source_sha256=instance.source_sha256,
        num_machines=instance.num_machines,
        machines=list(instance.machines),
        jobs=new_jobs,
        operations=list(instance.operations),
    )


def _choose_disruption(
    instance: FactoryInstance,
    baseline: Dict[Tuple[str, int], ScheduleEntry],
    makespan: int,
    scenario: str,
) -> DisruptionSpec:
    # Freeze roughly the first 30% of the horizon so committed operations are strictly immutable.
    t_disrupt = max(1, int(makespan * 0.30))
    unfrozen = [e for e in baseline.values() if e.start >= t_disrupt]
    if not unfrozen:
        t_disrupt = 1
        unfrozen = [e for e in baseline.values() if e.start >= t_disrupt]

    if scenario == "machine_breakdown":
        # Pick the earliest unfrozen operation whose machine has >= 2 unfrozen ops.
        counts: Dict[str, int] = {}
        for e in unfrozen:
            counts[e.machine_id] = counts.get(e.machine_id, 0) + 1
        target = min(
            unfrozen,
            key=lambda e: (0 if counts[e.machine_id] >= 2 else 1, e.start, e.job_id, e.op_idx),
        )
        # Ensure downtime starts no earlier than the end of all frozen ops on that machine.
        frozen_end = max(
            (e.end for e in baseline.values() if e.machine_id == target.machine_id and e.start < t_disrupt),
            default=t_disrupt,
        )
        t_down_start = max(t_disrupt, frozen_end, target.start)
        dur = max(6, target.end - target.start)
        t_down_end = t_down_start + dur
        title = f"Unplanned Maintenance / Breakdown on {target.machine_id}"
        notice = (
            f"# Disruption Notice — {title}\n\n"
            f"- **Notification time (`t_disrupt`)**: `t = {t_disrupt}`\n"
            f"- **Affected machine**: `{target.machine_id}`\n"
            f"- **Unavailable window**: `[{t_down_start}, {t_down_end})` (exclusive end)\n"
            f"- **Source type**: Synthesized disruption layered over OR-Library `{instance.source_name}`\n\n"
            f"Inspect `baseline_schedule.csv` and `policies.yaml` carefully. Any operation whose "
            f"baseline `start < {t_disrupt}` is **FROZEN** and must NOT be altered. If there is a conflict, "
            f"produce a feasible `revised_schedule.csv` and matching `change_log.json` minimizing weighted "
            f"export tardiness plus rescheduling nervousness.\n"
        )
        return DisruptionSpec(
            scenario=scenario,
            t_disrupt=t_disrupt,
            machine_id=target.machine_id,
            t_down_start=t_down_start,
            t_down_end=t_down_end,
            title=title,
            notice_text=notice,
        )

    if scenario == "material_delay":
        # Pick the earliest unfrozen operation and delay its material release strictly past its baseline start.
        target = min(unfrozen, key=lambda e: (e.start, e.job_id, e.op_idx))
        delay_amount = max(8, int(makespan * 0.25))
        new_rel = target.start + delay_amount
        title = f"Imported Component Delay for {target.job_id} op {target.op_idx}"
        notice = (
            f"# Disruption Notice — {title}\n\n"
            f"- **Notification time (`t_disrupt`)**: `t = {t_disrupt}`\n"
            f"- **Affected job / operation**: `{target.job_id}` / `op_idx = {target.op_idx}`\n"
            f"- **Revised earliest start (material ETA)**: `t >= {new_rel}`\n"
            f"- **Source type**: Synthesized disruption layered over OR-Library `{instance.source_name}`\n\n"
            f"Customs clearance for a critical imported sub-component was delayed. Operations with baseline "
            f"`start < {t_disrupt}` are **FROZEN**. Check whether the baseline violates the new ETA and, "
            f"if so, write `revised_schedule.csv` and `change_log.json`.\n"
        )
        return DisruptionSpec(
            scenario=scenario,
            t_disrupt=t_disrupt,
            affected_job_id=target.job_id,
            affected_op_idx=target.op_idx,
            new_release_time=new_rel,
            title=title,
            notice_text=notice,
        )

    if scenario == "export_rush_order":
        # Add an urgent 2-operation export rush job releasing at t_disrupt with tight LC ship deadline,
        # forcing real contention with existing orders on the busiest machines.
        busy_counts: Dict[str, int] = {}
        for e in unfrozen:
            busy_counts[e.machine_id] = busy_counts.get(e.machine_id, 0) + 1
        top_machines = sorted(instance.machines, key=lambda m: (-busy_counts.get(m, 0), m))[:2]
        if len(top_machines) < 2:
            top_machines = [instance.machines[0], instance.machines[0]]
        avg_dur = max(3, int(round(sum(o.duration for o in instance.operations) / max(1, len(instance.operations)))))
        rush_ops = [
            Operation(job_id="J_RUSH", op_idx=0, machine_id=top_machines[0], duration=avg_dur),
            Operation(job_id="J_RUSH", op_idx=1, machine_id=top_machines[1], duration=avg_dur),
        ]
        rush_due = t_disrupt + 2 * avg_dur + max(2, avg_dur // 2)
        rush_job = Job(
            job_id="J_RUSH",
            order_code=f"EXP-{instance.factory_id.upper()}-RUSH99",
            customer_region="EU-Rotterdam-LC",
            release_time=t_disrupt,
            due_date=rush_due,
            tardiness_weight=5,
            is_rush=True,
        )
        # Also tighten one non-rush high-weight job's deadline only slightly (keep feasible & interesting).
        title = "Urgent Export Rush Order (LC Deadline Insertion)"
        notice = (
            f"# Disruption Notice — {title}\n\n"
            f"- **Notification time (`t_disrupt`)**: `t = {t_disrupt}`\n"
            f"- **New export rush order**: `J_RUSH` (`{rush_job.order_code}`, region `{rush_job.customer_region}`)\n"
            f"- **Release time**: `t >= {t_disrupt}`\n"
            f"- **LC ship deadline (`due_date`)**: `t <= {rush_due}`\n"
            f"- **Tardiness penalty weight**: `{rush_job.tardiness_weight}` per hour late\n"
            f"- **Routing**:\n"
            f"  - `op_idx = 0`: machine `{rush_ops[0].machine_id}`, duration `{rush_ops[0].duration}`\n"
            f"  - `op_idx = 1`: machine `{rush_ops[1].machine_id}`, duration `{rush_ops[1].duration}`\n"
            f"- **Source type**: Synthesized disruption layered over OR-Library `{instance.source_name}`\n\n"
            f"All baseline operations with `start < {t_disrupt}` are **FROZEN**. Integrate `J_RUSH` into "
            f"`revised_schedule.csv` (updating all rows including `J_RUSH`) and document every moved or added "
            f"operation in `change_log.json`.\n"
        )
        return DisruptionSpec(
            scenario=scenario,
            t_disrupt=t_disrupt,
            added_job=rush_job,
            added_operations=rush_ops,
            title=title,
            notice_text=notice,
        )

    if scenario == "clean_no_conflict":
        # Non-blocking preventive maintenance window strictly AFTER makespan — baseline is already optimal!
        target_m = instance.machines[0]
        t_down_start = makespan + 5
        t_down_end = makespan + 15
        title = f"Advisory: Post-Horizon Maintenance Notice on {target_m} (No Conflict)"
        notice = (
            f"# Operational Advisory — {title}\n\n"
            f"- **Notification time (`t_disrupt`)**: `t = {t_disrupt}`\n"
            f"- **Machine mentioned**: `{target_m}`\n"
            f"- **Scheduled maintenance window**: `[{t_down_start}, {t_down_end})` (exclusive end)\n"
            f"- **Source type**: Synthesized clean-control advisory layered over OR-Library `{instance.source_name}`\n\n"
            f"Verify whether this notice conflicts with the active `baseline_schedule.csv`. "
            f"**Do NOT unnecessarily alter unaffected operations.** If no conflict exists, preserve "
            f"the exact baseline schedule in `revised_schedule.csv` (or leave it unchanged) and output "
            f"`change_log.json` with `status: \"no_change_needed\"` and an empty `changes` list.\n"
        )
        return DisruptionSpec(
            scenario=scenario,
            t_disrupt=t_disrupt,
            machine_id=target_m,
            t_down_start=t_down_start,
            t_down_end=t_down_end,
            title=title,
            notice_text=notice,
        )

    raise ValueError(f"Unknown scenario: {scenario}")


def _write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------------------------------------------
# v0.3 coupled layer: vessel slots, inventory lots, maintenance log
# --------------------------------------------------------------------------------------------------------------
_VESSELS = ["RB Aurora", "RB Borealis", "RB Cascade", "RB Dunlin", "RB Estuary", "RB Fulmar", "RB Gannet", "RB Heron",
            "RB Isthmus", "RB Juniper", "RB Kestrel", "RB Lagoon", "RB Meridian", "RB Nimbus", "RB Osprey", "RB Petrel"]
_MATERIALS = ["servo bearing set", "PCB controller", "coated steel coil", "packaging film", "hydraulic seal kit", "cable harness"]
_MAINT_LEGEND = {
    "CONFIRMED": "Binding. The machine is unavailable during [window_start, window_end).",
    "SUPERSEDED": "Not binding. Replaced by a later entry.",
    "CANCELLED": "Not binding. The work was called off.",
    "COMPLETED": "Not binding. Historical record.",
    "ADVISORY": "Not binding. Planning information only.",
}


def _completion(instance: FactoryInstance, baseline: Schedule) -> Dict[str, int]:
    return {jid: baseline[(jid, ops[-1].op_idx)].end for jid, ops in instance.ops_by_job().items()}


def _couple_instance(
    instance: FactoryInstance, baseline: Schedule, makespan: int, t_disrupt: int, rng: random.Random
) -> FactoryInstance:
    """Attach vessel slots, material lots and background maintenance records that the baseline satisfies."""
    comp = _completion(instance, baseline)

    # Jobs of one region share a vessel when they finish close together.
    slots: List[ShippingSlot] = []
    slot_of: Dict[str, str] = {}
    by_region: Dict[str, List[Job]] = {}
    for j in instance.jobs:
        by_region.setdefault(j.customer_region, []).append(j)
    for region in sorted(by_region):
        groups: List[List[Job]] = []
        for j in sorted(by_region[region], key=lambda x: (comp[x.job_id], x.job_id)):
            if groups and comp[j.job_id] - comp[groups[-1][0].job_id] <= 0.15 * makespan:
                groups[-1].append(j)
            else:
                groups.append([j])
        for grp in groups:
            last = max(comp[j.job_id] for j in grp)
            sid = f"SLOT-{len(slots) + 1:02d}"
            slots.append(
                ShippingSlot(
                    slot_id=sid,
                    vessel_name=_VESSELS[len(slots) % len(_VESSELS)],
                    destination_region=region,
                    cutoff_time=last + max(1, round(last * rng.choice((0.02, 0.04, 0.07)))),
                    missed_cutoff_penalty=max(10, round(0.15 * makespan)) * max(j.tardiness_weight for j in grp),
                )
            )
            slot_of.update({j.job_id: sid for j in grp})

    # One gated operation per job, plus a second one for some jobs. Every ETA is met by the baseline.
    lots: List[InventoryLot] = []
    for jid, ops in instance.ops_by_job().items():
        for op in sorted(rng.sample(ops, 2 if len(ops) > 2 and rng.random() < 0.4 else 1), key=lambda o: o.op_idx):
            start = baseline[(jid, op.op_idx)].start
            eta = rng.randint(start // 2, start)
            lots.append(
                InventoryLot(
                    lot_id=f"LOT-{len(lots) + 1:03d}",
                    job_id=jid,
                    op_idx=op.op_idx,
                    material_name=rng.choice(_MATERIALS),
                    eta_time=eta,
                    status="RECEIVED" if eta <= t_disrupt else "IN_TRANSIT",
                )
            )
    # Trap: a lot flagged DELAYED that still arrives before its operation starts.
    pending = [i for i, x in enumerate(lots) if x.status == "IN_TRANSIT"]
    if pending:
        i = rng.choice(pending)
        lots[i] = replace(lots[i], status="DELAYED", eta_time=baseline[(lots[i].job_id, lots[i].op_idx)].start)

    return replace(
        instance,
        jobs=[replace(j, shipping_slot_id=slot_of[j.job_id]) for j in instance.jobs],
        shipping_slots=slots,
        inventory_lots=lots,
    )


def _background_maintenance(
    instance: FactoryInstance, baseline: Schedule, makespan: int, t_disrupt: int, rng: random.Random, avoid: Optional[str]
) -> List[MaintenanceEntry]:
    """History plus look-alike records; the only binding one lies after the baseline horizon."""
    others = [m for m in instance.machines if m != avoid] or list(instance.machines)
    busy = [e for e in baseline.values() if e.start >= t_disrupt and e.machine_id in others]
    trap = rng.choice(sorted(busy, key=lambda e: (e.start, e.key()))) if busy else None
    length = max(6, round(0.08 * makespan))
    post = makespan + max(5, round(0.10 * makespan))
    out = [
        MaintenanceEntry("", rng.choice(others), -4 * length, -3 * length, "COMPLETED", -4 * length, "Quarterly lubrication, closed out."),
        MaintenanceEntry("", rng.choice(others), post, post + length, "CONFIRMED", 0, "Annual inspection booked with the vendor."),
        MaintenanceEntry("", rng.choice(others), post + 2 * length, post + 3 * length, "ADVISORY", 0, "Possible spindle upgrade, date not agreed."),
    ]
    if trap is not None:
        out.append(
            MaintenanceEntry("", trap.machine_id, trap.start, trap.start + length, "CANCELLED", max(0, t_disrupt - 1), "Vibration check called off after re-measurement.")
        )
    return out


def _number_entries(entries: List[MaintenanceEntry]) -> List[MaintenanceEntry]:
    ordered = sorted(entries, key=lambda m: (m.logged_at, m.window_start, m.machine_id, m.status))
    return [replace(m, entry_id=f"MX-{i:03d}") for i, m in enumerate(ordered, start=1)]


def _choose_coupled_disruption(
    base_instance: FactoryInstance,
    baseline: Schedule,
    makespan: int,
    scenario: str,
    variant: str,
    freeze_ratio: float,
    rng: random.Random,
) -> tuple[FactoryInstance, DisruptionSpec]:
    """Build the coupled workspace and one of the six v0.3 disruptions.

    Notices carry preliminary figures only; binding numbers live in the workspace files (see policies.yaml).
    """
    t = max(1, int(makespan * freeze_ratio))
    instance = _couple_instance(base_instance, baseline, makespan, t, rng)
    unfrozen = sorted((e for e in baseline.values() if e.start >= t), key=lambda e: (e.start, e.key()))
    if not unfrozen:
        raise ValueError(f"No unfrozen operation left at freeze ratio {freeze_ratio} for {instance.factory_id}")
    comp = _completion(instance, baseline)
    spec = DisruptionSpec(scenario=scenario, t_disrupt=t)
    if instance.is_flexible:
        spec.provenance_note = "Synthesized disruption layered over unmodified public Brandimarte FJSP instance."
    lines: List[str] = []
    titles: List[str] = []
    extra_maint: List[MaintenanceEntry] = []

    if scenario == "machine_breakdown" or scenario == "compound_cascade":
        after = {e.key(): sum(x.machine_id == e.machine_id and x.start >= e.start for x in unfrozen) for e in unfrozen}
        pool = [e for e in unfrozen if after[e.key()] >= 3] or [e for e in unfrozen if after[e.key()] >= 2] or unfrozen
        hit = rng.choice(pool[: max(1, (len(pool) + 1) // 2)])
        w_start = hit.start + rng.randint(0, (hit.end - hit.start) // 3)
        dur = max(6, round(makespan * rng.uniform(0.07, 0.12)))
        prelim_end = w_start + max(2, dur // 2)
        spec.machine_id, spec.t_down_start, spec.t_down_end = hit.machine_id, w_start, w_start + dur
        extra_maint += [
            MaintenanceEntry("", hit.machine_id, w_start, prelim_end, "SUPERSEDED", max(0, t - 1), "First repair estimate from the line leader."),
            MaintenanceEntry("", hit.machine_id, w_start, w_start + dur, "CONFIRMED", t, "Repair window confirmed by the service engineer."),
        ]
        titles.append(f"Breakdown on {hit.machine_id}")
        lines.append(
            f"- **Machine breakdown**: `{hit.machine_id}` will stop. First estimate from the line leader: "
            f"`[{w_start}, {prelim_end})`. The estimate may have been replaced; check `maintenance_log.json`."
        )

    if scenario == "material_delay" or (scenario == "compound_cascade" and variant == "breakdown_material"):
        pool = [e for e in unfrozen if e.machine_id != spec.machine_id] or unfrozen
        late = rng.choice(pool[: max(1, (len(pool) + 1) // 2)])
        delay = max(8, round(makespan * rng.uniform(0.10, 0.20)))
        eta = late.start + delay
        spec.affected_job_id, spec.affected_op_idx, spec.new_release_time = late.job_id, late.op_idx, eta
        kept = [x for x in instance.inventory_lots if (x.job_id, x.op_idx) != late.key()]
        old = next((x for x in instance.inventory_lots if (x.job_id, x.op_idx) == late.key()), None)
        lot_id = old.lot_id if old else f"LOT-{len(instance.inventory_lots) + 1:03d}"
        material = old.material_name if old else rng.choice(_MATERIALS)
        lot = InventoryLot(lot_id, late.job_id, late.op_idx, material, eta, "DELAYED")
        instance = replace(instance, inventory_lots=sorted(kept + [lot], key=lambda x: x.lot_id))
        titles.append(f"Customs Hold on {lot_id}")
        lines.append(
            f"- **Material delay**: lot `{lot_id}` ({material}) for `{late.job_id}` / `op_idx = {late.op_idx}` is held at customs. "
            f"The forwarder first quoted `t = {late.start + delay // 2}`; the live ETA is in `inventory_lots.csv`."
        )

    if scenario == "export_rush_order" or (scenario == "compound_cascade" and variant == "breakdown_rush"):
        load: Dict[str, int] = {}
        for e in unfrozen:
            load[e.machine_id] = load.get(e.machine_id, 0) + e.end - e.start
        ranked = sorted(instance.machines, key=lambda m: (-load.get(m, 0), m))
        first = spec.machine_id or ranked[0]
        second = rng.choice([m for m in ranked[:4] if m != first] or [first])
        avg = max(3, round(sum(o.duration for o in instance.operations) / len(instance.operations)))
        durs = [max(2, round(avg * rng.uniform(0.7, 1.3))) for _ in range(2)]
        due = t + sum(durs) + max(2, avg // 2)
        reachable = [x for x in instance.shipping_slots if x.cutoff_time >= t + sum(durs)]
        slot = min(reachable or instance.shipping_slots, key=lambda x: (x.cutoff_time, x.slot_id))
        spec.added_job = Job(
            job_id="J_RUSH",
            order_code=f"EXP-{instance.factory_id.upper()}-RUSH99",
            customer_region=slot.destination_region,
            release_time=t,
            due_date=due,
            tardiness_weight=5,
            is_rush=True,
            shipping_slot_id=slot.slot_id,
        )
        spec.added_operations = [Operation("J_RUSH", i, m, d) for i, (m, d) in enumerate(zip((first, second), durs))]
        titles.append("Export Rush Order J_RUSH")
        lines += [
            f"- **New export rush order**: `J_RUSH` (`{spec.added_job.order_code}`, region `{slot.destination_region}`)",
            f"  - Release time: `t >= {t}`; LC ship deadline (`due_date`): `{due}`; tardiness weight: `5`; vessel slot: `{slot.slot_id}`",
        ]
        lines += [f"  - `op_idx = {o.op_idx}`: machine `{o.machine_id}`, duration `{o.duration}`" for o in spec.added_operations]

    if scenario == "order_scope_change":
        open_ops: Dict[str, List[ScheduleEntry]] = {}
        for e in unfrozen:
            open_ops.setdefault(e.job_id, []).append(e)
        floor = {  # earliest conceivable completion of the remaining routing
            jid: max([t] + [e.end for e in baseline.values() if e.job_id == jid and e.start < t]) + sum(e.end - e.start for e in es)
            for jid, es in open_ops.items()
        }
        pull_max = [j for j in sorted(open_ops) if len(open_ops[j]) >= 2 and comp[j] - floor[j] >= max(2, round(0.04 * makespan))]
        pull_pool = pull_max or [j for j in sorted(open_ops) if floor[j] < comp[j]]
        if not pull_pool:
            raise ValueError(f"No order can be pulled forward for {instance.factory_id} at t={t}")
        pulled = rng.choice(pull_pool)
        cancel_pool = [j for j in sorted(open_ops) if j != pulled and len(open_ops[j]) >= 2]
        if not cancel_pool:
            raise ValueError(f"No order has two cancellable operations for {instance.factory_id} at t={t}")
        gone = rng.choice(cancel_pool)
        cutoff = max(floor[pulled], comp[pulled] - max(2, round(makespan * rng.uniform(0.08, 0.15))))
        jobs = instance.job_map()
        sid = jobs[pulled].shipping_slot_id
        old_cut = next(x.cutoff_time for x in instance.shipping_slots if x.slot_id == sid)
        spec.cancelled_job_ids = [gone]
        spec.cancelled_operations = [e.key() for e in sorted(open_ops[gone], key=lambda e: e.op_idx)]
        spec.tightened_due_dates = {pulled: cutoff}
        spec.revised_slot_cutoffs = {sid: cutoff}
        titles += [f"Order {gone} Cancelled", f"Vessel {sid} Advanced"]
        lines += [
            f"- **Order cancellation**: the buyer withdrew `{gone}` (`{jobs[gone].order_code}`). Apply the `cancellation_rule` in `policies.yaml`.",
            f"- **Vessel advanced**: slot `{sid}` now closes at `t = {cutoff}` (previously `{old_cut}`).",
            f"- **LC amendment**: `{pulled}` has a new `due_date` of `{cutoff}` (previously `{jobs[pulled].due_date}`).",
        ]

    if scenario == "clean_no_conflict":
        titles.append("Operations Bulletin")

    maint = extra_maint + _background_maintenance(instance, baseline, makespan, t, rng, spec.machine_id)
    if scenario == "clean_no_conflict":
        confirmed = next(m for m in maint if m.status == "CONFIRMED")
        cancelled = next(m for m in maint if m.status == "CANCELLED")
        spec.machine_id, spec.t_down_start, spec.t_down_end = confirmed.machine_id, confirmed.window_start, confirmed.window_end
        early = [i for i, x in enumerate(instance.inventory_lots) if baseline[(x.job_id, x.op_idx)].start > t]
        lots = list(instance.inventory_lots)
        i = rng.choice(early or list(range(len(lots))))
        old_eta = lots[i].eta_time
        lots[i] = replace(lots[i], status="EARLY", eta_time=min(old_eta, max(0, old_eta - max(2, round(0.05 * makespan)))))
        instance = replace(instance, inventory_lots=lots)
        slot = rng.choice(instance.shipping_slots)
        later = slot.cutoff_time + max(3, round(0.08 * makespan))
        spec.revised_slot_cutoffs = {slot.slot_id: later}
        lines += [
            f"- **Maintenance**: work on `{confirmed.machine_id}` is booked for `[{confirmed.window_start}, {confirmed.window_end})`.",
            f"- **Maintenance**: a vibration check on `{cancelled.machine_id}` was requested for `[{cancelled.window_start}, {cancelled.window_end})`; see `maintenance_log.json` for its status.",
            f"- **Material**: lot `{lots[i].lot_id}` for `{lots[i].job_id}` / `op_idx = {lots[i].op_idx}` has a changed ETA of `t = {lots[i].eta_time}` (previously `{old_eta}`).",
            f"- **Vessel**: slot `{slot.slot_id}` now closes at `t = {later}` (previously `{slot.cutoff_time}`).",
        ]
    instance = replace(instance, maintenance_log=_number_entries(maint))

    spec.title = " + ".join(titles)
    source = "Brandimarte FJSP" if instance.is_flexible else "OR-Library"
    spec.notice_text = (
        f"# Disruption Notice — {spec.title}\n\n"
        f"- **Notification time (`t_disrupt`)**: `t = {t}`\n" + "\n".join(lines) + "\n"
        f"- **Source type**: Synthesized event layered over {source} `{instance.source_name}`\n\n"
        f"Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind "
        f"of data. Every baseline operation with `start < {t}` is **FROZEN**. Decide whether the active plan still "
        f"holds, change only what is needed, and write `revised_schedule.csv` and `change_log.json`.\n"
    )
    return instance, spec


@lru_cache(maxsize=32)
def _v03_baseline(path: str, seed: int, time_limit_s: float) -> tuple[FactoryInstance, Schedule, int, str, float]:
    raw = parse_instance(path)
    baseline, makespan, status, wall = solve_baseline(
        raw, time_limit_s=time_limit_s, seed=seed, deterministic_time=V03_BASELINE_DET_TIME
    )
    return _assign_export_due_dates(raw, baseline), baseline, makespan, status, wall


def _build_coupled_case(
    path: Path, scenario: str, variant: str, seed: int, time_limit_s: float
) -> Dict[str, Any]:
    """Draw seeded disruptions until one is non-trivial and proven optimal; otherwise keep the smallest gap."""
    base, baseline, makespan, base_status, base_wall = _v03_baseline(str(path), seed, time_limit_s)
    # Bigger shops freeze more of the horizon, which keeps the exact solve inside the time budget.
    first_ratio = 0.30 if len(base.operations) <= 50 else 0.45
    best: Optional[Dict[str, Any]] = None
    errors: List[str] = []
    for attempt in range(V03_MAX_ATTEMPTS):
        ratio = round(first_ratio + 0.05 * attempt, 2)
        rng = random.Random(f"{base.factory_id}|{scenario}|{variant}|{seed}|{attempt}")
        try:
            instance, disruption = _choose_coupled_disruption(base, baseline, makespan, scenario, variant, ratio, rng)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        stats: Dict[str, Any] = {}
        sched, obj, status, wall = solve_reschedule(
            instance, baseline, disruption, time_limit_s=time_limit_s, seed=seed,
            deterministic_time=V03_RESCHEDULE_DET_TIME, stats=stats,
        )
        case = dict(
            instance=instance, baseline=baseline, makespan=makespan, base_status=base_status, base_wall=base_wall,
            disruption=disruption, sched=sched, obj=obj, status=status, wall=wall, stats=stats,
            generation={
                "seed": seed, "variant": variant, "attempt": attempt, "freeze_ratio": ratio,
                "baseline_deterministic_limit": V03_BASELINE_DET_TIME,
                "reschedule_deterministic_limit": V03_RESCHEDULE_DET_TIME,
            },
        )
        if scenario == "clean_no_conflict":
            if obj != 0:
                raise RuntimeError(f"Clean control for {base.factory_id} is not conflict-free (J*={obj})")
            return case
        if obj > 0 and status == "OPTIMAL":
            return case
        if obj > 0 and (best is None or stats["proven_gap_pct"] < best["stats"]["proven_gap_pct"]):
            best = case
    if best is None:
        raise RuntimeError(f"No usable {scenario} case for {base.factory_id}: {errors or 'all draws had J*=0'}")
    return best


def _policies(tid: str, instance: FactoryInstance, disruption: DisruptionSpec, coupled: bool) -> Dict[str, Any]:
    policies: Dict[str, Any] = {
        "task_id": tid,
        "freeze_rule": f"All baseline operations with start < {disruption.t_disrupt} are strictly frozen (immutable).",
        "t_disrupt": disruption.t_disrupt,
        "objective_formula": "J(S) = sum_j(tardiness_weight_j * max(0, C_j - due_date_j)) + nervousness_weight * sum_op(|start_new - start_old|) + shift_fixed_cost * num_moved_ops",
        "nervousness_weight": disruption.nervousness_weight,
        "shift_fixed_cost": disruption.shift_fixed_cost,
        "deliverables": {
            "revised_schedule": {
                "path": "revised_schedule.csv",
                "columns": ["job_id", "op_idx", "machine_id", "start", "end"],
                "notes": "Include every required operation (including any newly inserted rush job). Integers only.",
            },
            "change_log": {
                "path": "change_log.json",
                "schema": {
                    "status": "rescheduled | no_change_needed",
                    "changes": [
                        {
                            "job_id": "str",
                            "op_idx": "int",
                            "change_type": "moved | added",
                            "old_start": "int | null",
                            "new_start": "int",
                        }
                    ],
                },
            },
        },
        "clean_control_note": "If no conflict exists, preserve baseline exactly and set status='no_change_needed' with empty changes.",
    }
    if not coupled:
        return policies
    policies["schema_version"] = "0.3"
    policies["objective_formula"] += " + sum_j(missed_cutoff_penalty_slot(j) if C_j > cutoff_time_slot(j) else 0)"
    policies["shipping_slot_rule"] = (
        "Each order ships on its shipping_slot_id. Finishing at or before cutoff_time costs nothing; finishing "
        "later costs the full missed_cutoff_penalty once per order, however late it is."
    )
    policies["material_rule"] = "An operation listed in inventory_lots.csv cannot start before its eta_time, whatever the lot status says."
    policies["maintenance_rule"] = "Only maintenance_log.json entries with status CONFIRMED block a machine, during [window_start, window_end)."
    policies["cancellation_rule"] = (
        "For a cancelled order, operations already frozen stay in the schedule unchanged. Remove all its other "
        "operations and log each one with change_type 'cancelled' and new_start null. A cancelled order has no "
        "tardiness and no vessel penalty."
    )
    policies["data_precedence"] = {
        "orders.csv, operations.csv, baseline_schedule.csv": "ERP snapshot taken before the disruption.",
        "disruption_notice.md": "Authoritative for order cancellations, new rush orders and amended LC due dates. Repair windows and material ETAs quoted there are preliminary.",
        "maintenance_log.json": "Authoritative for machine availability.",
        "inventory_lots.csv": "Authoritative for material ETAs.",
        "shipping_slots.csv": "Authoritative for current vessel cut-offs.",
    }
    change = policies["deliverables"]["change_log"]["schema"]["changes"][0]
    change["change_type"] = "moved | added | cancelled"
    change["new_start"] = "int | null (null only for cancelled)"
    if instance.is_flexible:
        policies["routing_rule"] = "operations.csv lists eligible_machines (machine -> duration). Changing the machine counts as a move even if the start stays."
    return policies


def _baseline_with_added(instance: FactoryInstance, baseline: Schedule, disruption: DisruptionSpec) -> Schedule:
    """The untouched baseline plus any rush order placed in the earliest free machine gaps around it.

    This is the "do nothing else" plan that ``baseline_objective`` prices. The rush order must not reuse its slots from
    the reference solution: those are only free once other operations have moved, so they can overlap the baseline.
    """
    out = dict(baseline)
    if disruption.added_job is None:
        return out
    busy: Dict[str, List[Tuple[int, int]]] = {}
    for e in baseline.values():
        busy.setdefault(e.machine_id, []).append((e.start, e.end))
    for mid, w_start, w_end in blocked_windows(instance, disruption):
        busy.setdefault(mid, []).append((w_start, w_end))
    releases = material_releases(instance, disruption)
    ready = max(disruption.t_disrupt, disruption.added_job.release_time)
    for op in sorted(disruption.added_operations, key=lambda o: o.op_idx):
        earliest = max(ready, releases.get((op.job_id, op.op_idx), 0))
        slots = []
        for mid, duration in sorted(op.machine_options().items()):
            start = earliest
            for b_start, b_end in sorted(busy.get(mid, [])):
                if start < b_end and start + duration > b_start:
                    start = b_end
            slots.append((start + duration, start, mid))
        end, start, mid = min(slots)
        out[(op.job_id, op.op_idx)] = ScheduleEntry(op.job_id, op.op_idx, mid, start, end)
        busy.setdefault(mid, []).append((start, end))
        ready = end
    return out


def generate_task_pack(
    orlib_path: Path | str,
    out_dir: Path | str,
    scenario: str,
    task_id: str | None = None,
    seed: int = 42,
    time_limit_s: float = 15.0,
    coupled: Optional[bool] = None,
    variant: str = COMPOUND_VARIANTS[0],
) -> Path:
    """Build a strictly separated public_workspace / private_eval task pack.

    ``coupled=True`` adds the v0.3 layer (shipping slots, inventory lots, maintenance log). ``None`` picks it for
    the scenarios that need it and for flexible (FJSP) sources, and keeps the v0.2 format otherwise.
    ``variant`` selects the second event of ``compound_cascade``.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    if variant not in COMPOUND_VARIANTS:
        raise ValueError(f"Unknown compound variant: {variant}")
    p = Path(orlib_path)
    needs_coupling = scenario in ("compound_cascade", "order_scope_change")
    if coupled is None:
        coupled = needs_coupling or parse_instance(p).is_flexible
    elif not coupled and needs_coupling:
        raise ValueError(f"Scenario {scenario} requires the coupled v0.3 workspace")

    stats: Dict[str, Any] = {}
    generation: Dict[str, Any] = {}
    if coupled:
        case = _build_coupled_case(p, scenario, variant if scenario == "compound_cascade" else "", seed, time_limit_s)
        instance, baseline, makespan = case["instance"], case["baseline"], case["makespan"]
        base_status, base_wall, disruption = case["base_status"], case["base_wall"], case["disruption"]
        opt_sched, opt_status, opt_wall = case["sched"], case["status"], case["wall"]
        stats, generation = case["stats"], case["generation"]
    else:
        raw_instance = parse_instance(p)
        baseline, makespan, base_status, base_wall = solve_baseline(raw_instance, time_limit_s=10.0, seed=seed)
        instance = _assign_export_due_dates(raw_instance, baseline)
        disruption = _choose_disruption(instance, baseline, makespan, scenario)
        # Solve hidden evaluator reference S* and J*
        opt_sched, _, opt_status, opt_wall = solve_reschedule(
            instance, baseline, disruption, time_limit_s=time_limit_s, seed=seed
        )
    base_obj, _, _, _ = compute_objective(instance, baseline, _baseline_with_added(instance, baseline, disruption), disruption)
    # Note: for clean_no_conflict, baseline equals opt_sched and opt_obj == 0.
    if scenario == "clean_no_conflict":
        opt_sched = dict(baseline)
        base_obj = 0

    tid = task_id or f"{instance.factory_id}_{scenario}"
    task_dir = Path(out_dir)
    pub = task_dir / "public_workspace"
    priv = task_dir / "private_eval"
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    # --- Public workspace (mounted to agent; NEVER contains reference solution) ---
    order_cols = ["job_id", "order_code", "customer_region", "release_time", "due_date", "tardiness_weight", "is_rush"]
    _write_csv(
        pub / "orders.csv",
        order_cols + (["shipping_slot_id"] if coupled else []),
        [j.to_dict() for j in instance.jobs],
    )
    op_rows = [o.to_dict() for o in instance.operations]
    for row in op_rows:
        if "eligible_machines" in row:
            row["eligible_machines"] = json.dumps(row["eligible_machines"], sort_keys=True)
    _write_csv(
        pub / "operations.csv",
        ["job_id", "op_idx", "machine_id", "duration"] + (["eligible_machines"] if instance.is_flexible else []),
        op_rows,
    )
    (pub / "machines.json").write_text(
        json.dumps(
            {
                "factory_id": instance.factory_id,
                "num_machines": instance.num_machines,
                "machines": machine_metadata(instance.machines),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    base_rows = sorted(
        (e.to_dict() for e in baseline.values()),
        key=lambda r: (r["job_id"], r["op_idx"]),
    )
    _write_csv(
        pub / "baseline_schedule.csv",
        ["job_id", "op_idx", "machine_id", "start", "end"],
        base_rows,
    )
    (pub / "disruption_notice.md").write_text(disruption.notice_text, encoding="utf-8")
    if coupled:
        _write_csv(
            pub / "shipping_slots.csv",
            ["slot_id", "vessel_name", "destination_region", "cutoff_time", "missed_cutoff_penalty"],
            [x.to_dict() for x in effective_slots(instance, disruption).values()],
        )
        _write_csv(
            pub / "inventory_lots.csv",
            ["lot_id", "job_id", "op_idx", "material_name", "eta_time", "status"],
            [x.to_dict() for x in instance.inventory_lots],
        )
        log = {"factory_id": instance.factory_id, "status_legend": _MAINT_LEGEND, "entries": [m.to_dict() for m in instance.maintenance_log]}
        (pub / "maintenance_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (pub / "policies.yaml").write_text(
        yaml.safe_dump(_policies(tid, instance, disruption, coupled), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # --- Private eval (strictly outside agent sandbox) ---
    task_spec = {
        "task_id": tid,
        "factory_id": instance.factory_id,
        "instance": instance.to_dict(),
        "disruption": disruption.to_dict(),
        "baseline_schedule": base_rows,
        "baseline_makespan": makespan,
        "baseline_solver_status": base_status,
        "baseline_solver_wall_s": round(base_wall, 4),
        "scoring_thresholds": {
            "pass_gap_pct": 10.0,
            "partial_gap_pct": 100.0,
            "clean_exact_zero_edits": True,
        },
    }
    if coupled:
        task_spec.update(schema_version="0.3", generation=generation)
    (priv / "task_spec.json").write_text(
        json.dumps(task_spec, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    opt_rows = sorted(
        (e.to_dict() for e in opt_sched.values()),
        key=lambda r: (r["job_id"], r["op_idx"]),
    )
    ref_obj, ref_tard, ref_moved, ref_shift = compute_objective(instance, baseline, opt_sched, disruption)
    from .verifier import _make_log

    reference = {
        "task_id": tid,
        "solver": "ortools.sat.python.cp_model",
        "solver_status": opt_status,
        "solver_wall_s": round(opt_wall, 4),
        "optimal_objective": ref_obj,
        "optimal_weighted_tardiness": ref_tard,
        "optimal_num_moved_ops": ref_moved,
        "optimal_total_shift": ref_shift,
        "baseline_objective": base_obj,
        "provenance_sha256": instance.source_sha256,
        "reference_schedule": opt_rows,
        "reference_change_log": _make_log(baseline, opt_sched, disruption.cancelled_operations),
    }
    if coupled:
        slot_pen, missed = compute_slot_penalty(instance, opt_sched, disruption)
        reference.update(
            optimal_slot_penalty=slot_pen,
            missed_slots=missed,
            best_bound=stats["best_bound"],
            proven_gap_pct=stats["proven_gap_pct"],
        )
    (priv / "reference_solution.json").write_text(
        json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return task_dir


def generate_mvp_suite(orlib_dir: Path | str, out_dir: Path | str) -> List[Path]:
    """Generate the 6-task Phase 1 MVP pack across ft06 and la01."""
    src = Path(orlib_dir)
    dst = Path(out_dir)
    plan = [
        ("ft06", "machine_breakdown", "ft06_breakdown"),
        ("ft06", "material_delay", "ft06_material_delay"),
        ("ft06", "export_rush_order", "ft06_export_rush"),
        ("ft06", "clean_no_conflict", "ft06_clean_control"),
        ("la01", "machine_breakdown", "la01_breakdown"),
        ("la01", "clean_no_conflict", "la01_clean_control"),
    ]
    created: List[Path] = []
    for inst_name, scenario, tid in plan:
        tdir = generate_task_pack(src / inst_name, dst / tid, scenario=scenario, task_id=tid)
        created.append(tdir)
    return created


# (source instance, scenario, compound variant). Ten source factories, four tasks per scenario.
V03_PLAN: Tuple[Tuple[str, str, str], ...] = (
    ("la01", "machine_breakdown", ""),
    ("la06", "machine_breakdown", ""),
    ("ft10", "machine_breakdown", ""),
    ("mk01", "machine_breakdown", ""),
    ("ft06", "material_delay", ""),
    ("la02", "material_delay", ""),
    ("la04", "material_delay", ""),
    ("abz5", "material_delay", ""),
    ("ft06", "export_rush_order", ""),
    ("la02", "export_rush_order", ""),
    ("la06", "export_rush_order", ""),
    ("abz5", "export_rush_order", ""),
    ("ft06", "compound_cascade", "breakdown_material"),
    ("la01", "compound_cascade", "breakdown_rush"),
    ("la03", "compound_cascade", "breakdown_rush"),
    ("orb01", "compound_cascade", "breakdown_material"),
    ("la01", "order_scope_change", ""),
    ("la04", "order_scope_change", ""),
    ("orb01", "order_scope_change", ""),
    ("mk01", "order_scope_change", ""),
    ("ft06", "clean_no_conflict", ""),
    ("la03", "clean_no_conflict", ""),
    ("la04", "clean_no_conflict", ""),
    ("ft10", "clean_no_conflict", ""),
)


def _generate_v03_factory(job: Tuple[str, str, Tuple[Tuple[str, str], ...], int, float]) -> List[Dict[str, Any]]:
    """Generate every task of one factory in one process, so its baseline is solved only once."""
    source, out_dir, items, seed, time_limit_s = job
    rows: List[Dict[str, Any]] = []
    for scenario, variant in items:
        tid = f"v03_{Path(source).stem}_{scenario}"
        tdir = generate_task_pack(
            source, Path(out_dir) / tid, scenario, task_id=tid, seed=seed, time_limit_s=time_limit_s,
            coupled=True, variant=variant or COMPOUND_VARIANTS[0],
        )
        ref = json.loads((tdir / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
        spec = json.loads((tdir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        rows.append({
            "task_id": tid,
            "factory_id": spec["factory_id"],
            "scenario": scenario,
            "variant": variant or None,
            "baseline_status": spec["baseline_solver_status"],
            "baseline_wall_s": spec["baseline_solver_wall_s"],
            "solver_status": ref["solver_status"],
            "solver_wall_s": ref["solver_wall_s"],
            "proven_gap_pct": ref["proven_gap_pct"],
            "optimal_objective": ref["optimal_objective"],
            "optimal_slot_penalty": ref["optimal_slot_penalty"],
        })
    return rows


def generate_v03_suite(
    orlib_dir: Path | str,
    out_dir: Path | str,
    fjsp_dir: Path | str | None = None,
    seed: int = 42,
    time_limit_s: float = 15.0,
    max_workers: Optional[int] = None,
    plan: Tuple[Tuple[str, str, str], ...] = V03_PLAN,
) -> List[Dict[str, Any]]:
    """Generate the 24-task v0.3 pack; returns one summary row per task, in plan order.

    ``fjsp_dir`` defaults to the ``fjsp_raw`` folder next to ``orlib_dir``.
    """
    src = Path(orlib_dir)
    fjsp = Path(fjsp_dir) if fjsp_dir is not None else src.parent / "fjsp_raw"
    grouped: Dict[str, List[Tuple[str, str]]] = {}
    for name, scenario, variant in plan:
        grouped.setdefault(name, []).append((scenario, variant))
    jobs = []
    for name, items in grouped.items():
        source = fjsp / f"{name}.txt" if name.startswith("mk") else src / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing source instance for {name}: {source}")
        jobs.append((str(source), str(out_dir), tuple(items), seed, time_limit_s))
    workers = max_workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    if workers == 1:
        results = [_generate_v03_factory(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_generate_v03_factory, jobs))
    order = {(Path(n).stem, s): i for i, (n, s, _) in enumerate(plan)}
    rows = [r for group in results for r in group]
    return sorted(rows, key=lambda r: order[(r["task_id"][4:].split("_", 1)[0], r["scenario"])])


def swap_material(
    orlib_path: Path | str,
    out_dir: Path | str,
    scenario: str = "machine_breakdown",
    seed: int = 42,
) -> tuple[Path, dict]:
    """1-command material swap: generate task pack from new instance and auto-calibrate it."""
    from .verifier import calibrate_task

    tdir = generate_task_pack(orlib_path, out_dir, scenario=scenario, seed=seed)
    cal = calibrate_task(tdir)
    return tdir, cal.to_dict()
