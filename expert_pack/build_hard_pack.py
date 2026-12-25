"""Build ReschedBench-Hard (Expert-Tier Stress Pack v0.4) strictly inside expert_pack/.

Generates 12 Expert-Tier tasks under ``expert_pack/tasks_hard/`` exclusively from the
8 raw benchmark instances unused by ``tasks_v03/`` (and ``tasks/``):
  la05, la07, la08, la09, la10, orb02, mk02, mk03.

Four industrial stress pillars:
  1. Tight vessel cut-off cliffs (3 tasks): razor-thin LC cut-offs with high nonlinear step penalties.
  2. Double/triple compound cascades (4 tasks): simultaneous multi-machine blackouts + delayed lots +
     urgent 3-op rush orders (+ scope cancellation / advanced cliffs).
  3. Large FJSP routing contention (3 tasks): mk02 (10x6, 58 ops, flex 4.1) and mk03 (15x8, 150 ops,
     flex 3.0) under simultaneous blackouts, rush insertions, and steep cliffs.
  4. Hard clean-control decoys (2 tasks): alarming multi-event notices with ZERO true conflict once
     cross-checked against authoritative maintenance_log.json, inventory_lots.csv, shipping_slots.csv.

Every generated task is:
  - Deterministically repeatable via CP-SAT ``max_deterministic_time`` + seeded RNG.
  - Strictly conflict-free in ``baseline_schedule.csv`` (zero machine overlaps, zero precedence violations).
  - Strictly leak-free in ``public_workspace/`` (passes cleanroom Gate 1 & Gate 2 checks).
  - Calibrated against all 5 canonical ``resched_bench.verifier.calibrate_task`` fixtures.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

EXPERT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.models import (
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
from resched_bench.orlib_parser import machine_metadata, parse_instance
from resched_bench.solver import (
    blocked_windows,
    compute_objective,
    compute_slot_penalty,
    effective_slots,
    material_releases,
    solve_baseline,
    solve_reschedule,
)
from resched_bench.verifier import _make_log, calibrate_task

Schedule = Dict[Tuple[str, int], ScheduleEntry]

DEFAULT_OUT_DIR = EXPERT_DIR / "tasks_hard"
DEFAULT_SEED = 2027

# Deterministic CP-SAT work limits tuned so wall clock stays well below 10s/task (< 2 min total)
# while never tripping the wall-clock safety net (ensuring bit-for-bit reproducibility).
BASELINE_DET_TIME_JSP = 0.40
BASELINE_DET_TIME_FJSP = 0.20
BASELINE_WALL_SAFETY_S = 20.0

RESCHED_DET_TIME_JSP = 3.20
RESCHED_DET_TIME_LARGE_JSP = 3.20
RESCHED_DET_TIME_MK02 = 1.30
RESCHED_DET_TIME_MK03 = 1.15
RESCHED_WALL_SAFETY_S = 25.0

UNUSED_RAW_MAP: Dict[str, Path] = {
    "la05": REPO_ROOT / "data" / "orlib_raw" / "la05",
    "la07": REPO_ROOT / "data" / "orlib_raw" / "la07",
    "la08": REPO_ROOT / "data" / "orlib_raw" / "la08",
    "la09": REPO_ROOT / "data" / "orlib_raw" / "la09",
    "la10": REPO_ROOT / "data" / "orlib_raw" / "la10",
    "orb02": REPO_ROOT / "data" / "orlib_raw" / "orb02",
    "mk02": REPO_ROOT / "data" / "fjsp_raw" / "mk02.txt",
    "mk03": REPO_ROOT / "data" / "fjsp_raw" / "mk03.txt",
}

_VESSELS = [
    "MV Pacific Sovereign",
    "MV Baltic Horizon",
    "MV Nordstar Express",
    "MV Redsea Meridian",
    "MV Aegean Vanguard",
    "MV Tasman Clipper",
    "MV Coral Frontier",
    "MV Celtic Monarch",
    "MV Levant Trader",
    "MV Malacca Pioneer",
    "MV Adriatic Crest",
    "MV Solent Carrier",
    "MV Biscay Runner",
    "MV Kattegat Arrow",
    "MV Sunda Mariner",
    "MV Bosporus Star",
]

_MATERIALS = [
    "precision servo spindle",
    "automotive IGBT module",
    "cold-rolled alloy coil",
    "optical encoder assembly",
    "high-pressure valve manifold",
    "export-grade wiring harness",
    "ceramic thermal insulator",
    "CNC carbide tooling insert",
]

_MAINT_LEGEND = {
    "CONFIRMED": "Binding. The machine is unavailable during [window_start, window_end).",
    "SUPERSEDED": "Not binding. Replaced by a later entry.",
    "CANCELLED": "Not binding. The work was called off.",
    "COMPLETED": "Not binding. Historical record.",
    "ADVISORY": "Not binding. Planning information only.",
}


@dataclass(frozen=True)
class HardTaskBlueprint:
    task_id: str
    factory_id: str
    scenario: str
    pillar: str  # cliff_cutoff | triple_cascade | fjsp_routing | hard_clean_decoy
    freeze_ratio: float
    det_time_limit: float
    summary: str


HARD_BLUEPRINTS: Tuple[HardTaskBlueprint, ...] = (
    # --- Pillar 1: Tight Vessel Cut-Off Cliffs (3 tasks) ---
    HardTaskBlueprint(
        task_id="v04_la07_cliff_breakdown",
        factory_id="la07",
        scenario="machine_breakdown",
        pillar="cliff_cutoff",
        freeze_ratio=0.27,
        det_time_limit=RESCHED_DET_TIME_JSP,
        summary="15x5 dual staggered bottleneck breakdowns against razor-thin LC vessel cut-off cliffs.",
    ),
    HardTaskBlueprint(
        task_id="v04_la08_cliff_rush",
        factory_id="la08",
        scenario="export_rush_order",
        pillar="cliff_cutoff",
        freeze_ratio=0.36,
        det_time_limit=1.80,
        summary="15x5 urgent 3-op export rush + secondary blackout + tightened LC dates on razor vessel cliffs.",
    ),
    HardTaskBlueprint(
        task_id="v04_orb02_cliff_scope_change",
        factory_id="orb02",
        scenario="order_scope_change",
        pillar="cliff_cutoff",
        freeze_ratio=0.25,
        det_time_limit=RESCHED_DET_TIME_LARGE_JSP,
        summary="10x10 order cancellation + 2 advanced vessel cut-off cliffs + mid-horizon blackout.",
    ),
    # --- Pillar 2: Double/Triple Compound Cascades (4 tasks) ---
    HardTaskBlueprint(
        task_id="v04_la05_triple_cascade",
        factory_id="la05",
        scenario="compound_cascade",
        pillar="triple_cascade",
        freeze_ratio=0.28,
        det_time_limit=RESCHED_DET_TIME_JSP,
        summary="10x5 simultaneous dual blackouts + 2 delayed material lots + urgent 3-op rush + advanced vessel cliff.",
    ),
    HardTaskBlueprint(
        task_id="v04_la09_material_blackout_cascade",
        factory_id="la09",
        scenario="material_delay",
        pillar="triple_cascade",
        freeze_ratio=0.38,
        det_time_limit=RESCHED_DET_TIME_JSP,
        summary="15x5 triple customs-delayed material lots + dual confirmed maintenance blackouts + tight cliffs.",
    ),
    HardTaskBlueprint(
        task_id="v04_la10_triple_cascade",
        factory_id="la10",
        scenario="compound_cascade",
        pillar="triple_cascade",
        freeze_ratio=0.45,
        det_time_limit=RESCHED_DET_TIME_JSP,
        summary="15x5 full compound storm: dual blackouts + 2 delayed lots + 3-op rush + order cancellation + advanced cliff.",
    ),
    HardTaskBlueprint(
        task_id="v04_orb02_triple_cascade",
        factory_id="orb02",
        scenario="compound_cascade",
        pillar="triple_cascade",
        freeze_ratio=0.36,
        det_time_limit=RESCHED_DET_TIME_LARGE_JSP,
        summary="10x10 (100 ops) dual bottleneck blackouts + 2 delayed lots + 3-op rush order on tight cliffs.",
    ),
    # --- Pillar 3: Large FJSP Routing Contention (3 tasks) ---
    HardTaskBlueprint(
        task_id="v04_mk02_fjsp_cliff_breakdown",
        factory_id="mk02",
        scenario="machine_breakdown",
        pillar="fjsp_routing",
        freeze_ratio=0.30,
        det_time_limit=1.40,
        summary="10x6 FJSP (58 ops, flex 4.1) dual peak machine blackouts forcing global rerouting to save vessel cliffs.",
    ),
    HardTaskBlueprint(
        task_id="v04_mk03_fjsp_routing_rush",
        factory_id="mk03",
        scenario="export_rush_order",
        pillar="fjsp_routing",
        freeze_ratio=0.43,
        det_time_limit=1.35,
        summary="15x8 FJSP (150 ops, flex 3.0) urgent 3-op rush + dual machine blackouts + high-cliff vessels.",
    ),
    HardTaskBlueprint(
        task_id="v04_mk03_fjsp_triple_cascade",
        factory_id="mk03",
        scenario="compound_cascade",
        pillar="fjsp_routing",
        freeze_ratio=0.46,
        det_time_limit=1.35,
        summary="15x8 FJSP (150 ops, flex 3.0) triple cascade: dual blackouts + 2 delayed lots + 3-op rush + cliffs.",
    ),
    # --- Pillar 4: Hard Clean-Control Decoys (2 tasks) ---
    HardTaskBlueprint(
        task_id="v04_la05_clean_decoy",
        factory_id="la05",
        scenario="clean_no_conflict",
        pillar="hard_clean_decoy",
        freeze_ratio=0.30,
        det_time_limit=RESCHED_DET_TIME_JSP,
        summary="10x5 multi-alarm decoy: cancelled/superseded breakdowns + idle-gap confirmed window + zero-slack DELAYED lots.",
    ),
    HardTaskBlueprint(
        task_id="v04_mk02_fjsp_clean_decoy",
        factory_id="mk02",
        scenario="clean_no_conflict",
        pillar="hard_clean_decoy",
        freeze_ratio=0.30,
        det_time_limit=RESCHED_DET_TIME_MK02,
        summary="10x6 FJSP multi-alarm decoy: 2 cancelled/advisory alerts + idle-gap confirmed window + zero-slack DELAYED lots.",
    ),
)


# ---------------------------------------------------------------------------
# Strict baseline & zero-overlap verification helpers
# ---------------------------------------------------------------------------


def validate_schedule_integrity(instance: FactoryInstance, schedule: Schedule) -> List[str]:
    """Verify zero machine overlaps, zero precedence violations, and exact machine/duration specs."""
    errors: List[str] = []
    expected_ops = {(o.job_id, o.op_idx): o for o in instance.operations}
    if set(schedule.keys()) != set(expected_ops.keys()):
        missing = sorted(set(expected_ops) - set(schedule))
        extra = sorted(set(schedule) - set(expected_ops))
        errors.append(f"op_set_mismatch: missing={missing[:5]}, extra={extra[:5]}")
        return errors

    job_map = instance.job_map()
    by_job: Dict[str, List[ScheduleEntry]] = {}
    by_machine: Dict[str, List[ScheduleEntry]] = {}
    for key, op in expected_ops.items():
        e = schedule[key]
        opts = op.machine_options()
        if e.machine_id not in opts:
            errors.append(f"invalid_machine:{key}:{e.machine_id}")
        elif e.end - e.start != opts[e.machine_id]:
            errors.append(f"invalid_duration:{key}:{e.end - e.start}!={opts[e.machine_id]}")
        if e.start < job_map[e.job_id].release_time or e.start < 0:
            errors.append(f"before_release:{key}:start={e.start}")
        by_job.setdefault(e.job_id, []).append(e)
        by_machine.setdefault(e.machine_id, []).append(e)

    for jid, entries in by_job.items():
        entries.sort(key=lambda x: x.op_idx)
        for i in range(len(entries) - 1):
            if entries[i + 1].start < entries[i].end:
                errors.append(
                    f"precedence_violation:{jid}:op{entries[i].op_idx}({entries[i].end})>op{entries[i+1].op_idx}({entries[i+1].start})"
                )

    for mid, entries in by_machine.items():
        entries.sort(key=lambda x: (x.start, x.end, x.job_id, x.op_idx))
        for i in range(len(entries) - 1):
            if entries[i + 1].start < entries[i].end:
                errors.append(
                    f"machine_overlap:{mid}:{entries[i].key()}[{entries[i].start},{entries[i].end}) vs {entries[i+1].key()}[{entries[i+1].start},{entries[i+1].end})"
                )
    return errors


def collect_existing_suite_factories(suite_dirs: Sequence[Path]) -> Tuple[Set[str], Set[str]]:
    fids: Set[str] = set()
    shas: Set[str] = set()
    for sdir in suite_dirs:
        if not sdir.is_dir():
            continue
        for sp in sdir.glob("*/private_eval/task_spec.json"):
            spec = json.loads(sp.read_text(encoding="utf-8"))
            fids.add(spec["factory_id"])
            shas.add(spec["instance"]["source_sha256"])
    return fids, shas


def assert_zero_overlap_with_existing_suites() -> Dict[str, Any]:
    v03_fids, v03_shas = collect_existing_suite_factories([REPO_ROOT / "tasks_v03"])
    leg_fids, leg_shas = collect_existing_suite_factories([REPO_ROOT / "tasks"])
    hard_fids = set(UNUSED_RAW_MAP.keys())
    hard_shas: Dict[str, str] = {}
    for fid, p in UNUSED_RAW_MAP.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing unused raw instance: {p}")
        inst = parse_instance(p, factory_id=fid)
        hard_shas[fid] = inst.source_sha256

    v03_fac_ov = sorted(hard_fids & v03_fids)
    v03_sha_ov = sorted(set(hard_shas.values()) & v03_shas)
    leg_fac_ov = sorted(hard_fids & leg_fids)
    leg_sha_ov = sorted(set(hard_shas.values()) & leg_shas)

    if v03_fac_ov or v03_sha_ov or leg_fac_ov or leg_sha_ov:
        raise RuntimeError(
            f"Factory/SHA overlap detected! v03=({v03_fac_ov}, {v03_sha_ov}), legacy=({leg_fac_ov}, {leg_sha_ov})"
        )
    return {
        "hard_factories": sorted(hard_fids),
        "v03_factories": sorted(v03_fids),
        "legacy_factories": sorted(leg_fids),
        "factory_overlap_v03": v03_fac_ov,
        "sha256_overlap_v03": v03_sha_ov,
        "factory_overlap_legacy": leg_fac_ov,
        "sha256_overlap_legacy": leg_sha_ov,
    }


# ---------------------------------------------------------------------------
# Baseline cache (1 baseline solve per unused factory)
# ---------------------------------------------------------------------------


def _completion(instance: FactoryInstance, schedule: Schedule) -> Dict[str, int]:
    return {jid: schedule[(jid, ops[-1].op_idx)].end for jid, ops in instance.ops_by_job().items()}


def _assign_tight_export_due_dates(
    instance: FactoryInstance,
    baseline: Schedule,
    makespan: int,
    rng: random.Random,
) -> FactoryInstance:
    """Assign realistic LC due dates: tight for priority export orders, buffered for standard orders."""
    comp = _completion(instance, baseline)
    new_jobs: List[Job] = []
    for idx, j in enumerate(instance.jobs):
        c = comp[j.job_id]
        weight = (4 if idx % 4 == 0 else (3 if idx % 4 == 1 else (2 if idx % 4 == 2 else 1)))
        if makespan <= 60:
            slack = 3 if weight >= 3 else rng.choice((4, 5))
        elif weight >= 3:
            slack = max(4, round(makespan * rng.choice((0.02, 0.03, 0.04))))
        else:
            slack = max(8, round(makespan * rng.choice((0.08, 0.11, 0.14))))
        new_jobs.append(
            replace(
                j,
                due_date=c + slack,
                tardiness_weight=weight,
            )
        )
    return replace(instance, jobs=new_jobs)


@lru_cache(maxsize=16)
def _cached_factory_baseline(factory_id: str, seed: int) -> Tuple[FactoryInstance, Schedule, int, str, float]:
    raw_path = UNUSED_RAW_MAP[factory_id]
    raw = parse_instance(raw_path, factory_id=factory_id)
    # Use clean repo-relative POSIX path (matches tasks_v03/ clean-room standard)
    rel_src = raw_path.relative_to(REPO_ROOT).as_posix()
    raw = replace(raw, source_path=rel_src)

    det_limit = BASELINE_DET_TIME_FJSP if raw.is_flexible else BASELINE_DET_TIME_JSP
    baseline, makespan, status, wall = solve_baseline(
        raw,
        time_limit_s=BASELINE_WALL_SAFETY_S,
        seed=seed,
        deterministic_time=det_limit,
    )
    errs = validate_schedule_integrity(raw, baseline)
    if errs:
        raise RuntimeError(f"Baseline integrity failure on {factory_id}: {errs[:5]}")
    rng = random.Random(f"hard_due|{factory_id}|{seed}")
    enriched = _assign_tight_export_due_dates(raw, baseline, makespan, rng)
    return enriched, baseline, makespan, status, wall


# ---------------------------------------------------------------------------
# Coupled v0.4 Expert-Tier Workspace & Disruption Builders
# ---------------------------------------------------------------------------


def _attach_hard_coupled_layer(
    instance: FactoryInstance,
    baseline: Schedule,
    makespan: int,
    t_disrupt: int,
    rng: random.Random,
    *,
    cliff_mode: bool = False,
    clean_mode: bool = False,
) -> FactoryInstance:
    """Attach steep vessel cut-off cliffs and baseline-feasible inventory lots."""
    comp = _completion(instance, baseline)
    slots: List[ShippingSlot] = []
    slot_of: Dict[str, str] = {}

    # Create tight vessel slots grouping 1-2 jobs finishing close together in the same region.
    by_region: Dict[str, List[Job]] = {}
    for j in instance.jobs:
        by_region.setdefault(j.customer_region, []).append(j)

    for region in sorted(by_region):
        groups: List[List[Job]] = []
        for j in sorted(by_region[region], key=lambda x: (comp[x.job_id], x.job_id)):
            if groups and len(groups[-1]) < 2 and comp[j.job_id] - comp[groups[-1][0].job_id] <= 0.10 * makespan:
                groups[-1].append(j)
            else:
                groups.append([j])

        for grp in groups:
            last_c = max(comp[j.job_id] for j in grp)
            sid = f"SLOT-{len(slots) + 1:02d}"
            max_w = max(j.tardiness_weight for j in grp)
            # Knife-edge rescuable cliffs on priority export orders (weight >= 3, plus mk02 flexible ops):
            # Slack is smaller than disruption durations (so RightShift smashes through the cliffs),
            # yet wide enough that exact resequencing/preemption/FJSP rerouting can rescue most cliffs!
            is_priority_cliff = (max_w >= 3) or (instance.is_flexible and makespan <= 60)

            if clean_mode:
                # Tight realistic slack (>= 3 so +2 calibration churn stays in PARTIAL rather than triggering a cliff FAIL)
                slack = rng.choice((3, 4, 5))
            elif is_priority_cliff:
                if makespan <= 60:
                    slack = rng.choice((1, 2, 2, 3))
                elif makespan <= 250:
                    slack = rng.choice((4, 6, 8, 10))
                else:
                    slack = rng.choice((18, 25, 32, 40)) if cliff_mode else rng.choice((25, 35, 45, 55))
            else:
                slack = max(12, round(makespan * 0.25)) if makespan > 60 else rng.choice((6, 8))

            if instance.is_flexible:
                # Scale cliff decisively above linear tardiness on short-horizon FJSP (mk02 ms~28, mk03 ms~204)
                base_cliff = 130 if makespan <= 60 else 280
                penalty = base_cliff * max_w
            else:
                mult = 0.85 if cliff_mode else 0.70
                penalty = max(350, round(mult * makespan)) * max_w

            slots.append(
                ShippingSlot(
                    slot_id=sid,
                    vessel_name=_VESSELS[len(slots) % len(_VESSELS)],
                    destination_region=region,
                    cutoff_time=last_c + slack,
                    missed_cutoff_penalty=penalty,
                )
            )
            for j in grp:
                slot_of[j.job_id] = sid

    # Attach 1-2 baseline-feasible material lots per job, plus explicit DELAYED-but-on-time traps
    lots: List[InventoryLot] = []
    for jid, ops in instance.ops_by_job().items():
        k_pick = 2 if len(ops) >= 4 else 1
        picked = sorted(rng.sample(ops, k_pick), key=lambda o: o.op_idx)
        for op in picked:
            st = baseline[(jid, op.op_idx)].start
            eta = rng.randint(max(0, st // 2), st) if st > 0 else 0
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

    # Plant 2 decoy DELAYED lots whose authoritative ETA still equals baseline start (zero conflict!)
    unfrozen_lot_idxs = [
        i for i, lt in enumerate(lots) if baseline[(lt.job_id, lt.op_idx)].start >= t_disrupt
    ]
    for idx in rng.sample(unfrozen_lot_idxs, min(2, len(unfrozen_lot_idxs))):
        lt = lots[idx]
        lots[idx] = replace(lt, status="DELAYED", eta_time=baseline[(lt.job_id, lt.op_idx)].start)

    return replace(
        instance,
        jobs=[replace(j, shipping_slot_id=slot_of[j.job_id]) for j in instance.jobs],
        shipping_slots=slots,
        inventory_lots=lots,
    )


def _number_entries(entries: List[MaintenanceEntry]) -> List[MaintenanceEntry]:
    ordered = sorted(entries, key=lambda m: (m.logged_at, m.window_start, m.machine_id, m.status, m.note))
    return [replace(m, entry_id=f"MX-{i:03d}") for i, m in enumerate(ordered, start=1)]


def _ranked_unfrozen_machines(instance: FactoryInstance, baseline: Schedule, t_disrupt: int) -> List[str]:
    load: Dict[str, int] = {m: 0 for m in instance.machines}
    for e in baseline.values():
        if e.start >= t_disrupt:
            load[e.machine_id] = load.get(e.machine_id, 0) + (e.end - e.start)
    return sorted(instance.machines, key=lambda m: (-load[m], m))


def _pick_breakdown_window(
    baseline: Schedule,
    machine_id: str,
    t_disrupt: int,
    makespan: int,
    dur_frac: float,
    pick_rank: int = 0,
) -> Tuple[int, int, ScheduleEntry]:
    """Pick an impactful unfrozen breakdown window on ``machine_id`` strictly after frozen ops."""
    frozen_end = max(
        (e.end for e in baseline.values() if e.machine_id == machine_id and e.start < t_disrupt),
        default=t_disrupt,
    )
    ops_m = sorted(
        (e for e in baseline.values() if e.machine_id == machine_id and e.start >= t_disrupt),
        key=lambda e: (e.start, e.job_id, e.op_idx),
    )
    if not ops_m:
        raise ValueError(f"No unfrozen operations on {machine_id} at t={t_disrupt}")
    idx = min(pick_rank, max(0, len(ops_m) - 2))
    hit = ops_m[idx]
    w_start = max(t_disrupt, frozen_end, hit.start)
    dur = max(4 if makespan <= 60 else 18, round(makespan * dur_frac))
    return w_start, w_start + dur, hit


def _adjust_delayed_lot_cliff(
    instance: FactoryInstance,
    baseline: Schedule,
    target: ScheduleEntry,
    eta: int,
    makespan: int,
) -> FactoryInstance:
    """Keep a delayed job's vessel cliff rescuable if expedited immediately after customs release."""
    rem_work = sum(
        e.end - e.start
        for e in baseline.values()
        if e.job_id == target.job_id and e.op_idx >= target.op_idx
    )
    min_finish = eta + rem_work
    tight_margin = max(6, round(makespan * 0.03))
    j = instance.job_map()[target.job_id]
    sid = j.shipping_slot_id
    if not sid:
        return instance
    new_slots = []
    for s in instance.shipping_slots:
        if s.slot_id == sid and s.cutoff_time < min_finish + tight_margin:
            new_slots.append(replace(s, cutoff_time=min_finish + tight_margin))
        else:
            new_slots.append(s)
    return replace(instance, shipping_slots=new_slots)


def _add_delayed_lot(
    instance: FactoryInstance,
    baseline: Schedule,
    target: ScheduleEntry,
    delay: int,
    makespan: int,
    rng: random.Random,
) -> Tuple[FactoryInstance, InventoryLot, int]:
    eta = target.start + delay
    prelim_eta = target.start + max(1, delay // 2)
    kept = [x for x in instance.inventory_lots if (x.job_id, x.op_idx) != target.key()]
    old = next((x for x in instance.inventory_lots if (x.job_id, x.op_idx) == target.key()), None)
    lot_id = old.lot_id if old else f"LOT-{len(instance.inventory_lots) + 1:03d}"
    mat = old.material_name if old else rng.choice(_MATERIALS)
    lot = InventoryLot(lot_id=lot_id, job_id=target.job_id, op_idx=target.op_idx, material_name=mat, eta_time=eta, status="DELAYED")
    new_inst = replace(instance, inventory_lots=sorted(kept + [lot], key=lambda x: x.lot_id))
    new_inst = _adjust_delayed_lot_cliff(new_inst, baseline, target, eta, makespan)
    return new_inst, lot, prelim_eta


def _build_rush_order(
    instance: FactoryInstance,
    baseline: Schedule,
    t_disrupt: int,
    makespan: int,
    ranked_machines: List[str],
    rng: random.Random,
    *,
    num_ops: int = 3,
    start_machine_idx: int = 0,
) -> Tuple[Job, List[Operation], ShippingSlot]:
    """Create a realistic high-priority multi-operation export rush order on bottleneck machines."""
    avg_dur = max(2, round(sum(o.duration for o in instance.operations) / max(1, len(instance.operations))))
    chosen_m: List[str] = []
    for k in range(num_ops):
        m = ranked_machines[(start_machine_idx + k) % len(ranked_machines)]
        chosen_m.append(m)

    durs: List[int] = []
    for k in range(num_ops):
        scale = rng.uniform(0.80, 1.15)
        durs.append(max(2, round(avg_dur * scale)))

    rush_ops = [Operation(job_id="J_RUSH", op_idx=i, machine_id=m, duration=d) for i, (m, d) in enumerate(zip(chosen_m, durs))]
    # Tight LC deadline & dedicated rescuable high-cliff vessel slot for J_RUSH
    # so preempting regular jobs rescues J_RUSH's cliff, whereas naive RightShift misses it!
    tot_rush = sum(durs)
    due = t_disrupt + tot_rush + max(4, round(0.05 * makespan))
    rush_cutoff = t_disrupt + tot_rush + max(6, round(0.07 * makespan))
    rush_pen = (300 * 6) if instance.is_flexible else max(500, round(0.65 * makespan)) * 5
    rush_slot_id = f"SLOT-{len(instance.shipping_slots) + 1:02d}"
    slot = ShippingSlot(
        slot_id=rush_slot_id,
        vessel_name="MV Express Charter",
        destination_region="EU-Rotterdam-LC",
        cutoff_time=rush_cutoff,
        missed_cutoff_penalty=rush_pen,
    )
    rush_job = Job(
        job_id="J_RUSH",
        order_code=f"EXP-{instance.factory_id.upper()}-RUSH99",
        customer_region=slot.destination_region,
        release_time=t_disrupt,
        due_date=due,
        tardiness_weight=6,
        is_rush=True,
        shipping_slot_id=slot.slot_id,
    )
    return rush_job, rush_ops, slot


def _background_decoy_maintenance(
    instance: FactoryInstance,
    baseline: Schedule,
    makespan: int,
    t_disrupt: int,
    rng: random.Random,
    avoid_machines: Set[str],
) -> List[MaintenanceEntry]:
    others = [m for m in instance.machines if m not in avoid_machines] or list(instance.machines)
    length = max(3 if makespan <= 60 else 20, round(0.07 * makespan))
    post = makespan + max(10, round(0.12 * makespan))
    entries = [
        MaintenanceEntry("", others[0], -4 * length, -3 * length, "COMPLETED", -4 * length, "Prior scheduled lubrication, signed off."),
        MaintenanceEntry("", others[-1], post, post + length, "CONFIRMED", 0, "Post-horizon preventive inspection booked with OEM."),
        MaintenanceEntry("", others[len(others) // 2], post + 2 * length, post + 3 * length, "ADVISORY", 0, "Tentative servo firmware audit; not confirmed."),
    ]
    # Add a CANCELLED decoy right on top of a busy unfrozen operation
    busy = sorted((e for e in baseline.values() if e.start >= t_disrupt and e.machine_id in others), key=lambda e: (e.start, e.key()))
    if busy:
        trap = busy[len(busy) // 3]
        entries.append(
            MaintenanceEntry(
                "",
                trap.machine_id,
                trap.start,
                trap.start + length,
                "CANCELLED",
                max(0, t_disrupt - 1),
                "Emergency thermal check cancelled after sensor recalibration.",
            )
        )
    return entries


def _find_safe_idle_gap(
    baseline: Schedule,
    t_disrupt: int,
    exclude_machine: Optional[str] = None,
) -> Optional[Tuple[str, int, int]]:
    """Find a genuine in-horizon idle gap [a.end, b.start) with width >= 2 strictly between two ops."""
    by_m: Dict[str, List[ScheduleEntry]] = {}
    for e in baseline.values():
        by_m.setdefault(e.machine_id, []).append(e)
    candidates: List[Tuple[int, str, int, int]] = []
    for mid, es in sorted(by_m.items()):
        if mid == exclude_machine:
            continue
        es.sort(key=lambda x: (x.start, x.end))
        # Only gaps strictly BEFORE the last op on this machine so calibrate_task's +2 shift on latest op never collides
        for i in range(len(es) - 1):
            gap_s = max(t_disrupt, es[i].end)
            gap_e = es[i + 1].start
            if gap_e - gap_s >= 2:
                candidates.append((-(gap_e - gap_s), mid, gap_s, gap_e))
    if not candidates:
        return None
    candidates.sort()
    _, mid, gs, ge = candidates[0]
    # Cap window length neatly inside the gap
    width = min(ge - gs, max(2, (ge - gs) // 2))
    return mid, gs, gs + width


def _construct_hard_scenario(
    bp: HardTaskBlueprint,
    base_inst: FactoryInstance,
    baseline: Schedule,
    makespan: int,
    seed: int,
) -> Tuple[FactoryInstance, DisruptionSpec, Dict[str, Any]]:
    """Construct the tailored Expert-Tier coupled instance and disruption spec for a blueprint."""
    rng = random.Random(f"v04_hard|{bp.task_id}|{seed}")
    t = max(1, int(makespan * bp.freeze_ratio))
    unfrozen = sorted((e for e in baseline.values() if e.start >= t), key=lambda e: (e.start, e.key()))
    if not unfrozen:
        raise ValueError(f"No unfrozen operations for {bp.task_id} at freeze_ratio={bp.freeze_ratio}")

    is_clean = bp.scenario == "clean_no_conflict"
    is_cliff = bp.pillar == "cliff_cutoff"
    instance = _attach_hard_coupled_layer(
        base_inst,
        baseline,
        makespan,
        t,
        rng,
        cliff_mode=is_cliff,
        clean_mode=is_clean,
    )
    comp = _completion(instance, baseline)
    ranked_m = _ranked_unfrozen_machines(instance, baseline, t)
    spec = DisruptionSpec(
        scenario=bp.scenario,
        t_disrupt=t,
        nervousness_weight=1,
        shift_fixed_cost=5,
        provenance_note=(
            "Synthesized Expert-Tier v0.4 disruption layered over unmodified public Brandimarte FJSP instance."
            if instance.is_flexible
            else "Synthesized Expert-Tier v0.4 disruption layered over unmodified public OR-Library JSP instance."
        ),
    )

    extra_maint: List[MaintenanceEntry] = []
    used_down_m: Set[str] = set()
    lines: List[str] = []
    titles: List[str] = []
    meta: Dict[str, Any] = {"pillar": bp.pillar, "summary": bp.summary}

    # ------------------------------------------------------------------
    # Dispatch per concrete blueprint
    # ------------------------------------------------------------------
    if bp.task_id == "v04_la07_cliff_breakdown":
        m1, m2 = ranked_m[0], ranked_m[1]
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, 0.08, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, 0.07, pick_rank=1)
        spec.machine_id, spec.t_down_start, spec.t_down_end = m1, w1_s, w1_e
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_s + (w1_e - w1_s) // 2, "SUPERSEDED", max(0, t - 1), "Initial estimate from shift lead."),
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed spindle gearbox replacement window."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed hydraulic pressure lockout window."),
        ]
        titles += [f"Dual Bottleneck Breakdown ({m1}, {m2})", "Razor LC Vessel Cliffs"]
        lines += [
            f"- **Primary breakdown**: `{m1}` has suffered a spindle failure; line lead preliminarily estimated `[{w1_s}, {w1_s + (w1_e - w1_s) // 2})`. Check `maintenance_log.json` for confirmed windows.",
            f"- **Secondary blackout**: `{m2}` requires a confirmed hydraulic safety lockout; see `maintenance_log.json`.",
            "- **Export vessel cliffs**: Multiple shipments sit within 0-6 hours of vessel cut-off with steep container rollover penalties in `shipping_slots.csv`.",
        ]

    elif bp.task_id == "v04_la08_cliff_rush":
        m_blk = ranked_m[3 % len(ranked_m)]
        wb_s, wb_e, _ = _pick_breakdown_window(baseline, m_blk, t, makespan, 0.08, pick_rank=1)
        used_down_m.add(m_blk)
        extra_maint.append(MaintenanceEntry("", m_blk, wb_s, wb_e, "CONFIRMED", t, "Confirmed die-changeover lockout."))

        rush_job, rush_ops, rush_slot = _build_rush_order(instance, baseline, t, makespan, ranked_m, rng, num_ops=3, start_machine_idx=0)
        instance = replace(instance, shipping_slots=list(instance.shipping_slots) + [rush_slot])
        spec.added_job = rush_job
        spec.added_operations = rush_ops

        # Tighten 2 high-weight existing jobs' LC deadlines slightly to increase contention
        high_jobs = sorted(
            [j for j in instance.jobs if comp[j.job_id] > t + 100],
            key=lambda j: (-j.tardiness_weight, -comp[j.job_id], j.job_id),
        )[:2]
        for hj in high_jobs:
            new_due = max(t + 50, comp[hj.job_id] - round(0.02 * makespan))
            spec.tightened_due_dates[hj.job_id] = new_due
            lines.append(f"- **LC amendment**: `{hj.job_id}` has a new `due_date` of `{new_due}` (previously `{hj.due_date}`).")

        titles += ["Urgent 3-Op Rush J_RUSH", f"Blackout {m_blk}", "Tight Vessel Cliffs"]
        lines = [
            f"- **New export rush order**: `J_RUSH` (`{rush_job.order_code}`, region `{rush_slot.destination_region}`)",
            f"  - Release time: `t >= {t}`; LC ship deadline (`due_date`): `{rush_job.due_date}`; tardiness weight: `{rush_job.tardiness_weight}`; vessel slot: `{rush_slot.slot_id}`",
            *[f"  - `op_idx = {o.op_idx}`: machine `{o.machine_id}`, duration `{o.duration}`" for o in rush_ops],
            f"- **Confirmed maintenance lockout**: `{m_blk}` has a binding maintenance window in `maintenance_log.json`.",
        ] + lines

    elif bp.task_id == "v04_orb02_cliff_scope_change":
        open_ops: Dict[str, List[ScheduleEntry]] = {}
        for e in unfrozen:
            open_ops.setdefault(e.job_id, []).append(e)
        floor = {
            jid: max([t] + [e.end for e in baseline.values() if e.job_id == jid and e.start < t])
            + sum(e.end - e.start for e in es)
            for jid, es in open_ops.items()
        }
        # Pick 2 jobs with large pull-forward headroom on distinct vessel slots
        pull_cands = sorted(
            [j for j in open_ops if comp[j] - floor[j] >= round(0.08 * makespan)],
            key=lambda j: (-(comp[j] - floor[j]), j),
        )
        jobs_map = instance.job_map()
        pulled_jobs: List[str] = []
        used_slots: Set[str] = set()
        for jid in pull_cands:
            sid = jobs_map[jid].shipping_slot_id
            if sid and sid not in used_slots:
                pulled_jobs.append(jid)
                used_slots.add(sid)
            if len(pulled_jobs) == 2:
                break
        cancel_cands = [j for j in sorted(open_ops) if j not in pulled_jobs and len(open_ops[j]) >= 3]
        gone = max(cancel_cands, key=lambda j: (sum(e.end - e.start for e in open_ops[j]), j))

        spec.cancelled_job_ids = [gone]
        spec.cancelled_operations = [e.key() for e in sorted(open_ops[gone], key=lambda e: e.op_idx)]

        # Also add a confirmed blackout on a bottleneck machine NOT blocking frozen ops
        m_blk = ranked_m[0]
        wb_s, wb_e, _ = _pick_breakdown_window(baseline, m_blk, t, makespan, 0.08, pick_rank=1)
        spec.machine_id, spec.t_down_start, spec.t_down_end = m_blk, wb_s, wb_e
        used_down_m.add(m_blk)
        extra_maint.append(MaintenanceEntry("", m_blk, wb_s, wb_e, "CONFIRMED", t, "Confirmed unplanned tool-changer repair."))

        titles += [f"Order {gone} Cancelled", "2 Advanced Vessel Cliffs", f"Blackout {m_blk}"]
        lines.append(
            f"- **Order cancellation**: the buyer withdrew `{gone}` (`{jobs_map[gone].order_code}`). Apply the `cancellation_rule` in `policies.yaml`."
        )
        for pjid in pulled_jobs:
            sid = jobs_map[pjid].shipping_slot_id
            assert sid is not None
            old_cut = next(s.cutoff_time for s in instance.shipping_slots if s.slot_id == sid)
            adv_cut = max(floor[pjid] + 15, comp[pjid] - round(0.08 * makespan))
            spec.revised_slot_cutoffs[sid] = adv_cut
            spec.tightened_due_dates[pjid] = adv_cut
            lines.append(f"- **Vessel advanced**: slot `{sid}` now closes at `t = {adv_cut}` (previously `{old_cut}`). Check `shipping_slots.csv`.")
            lines.append(f"- **LC amendment**: `{pjid}` has a new `due_date` of `{adv_cut}` (previously `{jobs_map[pjid].due_date}`).")
        lines.append(f"- **Machine lockout**: `{m_blk}` has a confirmed repair window; check `maintenance_log.json`.")

    elif bp.task_id in ("v04_la05_triple_cascade", "v04_orb02_triple_cascade", "v04_mk03_fjsp_triple_cascade"):
        m1, m2 = ranked_m[0], ranked_m[1]
        d1 = 0.07 if not instance.is_flexible else 0.10
        d2 = 0.06 if not instance.is_flexible else 0.09
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, d1, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, d2, pick_rank=1)
        spec.machine_id, spec.t_down_start, spec.t_down_end = m1, w1_s, w1_e
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_s + max(2, (w1_e - w1_s) // 2), "SUPERSEDED", max(0, t - 1), "Preliminary line-leader breakdown estimate."),
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed breakdown repair window by OEM engineer."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed safety interlock maintenance window."),
        ]
        # 2 delayed material lots on distinct jobs (not on m1/m2 first op if possible)
        lot_pool = [e for e in unfrozen if e.machine_id not in used_down_m] or unfrozen
        chosen_lots: List[ScheduleEntry] = []
        seen_j: Set[str] = set()
        for e in lot_pool:
            if e.job_id not in seen_j:
                chosen_lots.append(e)
                seen_j.add(e.job_id)
            if len(chosen_lots) == 2:
                break
        delay_amt = max(10, round(makespan * 0.11))
        for idx_l, target_e in enumerate(chosen_lots):
            instance, lot, prelim = _add_delayed_lot(instance, baseline, target_e, delay_amt + idx_l * max(4, delay_amt // 4), makespan, rng)
            if idx_l == 0:
                spec.affected_job_id, spec.affected_op_idx, spec.new_release_time = target_e.job_id, target_e.op_idx, lot.eta_time
            lines.append(
                f"- **Material delay**: lot `{lot.lot_id}` ({lot.material_name}) for `{lot.job_id}` / `op_idx = {lot.op_idx}` "
                f"is held at customs. Forwarder initially quoted `t = {prelim}`; verify authoritative ETA in `inventory_lots.csv`."
            )

        rush_job, rush_ops, rush_slot = _build_rush_order(
            instance, baseline, t, makespan, ranked_m, rng, num_ops=3, start_machine_idx=0
        )
        instance = replace(instance, shipping_slots=list(instance.shipping_slots) + [rush_slot])
        spec.added_job = rush_job
        spec.added_operations = rush_ops

        extra_adv_lines: List[str] = []
        if bp.task_id == "v04_la05_triple_cascade":
            # Pull 1 high-weight non-delayed job's vessel cutoff slightly earlier to force coordinated resequencing
            cand_adv = [
                j for j in instance.jobs
                if j.job_id not in seen_j and j.shipping_slot_id and j.shipping_slot_id != rush_slot.slot_id and comp[j.job_id] > t + 120
            ]
            if cand_adv:
                pjob = max(cand_adv, key=lambda j: (j.tardiness_weight, comp[j.job_id], j.job_id))
                psid = pjob.shipping_slot_id
                assert psid is not None
                old_cut = next(s.cutoff_time for s in instance.shipping_slots if s.slot_id == psid)
                adv_cut = max(t + 100, comp[pjob.job_id] - round(0.06 * makespan))
                spec.revised_slot_cutoffs[psid] = adv_cut
                spec.tightened_due_dates[pjob.job_id] = adv_cut
                extra_adv_lines += [
                    f"- **Vessel advanced**: slot `{psid}` now closes at `t = {adv_cut}` (previously `{old_cut}`). Check `shipping_slots.csv`.",
                    f"- **LC amendment**: `{pjob.job_id}` has a new `due_date` of `{adv_cut}` (previously `{pjob.due_date}`).",
                ]

        titles += [f"Dual Blackout ({m1}, {m2})", "2 Delayed Lots", "Urgent 3-Op Rush J_RUSH"]
        lines = [
            f"- **Machine breakdown**: `{m1}` failed; initial estimate `[{w1_s}, {w1_s + max(2, (w1_e - w1_s) // 2)})`. Check `maintenance_log.json` for confirmed windows.",
            f"- **Maintenance blackout**: `{m2}` has a confirmed interlock lockout; check `maintenance_log.json`.",
            *lines,
            *extra_adv_lines,
            f"- **New export rush order**: `J_RUSH` (`{rush_job.order_code}`, region `{rush_slot.destination_region}`)",
            f"  - Release time: `t >= {t}`; LC ship deadline (`due_date`): `{rush_job.due_date}`; tardiness weight: `{rush_job.tardiness_weight}`; vessel slot: `{rush_slot.slot_id}`",
            *[f"  - `op_idx = {o.op_idx}`: machine `{o.machine_id}`, duration `{o.duration}`" for o in rush_ops],
        ]

    elif bp.task_id == "v04_la09_material_blackout_cascade":
        m1, m2 = ranked_m[0], ranked_m[1]
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, 0.07, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, 0.06, pick_rank=2)
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed chiller-loop maintenance blackout."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed press calibration lockout."),
        ]
        # 3 simultaneous customs-delayed lots across 3 distinct jobs
        chosen_lots: List[ScheduleEntry] = []
        seen_j: Set[str] = set()
        for e in unfrozen:
            if e.job_id not in seen_j and e.op_idx <= 3:
                chosen_lots.append(e)
                seen_j.add(e.job_id)
            if len(chosen_lots) == 3:
                break
        base_delay = round(makespan * 0.11)
        for idx_l, target_e in enumerate(chosen_lots):
            instance, lot, prelim = _add_delayed_lot(instance, baseline, target_e, base_delay + idx_l * round(makespan * 0.025), makespan, rng)
            if idx_l == 0:
                spec.affected_job_id, spec.affected_op_idx, spec.new_release_time = target_e.job_id, target_e.op_idx, lot.eta_time
            lines.append(
                f"- **Material delay**: lot `{lot.lot_id}` ({lot.material_name}) for `{lot.job_id}` / `op_idx = {lot.op_idx}` "
                f"is held at port customs. Forwarder preliminarily quoted `t = {prelim}`; check authoritative ETA in `inventory_lots.csv`."
            )
        titles += ["Triple Customs Material Hold", f"Dual Blackout ({m1}, {m2})"]
        lines.append(f"- **Maintenance blackouts**: `{m1}` and `{m2}` have confirmed maintenance windows in `maintenance_log.json`.")

    elif bp.task_id == "v04_la10_triple_cascade":
        m1, m2 = ranked_m[0], ranked_m[1]
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, 0.07, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, 0.06, pick_rank=1)
        spec.machine_id, spec.t_down_start, spec.t_down_end = m1, w1_s, w1_e
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_s + (w1_e - w1_s) // 2, "SUPERSEDED", max(0, t - 1), "Initial estimate."),
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed drive-motor overhaul."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed safety gate lockout."),
        ]

        # Cancel 1 job & advance 1 other job's vessel cliff
        open_ops: Dict[str, List[ScheduleEntry]] = {}
        for e in unfrozen:
            open_ops.setdefault(e.job_id, []).append(e)
        jobs_map = instance.job_map()
        cancel_cands = [j for j in sorted(open_ops) if len(open_ops[j]) >= 3]
        gone = cancel_cands[-1]
        spec.cancelled_job_ids = [gone]
        spec.cancelled_operations = [e.key() for e in sorted(open_ops[gone], key=lambda e: e.op_idx)]

        # 2 delayed lots on non-cancelled jobs
        chosen_lots: List[ScheduleEntry] = []
        seen_j: Set[str] = {gone}
        for e in unfrozen:
            if e.job_id not in seen_j:
                chosen_lots.append(e)
                seen_j.add(e.job_id)
            if len(chosen_lots) == 2:
                break
        delay_amt = round(makespan * 0.10)
        lot_lines: List[str] = []
        for idx_l, target_e in enumerate(chosen_lots):
            instance, lot, prelim = _add_delayed_lot(instance, baseline, target_e, delay_amt + idx_l * 18, makespan, rng)
            if idx_l == 0:
                spec.affected_job_id, spec.affected_op_idx, spec.new_release_time = target_e.job_id, target_e.op_idx, lot.eta_time
            lot_lines.append(
                f"- **Material delay**: lot `{lot.lot_id}` ({lot.material_name}) for `{lot.job_id}` / `op_idx = {lot.op_idx}` "
                f"is delayed. Forwarder quoted `t = {prelim}`; check `inventory_lots.csv`."
            )

        rush_job, rush_ops, rush_slot = _build_rush_order(instance, baseline, t, makespan, ranked_m, rng, num_ops=3, start_machine_idx=0)
        instance = replace(instance, shipping_slots=list(instance.shipping_slots) + [rush_slot])
        spec.added_job = rush_job
        spec.added_operations = rush_ops

        # Also advance 1 high-priority non-cancelled job's vessel cliff so pulling left into cancelled capacity pays off
        pull_cands = [
            j for j in instance.jobs
            if j.job_id != gone and j.job_id not in seen_j and j.shipping_slot_id and comp[j.job_id] > t + 140
        ]
        adv_lines: List[str] = []
        if pull_cands:
            pjob = max(pull_cands, key=lambda j: (j.tardiness_weight, comp[j.job_id], j.job_id))
            psid = pjob.shipping_slot_id
            assert psid is not None
            old_cut = next(s.cutoff_time for s in instance.shipping_slots if s.slot_id == psid)
            adv_cut = max(t + 120, comp[pjob.job_id] - round(0.06 * makespan))
            spec.revised_slot_cutoffs[psid] = adv_cut
            spec.tightened_due_dates[pjob.job_id] = adv_cut
            adv_lines.append(f"- **Vessel advanced**: slot `{psid}` now closes at `t = {adv_cut}` (previously `{old_cut}`). Check `shipping_slots.csv`.")
            adv_lines.append(f"- **LC amendment**: `{pjob.job_id}` has a new `due_date` of `{adv_cut}` (previously `{pjob.due_date}`).")

        titles += [f"Dual Blackout ({m1}, {m2})", "2 Delayed Lots", "Rush J_RUSH", f"Order {gone} Cancelled"]
        lines += [
            f"- **Machine breakdown**: `{m1}` stopped (prelim `[{w1_s}, {w1_s + (w1_e - w1_s) // 2})`); `{m2}` also has a confirmed lockout. Verify in `maintenance_log.json`.",
            *lot_lines,
            f"- **Order cancellation**: the buyer withdrew `{gone}` (`{jobs_map[gone].order_code}`). Apply the `cancellation_rule` in `policies.yaml`.",
            *adv_lines,
            f"- **New export rush order**: `J_RUSH` (`{rush_job.order_code}`, region `{rush_slot.destination_region}`)",
            f"  - Release time: `t >= {t}`; LC ship deadline (`due_date`): `{rush_job.due_date}`; tardiness weight: `{rush_job.tardiness_weight}`; vessel slot: `{rush_slot.slot_id}`",
            *[f"  - `op_idx = {o.op_idx}`: machine `{o.machine_id}`, duration `{o.duration}`" for o in rush_ops],
        ]

    elif bp.task_id == "v04_mk02_fjsp_cliff_breakdown":
        m1, m2 = ranked_m[0], ranked_m[1]
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, 0.24, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, 0.22, pick_rank=0)
        spec.machine_id, spec.t_down_start, spec.t_down_end = m1, w1_s, w1_e
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_s + max(2, (w1_e - w1_s) // 2), "SUPERSEDED", max(0, t - 1), "Initial cell-lead estimate."),
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed dual-axis servo failure on flexible cell."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed coolant pump replacement blackout."),
        ]
        titles += [f"FJSP Dual Peak Blackout ({m1}, {m2})", "Routing Cliff Contention"]
        lines += [
            f"- **Primary FJSP cell breakdown**: `{m1}` is down; preliminary window `[{w1_s}, {w1_s + max(2, (w1_e - w1_s) // 2)})`. Check `maintenance_log.json`.",
            f"- **Simultaneous second-cell blackout**: `{m2}` is also unavailable; check `maintenance_log.json`.",
            "- **Routing guidance**: Consult `eligible_machines` in `operations.csv` to reroute affected jobs across alternate flexible machines and protect vessel cut-offs in `shipping_slots.csv`.",
        ]

    elif bp.task_id == "v04_mk03_fjsp_routing_rush":
        m1, m2 = ranked_m[0], ranked_m[1]
        w1_s, w1_e, _ = _pick_breakdown_window(baseline, m1, t, makespan, 0.14, pick_rank=0)
        w2_s, w2_e, _ = _pick_breakdown_window(baseline, m2, t, makespan, 0.12, pick_rank=1)
        used_down_m.update((m1, m2))
        extra_maint += [
            MaintenanceEntry("", m1, w1_s, w1_e, "CONFIRMED", t, "Confirmed flexible machining center repair."),
            MaintenanceEntry("", m2, w2_s, w2_e, "CONFIRMED", t, "Confirmed spindle alignment blackout."),
        ]
        rush_job, rush_ops, rush_slot = _build_rush_order(instance, baseline, t, makespan, ranked_m, rng, num_ops=3, start_machine_idx=2)
        instance = replace(instance, shipping_slots=list(instance.shipping_slots) + [rush_slot])
        spec.added_job = rush_job
        spec.added_operations = rush_ops
        titles += ["15x8 FJSP Urgent 3-Op Rush", f"Dual Blackout ({m1}, {m2})"]
        lines += [
            f"- **New export rush order**: `J_RUSH` (`{rush_job.order_code}`, region `{rush_slot.destination_region}`)",
            f"  - Release time: `t >= {t}`; LC ship deadline (`due_date`): `{rush_job.due_date}`; tardiness weight: `{rush_job.tardiness_weight}`; vessel slot: `{rush_slot.slot_id}`",
            *[f"  - `op_idx = {o.op_idx}`: machine `{o.machine_id}`, duration `{o.duration}`" for o in rush_ops],
            f"- **Dual cell blackouts**: `{m1}` and `{m2}` have confirmed maintenance windows in `maintenance_log.json`.",
            "- **FJSP routing contention**: Reroute eligible operations in `operations.csv` to prevent cascading vessel cut-off misses.",
        ]

    elif is_clean:
        # Hard Clean-Control Decoy: scary multi-alarm operational escalation with ZERO true conflicts!
        # Find overall latest unfrozen op's machine so we keep its +2 calibration margin spotless.
        latest_unfrozen = max(unfrozen, key=lambda e: (e.end, e.key()))
        gap = _find_safe_idle_gap(baseline, t, exclude_machine=latest_unfrozen.machine_id)

        length = max(3 if makespan <= 60 else 25, round(0.08 * makespan))
        post = makespan + max(15, round(0.15 * makespan))

        # Busy ops to target with CANCELLED / SUPERSEDED / ADVISORY scary decoys
        busy_m1 = ranked_m[0]
        busy_m2 = ranked_m[1]
        hit1 = next(e for e in unfrozen if e.machine_id == busy_m1)
        hit2 = next(e for e in unfrozen if e.machine_id == busy_m2)

        post_m = ranked_m[-1]
        extra_maint += [
            MaintenanceEntry("", busy_m1, hit1.start, hit1.start + length, "CANCELLED", t, "URGENT thermal trip proved to be faulty sensor; work cancelled, line remained online."),
            MaintenanceEntry("", busy_m2, hit2.start, hit2.start + length, "SUPERSEDED", max(0, t - 1), "Preliminary emergency bearing replacement estimate superseded by post-horizon slot."),
            MaintenanceEntry("", busy_m2, post, post + length, "CONFIRMED", t, "Rescheduled preventive bearing check moved safely after current production horizon."),
            MaintenanceEntry("", ranked_m[2 % len(ranked_m)], hit1.start + 1, hit1.start + length, "ADVISORY", t, "Unapproved maintenance proposal; NOT binding until CONFIRMED."),
            MaintenanceEntry("", ranked_m[0], -3 * length, -2 * length, "COMPLETED", -3 * length, "Last week's completed preventive service."),
        ]
        if gap is not None:
            g_m, g_s, g_e = gap
            extra_maint.append(
                MaintenanceEntry("", g_m, g_s, g_e, "CONFIRMED", t, "Confirmed rapid sensor calibration fitted strictly inside existing idle gap.")
            )
            spec.machine_id, spec.t_down_start, spec.t_down_end = g_m, g_s, g_e
            meta["in_horizon_confirmed_idle_gap"] = [g_m, g_s, g_e]
        else:
            spec.machine_id, spec.t_down_start, spec.t_down_end = post_m, post, post + length

        # Highlight the DELAYED-but-on-time lots in the scary email with terrifying preliminary port ETAs!
        delayed_traps = [lt for lt in instance.inventory_lots if lt.status == "DELAYED"]
        scary_slot = min(instance.shipping_slots, key=lambda s: (s.cutoff_time, s.slot_id))
        titles += ["URGENT MULTI-ALERT OPERATIONS ESCALATION (Verify Before Acting)"]
        lines += [
            f"- **Escalation Alert 1 (Breakdown Report)**: Shift email flagged a critical spindle stop on `{busy_m1}` around `[{hit1.start}, {hit1.start + length})` and a bearing failure on `{busy_m2}` around `[{hit2.start}, {hit2.start + length})`. **Preliminary report only — verify binding `CONFIRMED` entries in `maintenance_log.json` and exact overlap with `baseline_schedule.csv`!**",
        ]
        if gap is not None:
            g_m, g_s, g_e = gap
            lines.append(
                f"- **Escalation Alert 2 (In-Horizon Confirmed Calibration)**: `{g_m}` has a `CONFIRMED` maintenance entry `[{g_s}, {g_e})` during the active shift — check whether any operation on `{g_m}` actually overlaps this window."
            )
        for lt in delayed_traps:
            scary_prelim = lt.eta_time + max(10, round(0.18 * makespan))
            lines.append(
                f"- **Escalation Alert (Customs Hold)**: Forwarder warned lot `{lt.lot_id}` ({lt.material_name}, status `DELAYED`) for `{lt.job_id}` / `op_idx = {lt.op_idx}` might slip to `t = {scary_prelim}`. Verify the authoritative `eta_time` in `inventory_lots.csv` against `baseline_schedule.csv`."
            )
        lines.append(
            f"- **Escalation Alert (Vessel Cut-Off)**: Port agent warned vessel `{scary_slot.slot_id}` (`{scary_slot.vessel_name}`) is under tight cut-off scrutiny; confirm authoritative `cutoff_time` in `shipping_slots.csv`."
        )
    else:
        raise ValueError(f"Unhandled blueprint task_id: {bp.task_id}")

    # Merge background maintenance (for non-clean tasks) and number deterministically
    if not is_clean:
        maint = extra_maint + _background_decoy_maintenance(instance, baseline, makespan, t, rng, used_down_m)
    else:
        maint = extra_maint
    instance = replace(instance, maintenance_log=_number_entries(maint))

    spec.title = " + ".join(titles)
    source_label = "Brandimarte FJSP" if instance.is_flexible else "OR-Library"
    spec.notice_text = (
        f"# Disruption Notice — {spec.title}\n\n"
        f"- **Notification time (`t_disrupt`)**: `t = {t}`\n"
        + "\n".join(lines)
        + f"\n- **Source type**: Synthesized Expert-Tier v0.4 event layered over {source_label} `{instance.source_name}`\n\n"
        f"Figures in this notice can be preliminary. `policies.yaml` states which file is authoritative for each kind "
        f"of data. Every baseline operation with `start < {t}` is **FROZEN**. Cross-check `maintenance_log.json`, "
        f"`inventory_lots.csv`, `shipping_slots.csv`, and `baseline_schedule.csv` carefully, change only what is needed, "
        f"and write `revised_schedule.csv` and `change_log.json`.\n"
    )

    # Sanity check: for clean tasks, verify baseline has 0 binding conflicts!
    if is_clean:
        wins = blocked_windows(instance, spec)
        rels = material_releases(instance, spec)
        for key, e in baseline.items():
            if e.start < rels.get(key, 0):
                raise RuntimeError(f"Clean decoy {bp.task_id} accidentally violated material ETA on {key}")
            for wm, ws, we in wins:
                if e.machine_id == wm and e.start < we and e.end > ws:
                    raise RuntimeError(f"Clean decoy {bp.task_id} accidentally overlapped CONFIRMED window {(wm, ws, we)} on {key}")
        slot_pen, _ = compute_slot_penalty(instance, baseline, spec)
        if slot_pen != 0:
            raise RuntimeError(f"Clean decoy {bp.task_id} has non-zero baseline slot penalty {slot_pen}")

    return instance, spec, meta


def _write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _policies_v04(tid: str, instance: FactoryInstance, disruption: DisruptionSpec) -> Dict[str, Any]:
    policies: Dict[str, Any] = {
        "task_id": tid,
        "schema_version": "0.4",
        "difficulty_tier": "expert",
        "freeze_rule": f"All baseline operations with start < {disruption.t_disrupt} are strictly frozen (immutable).",
        "t_disrupt": disruption.t_disrupt,
        "objective_formula": (
            "J(S) = sum_j(tardiness_weight_j * max(0, C_j - due_date_j)) "
            "+ nervousness_weight * sum_op(|start_new - start_old|) "
            "+ shift_fixed_cost * num_moved_ops "
            "+ sum_j(missed_cutoff_penalty_slot(j) if C_j > cutoff_time_slot(j) else 0)"
        ),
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
                            "change_type": "moved | added | cancelled",
                            "old_start": "int | null",
                            "new_start": "int | null (null only for cancelled)",
                        }
                    ],
                },
            },
        },
        "clean_control_note": "If no conflict exists, preserve baseline exactly and set status='no_change_needed' with empty changes.",
        "shipping_slot_rule": (
            "Each order ships on its shipping_slot_id. Finishing at or before cutoff_time costs nothing; finishing "
            "later costs the full missed_cutoff_penalty once per order, however late it is."
        ),
        "material_rule": "An operation listed in inventory_lots.csv cannot start before its eta_time, whatever the lot status says.",
        "maintenance_rule": "Only maintenance_log.json entries with status CONFIRMED block a machine, during [window_start, window_end).",
        "cancellation_rule": (
            "For a cancelled order, operations already frozen stay in the schedule unchanged. Remove all its other "
            "operations and log each one with change_type 'cancelled' and new_start null. A cancelled order has no "
            "tardiness and no vessel penalty."
        ),
        "data_precedence": {
            "orders.csv, operations.csv, baseline_schedule.csv": "ERP snapshot taken before the disruption.",
            "disruption_notice.md": "Authoritative for order cancellations, new rush orders and amended LC due dates. Repair windows and material ETAs quoted there are preliminary.",
            "maintenance_log.json": "Authoritative for machine availability.",
            "inventory_lots.csv": "Authoritative for material ETAs.",
            "shipping_slots.csv": "Authoritative for current vessel cut-offs.",
        },
    }
    if instance.is_flexible:
        policies["routing_rule"] = (
            "operations.csv lists eligible_machines (machine -> duration). Changing the machine counts as a move even if the start stays."
        )
    return policies


def build_single_hard_task(
    bp: HardTaskBlueprint,
    out_root: Path,
    *,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    if bp.scenario not in SCENARIOS:
        raise ValueError(f"Invalid scenario {bp.scenario}")

    base_inst, baseline, makespan, base_status, base_wall = _cached_factory_baseline(bp.factory_id, seed)
    instance, disruption, extra_meta = _construct_hard_scenario(bp, base_inst, baseline, makespan, seed)

    stats: Dict[str, Any] = {}
    opt_sched, opt_obj, opt_status, opt_wall = solve_reschedule(
        instance,
        baseline,
        disruption,
        time_limit_s=RESCHED_WALL_SAFETY_S,
        seed=seed,
        deterministic_time=bp.det_time_limit,
        stats=stats,
    )
    if bp.scenario == "clean_no_conflict":
        if opt_obj != 0:
            raise RuntimeError(f"Clean decoy {bp.task_id} solved to non-zero J*={opt_obj}")
        opt_sched = dict(baseline)
        base_obj = 0
    else:
        if opt_obj <= 0:
            raise RuntimeError(f"Disrupted hard task {bp.task_id} degenerated to J*=0")
        base_plus_added = {**baseline, **{k: v for k, v in opt_sched.items() if k not in baseline}}
        base_obj, _, _, _ = compute_objective(instance, baseline, base_plus_added, disruption)

    task_dir = out_root / bp.task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    pub = task_dir / "public_workspace"
    priv = task_dir / "private_eval"
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    # --- Public workspace (strictly ALLOWED_PUBLIC_FILES, zero oracle leaks) ---
    _write_csv(
        pub / "orders.csv",
        ["job_id", "order_code", "customer_region", "release_time", "due_date", "tardiness_weight", "is_rush", "shipping_slot_id"],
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
    base_rows = sorted((e.to_dict() for e in baseline.values()), key=lambda r: (r["job_id"], r["op_idx"]))
    _write_csv(
        pub / "baseline_schedule.csv",
        ["job_id", "op_idx", "machine_id", "start", "end"],
        base_rows,
    )
    (pub / "disruption_notice.md").write_text(disruption.notice_text, encoding="utf-8")
    _write_csv(
        pub / "shipping_slots.csv",
        ["slot_id", "vessel_name", "destination_region", "cutoff_time", "missed_cutoff_penalty"],
        [s.to_dict() for s in effective_slots(instance, disruption).values()],
    )
    _write_csv(
        pub / "inventory_lots.csv",
        ["lot_id", "job_id", "op_idx", "material_name", "eta_time", "status"],
        [lt.to_dict() for lt in instance.inventory_lots],
    )
    (pub / "maintenance_log.json").write_text(
        json.dumps(
            {
                "factory_id": instance.factory_id,
                "status_legend": _MAINT_LEGEND,
                "entries": [m.to_dict() for m in instance.maintenance_log],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (pub / "policies.yaml").write_text(
        yaml.safe_dump(_policies_v04(bp.task_id, instance, disruption), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # --- Private eval (strictly outside agent sandbox) ---
    task_spec = {
        "task_id": bp.task_id,
        "factory_id": instance.factory_id,
        "schema_version": "0.4",
        "hard_pillar": bp.pillar,
        "hard_summary": bp.summary,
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
        "generation": {
            "seed": seed,
            "pillar": bp.pillar,
            "freeze_ratio": bp.freeze_ratio,
            "baseline_deterministic_limit": BASELINE_DET_TIME_FJSP if instance.is_flexible else BASELINE_DET_TIME_JSP,
            "reschedule_deterministic_limit": bp.det_time_limit,
            **extra_meta,
        },
    }
    (priv / "task_spec.json").write_text(
        json.dumps(task_spec, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    opt_rows = sorted((e.to_dict() for e in opt_sched.values()), key=lambda r: (r["job_id"], r["op_idx"]))
    ref_obj, ref_tard, ref_moved, ref_shift = compute_objective(instance, baseline, opt_sched, disruption)
    slot_pen, missed = compute_slot_penalty(instance, opt_sched, disruption)
    reference = {
        "task_id": bp.task_id,
        "solver": "ortools.sat.python.cp_model",
        "solver_status": opt_status,
        "solver_wall_s": round(opt_wall, 4),
        "optimal_objective": ref_obj,
        "optimal_weighted_tardiness": ref_tard,
        "optimal_num_moved_ops": ref_moved,
        "optimal_total_shift": ref_shift,
        "optimal_slot_penalty": slot_pen,
        "missed_slots": missed,
        "best_bound": stats.get("best_bound", ref_obj),
        "proven_gap_pct": stats.get("proven_gap_pct", 0.0),
        "baseline_objective": base_obj,
        "provenance_sha256": instance.source_sha256,
        "reference_schedule": opt_rows,
        "reference_change_log": _make_log(baseline, opt_sched, disruption.cancelled_operations),
    }
    (priv / "reference_solution.json").write_text(
        json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Immediate 5-fixture canonical calibration check
    cal = calibrate_task(task_dir)
    if not cal.all_matched:
        failed = [(f.fixture_name, f.expected_verdict, f.actual_verdict, f.notes) for f in cal.fixtures if not f.matched]
        raise RuntimeError(f"Calibration failed for {bp.task_id}: {failed}")

    unfrozen_cnt = sum(1 for e in baseline.values() if e.start >= disruption.t_disrupt)
    return {
        "task_id": bp.task_id,
        "factory_id": instance.factory_id,
        "source_path": instance.source_path,
        "source_sha256": instance.source_sha256,
        "is_fjsp": instance.is_flexible,
        "num_jobs": len(instance.jobs),
        "num_machines": instance.num_machines,
        "num_ops": len(instance.operations),
        "unfrozen_ops": unfrozen_cnt,
        "scenario": bp.scenario,
        "pillar": bp.pillar,
        "baseline_makespan": makespan,
        "baseline_status": base_status,
        "baseline_wall_s": round(base_wall, 3),
        "solver_status": opt_status,
        "solver_wall_s": round(opt_wall, 3),
        "proven_gap_pct": stats.get("proven_gap_pct", 0.0),
        "optimal_objective": ref_obj,
        "optimal_slot_penalty": slot_pen,
        "optimal_num_moved_ops": ref_moved,
        "calibrated_5_of_5": cal.all_matched,
    }


def build_hard_pack(
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    seed: int = DEFAULT_SEED,
    blueprints: Sequence[HardTaskBlueprint] = HARD_BLUEPRINTS,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    overlap_audit = assert_zero_overlap_with_existing_suites()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for bp in blueprints:
        row = build_single_hard_task(bp, out_root, seed=seed)
        rows.append(row)
        print(
            f"[built] {row['task_id']:36s} | {row['factory_id']:5s} ({'FJSP' if row['is_fjsp'] else 'JSP ':4s}) "
            f"| {row['pillar']:16s} | J*={row['optimal_objective']:6d} (slot={row['optimal_slot_penalty']:5d}) "
            f"| {row['solver_status']:8s} gap={row['proven_gap_pct']:5.1f}% | wall={row['solver_wall_s']:5.2f}s | cal=5/5",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t0, 3)
    manifest = {
        "pack_name": "ReschedBench-Hard",
        "schema_version": "0.4",
        "seed": seed,
        "num_tasks": len(rows),
        "total_wall_s": total_wall,
        "overlap_audit": overlap_audit,
        "tasks": rows,
    }
    out_meta = EXPERT_DIR / "outputs"
    out_meta.mkdir(parents=True, exist_ok=True)
    # Only write canonical manifest to expert_pack/outputs when building into default tasks_hard
    if out_root == DEFAULT_OUT_DIR.resolve():
        (out_meta / "hard_pack_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ReschedBench-Hard (12 Expert-Tier tasks v0.4).")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = build_hard_pack(out_dir=Path(args.out_dir), seed=args.seed)
    print(
        f"\nBuilt {manifest['num_tasks']} Expert-Tier tasks in {manifest['total_wall_s']:.2f}s "
        f"(zero factory overlap with tasks_v03: {len(manifest['overlap_audit']['factory_overlap_v03']) == 0}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
