"""Multi-heuristic non-cheating Baseline Solver Zoo for ReschedBench.

STRICT ANTI-CHEAT GUARANTEE:
- Zero imports of ``ortools`` anywhere in this module (neither top-level nor lazy).
- All 4 baseline solvers read strictly from a copied ``public_workspace/`` directory
  and never touch ``private_eval/`` or reference answers.
- External verification in ``evaluate_zoo()`` delegates to ``resched_bench.verifier``
  only AFTER each solver writes its deliverables into an isolated temp workspace.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

OpKey = Tuple[str, int]
SchedMap = Dict[OpKey, Dict[str, Any]]


@dataclass
class PublicProblem:
    task_id: str
    t_disrupt: int
    nervousness_weight: int
    shift_fixed_cost: int
    schema_version: str
    machines: List[str]
    orders: Dict[str, Dict[str, Any]]
    operations: Dict[OpKey, Dict[str, Any]]
    baseline: SchedMap
    slots: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    material_etas: Dict[OpKey, int] = field(default_factory=dict)
    blocked_windows: List[Tuple[str, int, int]] = field(default_factory=list)
    cancelled_jobs: Set[str] = field(default_factory=set)
    cancelled_ops: Set[OpKey] = field(default_factory=set)
    added_job: Optional[Dict[str, Any]] = None
    added_ops: List[Dict[str, Any]] = field(default_factory=list)
    amended_dues: Dict[str, int] = field(default_factory=dict)

    @property
    def frozen_keys(self) -> Set[OpKey]:
        return {k for k, e in self.baseline.items() if e["start"] < self.t_disrupt}

    @property
    def is_flexible(self) -> bool:
        return any(len(op["eligible_machines"]) > 1 for op in self.operations.values())


# ---------------------------------------------------------------------------
# Strictly public-workspace parser (never reads private_eval/)
# ---------------------------------------------------------------------------


def load_public_problem(workspace_dir: Path | str) -> PublicProblem:
    ws = Path(workspace_dir)
    policies = yaml.safe_load((ws / "policies.yaml").read_text(encoding="utf-8")) or {}
    notice = (ws / "disruption_notice.md").read_text(encoding="utf-8")
    machines_data = json.loads((ws / "machines.json").read_text(encoding="utf-8"))
    machines = [m["machine_id"] for m in machines_data.get("machines", [])]

    schema_version = str(policies.get("schema_version", "0.2"))
    t_disrupt = int(policies.get("t_disrupt", 0))
    nerv_w = int(policies.get("nervousness_weight", 1))
    shift_c = int(policies.get("shift_fixed_cost", 5))

    # Orders
    orders: Dict[str, Dict[str, Any]] = {}
    with (ws / "orders.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            jid = (row.get("job_id") or "").strip()
            if not jid:
                continue
            orders[jid] = {
                "job_id": jid,
                "release_time": int(row.get("release_time", 0)),
                "due_date": int(row["due_date"]),
                "tardiness_weight": int(row["tardiness_weight"]),
                "is_rush": str(row.get("is_rush", "false")).strip().lower() in ("true", "1", "yes"),
                "shipping_slot_id": (row.get("shipping_slot_id") or "").strip() or None,
            }

    # Operations (supports optional FJSP eligible_machines JSON column)
    operations: Dict[OpKey, Dict[str, Any]] = {}
    with (ws / "operations.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            jid = row["job_id"].strip()
            idx = int(row["op_idx"])
            mid = row["machine_id"].strip()
            dur = int(row["duration"])
            raw_el = (row.get("eligible_machines") or "").strip()
            if raw_el:
                eligible = {str(k): int(v) for k, v in json.loads(raw_el).items()}
            else:
                eligible = {mid: dur}
            operations[(jid, idx)] = {
                "job_id": jid,
                "op_idx": idx,
                "machine_id": mid,
                "duration": dur,
                "eligible_machines": eligible,
            }

    # Baseline schedule
    baseline: SchedMap = {}
    with (ws / "baseline_schedule.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            jid = row["job_id"].strip()
            idx = int(row["op_idx"])
            mid = row["machine_id"].strip()
            s = int(row["start"])
            e = int(row["end"])
            baseline[(jid, idx)] = {
                "job_id": jid,
                "op_idx": idx,
                "machine_id": mid,
                "start": s,
                "end": e,
                "duration": e - s,
            }

    # Optional v0.3 authoritative tables
    slots: Dict[str, Dict[str, Any]] = {}
    slots_path = ws / "shipping_slots.csv"
    has_slots = slots_path.is_file()
    if has_slots:
        with slots_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = row["slot_id"].strip()
                slots[sid] = {
                    "slot_id": sid,
                    "cutoff_time": int(row["cutoff_time"]),
                    "missed_cutoff_penalty": int(row["missed_cutoff_penalty"]),
                }

    material_etas: Dict[OpKey, int] = {}
    lots_path = ws / "inventory_lots.csv"
    has_lots = lots_path.is_file()
    if has_lots:
        with lots_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["job_id"].strip(), int(row["op_idx"]))
                eta = int(row["eta_time"])
                material_etas[key] = max(material_etas.get(key, 0), eta)

    blocked_windows: List[Tuple[str, int, int]] = []
    maint_path = ws / "maintenance_log.json"
    has_maint = maint_path.is_file()
    if has_maint:
        mlog = json.loads(maint_path.read_text(encoding="utf-8"))
        win_set: Set[Tuple[str, int, int]] = set()
        for entry in mlog.get("entries", []):
            if str(entry.get("status", "")).upper() == "CONFIRMED":
                ws_t = int(entry["window_start"])
                we_t = int(entry["window_end"])
                if we_t > ws_t:
                    win_set.add((str(entry["machine_id"]), ws_t, we_t))
        blocked_windows = sorted(win_set)
    else:
        # Legacy v0.1/v0.2: parse breakdown window from disruption_notice.md
        m_mach = re.search(
            r"(?:affected\s+machine|machine\s+mentioned)\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?",
            notice,
            re.IGNORECASE,
        )
        m_win = re.search(
            r"(?:unavailable\s+window|scheduled\s+maintenance\s+window|downtime\s+window)\*{0,2}\s*:\s*`?\[(\d+)\s*,\s*(\d+)\)`?",
            notice,
            re.IGNORECASE,
        )
        if m_mach and m_win:
            ws_t, we_t = int(m_win.group(1)), int(m_win.group(2))
            if we_t > ws_t:
                blocked_windows = [(m_mach.group(1).strip(), ws_t, we_t)]

    if not has_lots:
        # Legacy v0.1/v0.2: parse material delay ETA from disruption_notice.md
        m_del = re.search(
            r"affected\s+job\s*/\s*operation\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?\s*/\s*`?op_idx\s*=\s*(\d+)`?",
            notice,
            re.IGNORECASE,
        )
        m_eta = re.search(
            r"(?:revised\s+earliest\s+start|material\s+eta)[^:\n]*:\s*`?t\s*>=\s*(\d+)`?",
            notice,
            re.IGNORECASE,
        )
        if m_del and m_eta:
            key = (m_del.group(1).strip(), int(m_del.group(2)))
            material_etas[key] = max(material_etas.get(key, 0), int(m_eta.group(1)))

    # Order cancellations (authoritative from disruption_notice.md in v0.3)
    cancelled_jobs: Set[str] = set()
    for m_can in re.finditer(r"withdrew\s+`([A-Za-z0-9_-]+)`", notice, re.IGNORECASE):
        cancelled_jobs.add(m_can.group(1).strip())
    cancelled_ops: Set[OpKey] = {
        k for k, e in baseline.items() if k[0] in cancelled_jobs and e["start"] >= t_disrupt
    }

    # Amended LC due dates (authoritative from disruption_notice.md in v0.3)
    amended_dues: Dict[str, int] = {}
    for m_due_am in re.finditer(
        r"`([A-Za-z0-9_-]+)`\s+has\s+a\s+new\s+`due_date`\s+of\s+`(\d+)`",
        notice,
        re.IGNORECASE,
    ):
        jid = m_due_am.group(1).strip()
        due_val = int(m_due_am.group(2))
        amended_dues[jid] = due_val
        if jid in orders:
            orders[jid]["due_date"] = due_val

    # New export rush order (authoritative from disruption_notice.md in both v0.2 and v0.3)
    added_job: Optional[Dict[str, Any]] = None
    added_ops: List[Dict[str, Any]] = []
    m_rush = re.search(r"new\s+export\s+rush\s+order\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?", notice, re.IGNORECASE)
    if m_rush:
        r_jid = m_rush.group(1).strip()
        m_rel = re.search(r"release\s+time\*{0,2}\s*:\s*`?t\s*>=\s*(\d+)`?", notice, re.IGNORECASE)
        m_due = re.search(r"(?:lc\s+ship\s+deadline|due_date)[^:\n]*:\s*`?(?:t\s*<=\s*)?(\d+)`?", notice, re.IGNORECASE)
        m_wt = re.search(r"tardiness(?:\s+penalty)?\s+weight\*{0,2}\s*:\s*`?(\d+)`?", notice, re.IGNORECASE)
        m_slot = re.search(r"vessel\s+slot\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?", notice, re.IGNORECASE)
        r_rel = int(m_rel.group(1)) if m_rel else t_disrupt
        r_due = int(m_due.group(1)) if m_due else t_disrupt + 20
        r_wt = int(m_wt.group(1)) if m_wt else 5
        r_slot = m_slot.group(1).strip() if m_slot else None
        added_job = {
            "job_id": r_jid,
            "release_time": r_rel,
            "due_date": r_due,
            "tardiness_weight": r_wt,
            "is_rush": True,
            "shipping_slot_id": r_slot,
        }
        orders[r_jid] = added_job
        for m_op in re.finditer(
            r"`?op_idx\s*=\s*(\d+)`?\s*:\s*machine\s+`?([A-Za-z0-9_-]+)`?\s*,\s*duration\s+`?(\d+)`?",
            notice,
            re.IGNORECASE,
        ):
            idx = int(m_op.group(1))
            mid = m_op.group(2).strip()
            dur = int(m_op.group(3))
            op = {
                "job_id": r_jid,
                "op_idx": idx,
                "machine_id": mid,
                "duration": dur,
                "eligible_machines": {mid: dur},
            }
            added_ops.append(op)
            operations[(r_jid, idx)] = op
        added_ops.sort(key=lambda o: o["op_idx"])

    return PublicProblem(
        task_id=str(policies.get("task_id", ws.parent.name)),
        t_disrupt=t_disrupt,
        nervousness_weight=nerv_w,
        shift_fixed_cost=shift_c,
        schema_version=schema_version,
        machines=machines,
        orders=orders,
        operations=operations,
        baseline=baseline,
        slots=slots,
        material_etas=material_etas,
        blocked_windows=blocked_windows,
        cancelled_jobs=cancelled_jobs,
        cancelled_ops=cancelled_ops,
        added_job=added_job,
        added_ops=added_ops,
        amended_dues=amended_dues,
    )


# ---------------------------------------------------------------------------
# Shared public feasibility, objective, slot placement & deliverable helpers
# ---------------------------------------------------------------------------


def _required_ops(prob: PublicProblem) -> Dict[OpKey, Dict[str, Any]]:
    return {k: op for k, op in prob.operations.items() if k not in prob.cancelled_ops}


def _baseline_has_hard_conflict(prob: PublicProblem) -> bool:
    if prob.added_ops or prob.cancelled_ops:
        return True
    for k, e in prob.baseline.items():
        if e["start"] < prob.t_disrupt:
            continue
        rel = max(prob.t_disrupt, prob.orders.get(k[0], {}).get("release_time", 0), prob.material_etas.get(k, 0))
        if e["start"] < rel:
            return True
        for wm, ws_t, we_t in prob.blocked_windows:
            if e["machine_id"] == wm and e["start"] < we_t and e["end"] > ws_t:
                return True
    return False


def _initial_occupied(prob: PublicProblem) -> Dict[str, List[Tuple[int, int]]]:
    occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in prob.machines}
    for wm, ws_t, we_t in prob.blocked_windows:
        occ.setdefault(wm, []).append((ws_t, we_t))
    for k in prob.frozen_keys:
        e = prob.baseline[k]
        occ.setdefault(e["machine_id"], []).append((e["start"], e["end"]))
    for m in occ:
        occ[m].sort()
    return occ


def _earliest_free_slot(occupied: Sequence[Tuple[int, int]], est: int, duration: int) -> int:
    cur = est
    for s, e in sorted(occupied):
        if e <= cur:
            continue
        if cur + duration <= s:
            break
        cur = max(cur, e)
    return cur


def _insert_interval(occ: Dict[str, List[Tuple[int, int]]], mid: str, s: int, e: int) -> None:
    arr = occ.setdefault(mid, [])
    arr.append((s, e))
    arr.sort()


def _op_lower_bound(prob: PublicProblem, key: OpKey, job_end: int) -> int:
    jid = key[0]
    return max(
        prob.t_disrupt,
        prob.orders.get(jid, {}).get("release_time", 0),
        prob.material_etas.get(key, 0),
        job_end,
    )


def _eval_public_objective(prob: PublicProblem, sched: SchedMap) -> int:
    req = _required_ops(prob)
    last_op_end: Dict[str, int] = {}
    for jid, idx in req:
        e = sched[(jid, idx)]["end"]
        if e > last_op_end.get(jid, -1):
            last_op_end[jid] = e

    weighted_tard = 0
    slot_pen = 0
    for jid, comp in last_op_end.items():
        if jid in prob.cancelled_jobs:
            continue
        j = prob.orders.get(jid)
        if not j:
            continue
        tard = max(0, comp - int(j["due_date"]))
        weighted_tard += int(j["tardiness_weight"]) * tard
        sid = j.get("shipping_slot_id")
        if sid and sid in prob.slots and comp > prob.slots[sid]["cutoff_time"]:
            slot_pen += prob.slots[sid]["missed_cutoff_penalty"]

    num_moved = 0
    total_shift = 0
    for k, be in prob.baseline.items():
        if k not in sched:
            continue
        se = sched[k]
        delta = abs(se["start"] - be["start"])
        if delta > 0 or se["machine_id"] != be["machine_id"]:
            num_moved += 1
            total_shift += delta

    return (
        weighted_tard
        + prob.nervousness_weight * total_shift
        + prob.shift_fixed_cost * num_moved
        + slot_pen
    )


def _is_schedule_feasible(prob: PublicProblem, sched: SchedMap) -> bool:
    req = _required_ops(prob)
    if set(sched.keys()) != set(req.keys()):
        return False
    frozen = prob.frozen_keys
    ops_by_job: Dict[str, List[OpKey]] = defaultdict(list)
    by_mach: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for k, e in sched.items():
        op = req[k]
        if op["eligible_machines"].get(e["machine_id"]) != e["end"] - e["start"] or e["start"] < 0:
            return False
        if k in frozen:
            be = prob.baseline[k]
            if e["start"] != be["start"] or e["end"] != be["end"] or e["machine_id"] != be["machine_id"]:
                return False
        else:
            if e["start"] < _op_lower_bound(prob, k, 0):
                return False
            for wm, ws_t, we_t in prob.blocked_windows:
                if e["machine_id"] == wm and e["start"] < we_t and e["end"] > ws_t:
                    return False
        ops_by_job[k[0]].append(k)
        by_mach[e["machine_id"]].append(e)
    for jid, keys in ops_by_job.items():
        keys.sort(key=lambda x: x[1])
        for i in range(len(keys) - 1):
            if sched[keys[i + 1]]["start"] < sched[keys[i]]["end"]:
                return False
    for entries in by_mach.values():
        entries.sort(key=lambda x: (x["start"], x["end"]))
        for i in range(len(entries) - 1):
            if entries[i + 1]["start"] < entries[i]["end"]:
                return False
    return True


def _write_deliverables(workspace_dir: Path, prob: PublicProblem, sched: SchedMap) -> None:
    rows = sorted(
        (
            {
                "job_id": e["job_id"],
                "op_idx": e["op_idx"],
                "machine_id": e["machine_id"],
                "start": int(e["start"]),
                "end": int(e["end"]),
            }
            for e in sched.values()
        ),
        key=lambda r: (r["job_id"], r["op_idx"]),
    )
    with (workspace_dir / "revised_schedule.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    changes: List[Dict[str, Any]] = []
    for r in rows:
        k = (r["job_id"], r["op_idx"])
        if k not in prob.baseline:
            changes.append(
                {"job_id": k[0], "op_idx": k[1], "change_type": "added", "old_start": None, "new_start": r["start"]}
            )
        else:
            be = prob.baseline[k]
            if r["start"] != be["start"] or r["machine_id"] != be["machine_id"]:
                changes.append(
                    {
                        "job_id": k[0],
                        "op_idx": k[1],
                        "change_type": "moved",
                        "old_start": be["start"],
                        "new_start": r["start"],
                    }
                )
    for k in sorted(prob.cancelled_ops):
        if k in prob.baseline and k not in sched:
            changes.append(
                {
                    "job_id": k[0],
                    "op_idx": k[1],
                    "change_type": "cancelled",
                    "old_start": prob.baseline[k]["start"],
                    "new_start": None,
                }
            )
    changes.sort(key=lambda c: (c["job_id"], c["op_idx"]))
    log_obj = {
        "status": "no_change_needed" if not changes else "rescheduled",
        "changes": changes,
    }
    (workspace_dir / "change_log.json").write_text(json.dumps(log_obj, indent=2) + "\n", encoding="utf-8")


def _clean_baseline_minus_cancelled(prob: PublicProblem) -> SchedMap:
    return {k: dict(e) for k, e in prob.baseline.items() if k not in prob.cancelled_ops}


# ---------------------------------------------------------------------------
# Heuristic 1: RightShiftBaseline (pure order-preserving minimal right-shift)
# ---------------------------------------------------------------------------


def _solve_right_shift(prob: PublicProblem) -> SchedMap:
    if not _baseline_has_hard_conflict(prob):
        return _clean_baseline_minus_cancelled(prob)

    frozen = prob.frozen_keys
    sched = _clean_baseline_minus_cancelled(prob)
    req = _required_ops(prob)

    # Place baseline unfrozen ops strictly preserving original machine sequence and start >= baseline start
    ops_by_job: Dict[str, List[OpKey]] = defaultdict(list)
    for k in req:
        ops_by_job[k[0]].append(k)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda x: x[1])

    # Pre-seed rush ops after existing baseline horizon (then place into earliest gap preserving existing ops)
    for op in prob.added_ops:
        k = (op["job_id"], op["op_idx"])
        sched[k] = {
            "job_id": op["job_id"],
            "op_idx": op["op_idx"],
            "machine_id": op["machine_id"],
            "start": max(prob.t_disrupt, prob.orders[op["job_id"]]["release_time"]),
            "end": max(prob.t_disrupt, prob.orders[op["job_id"]]["release_time"]) + op["duration"],
            "duration": op["duration"],
        }

    # Initial projection onto lower bounds (never moves baseline ops earlier)
    for k, e in sched.items():
        if k in frozen:
            continue
        lb = _op_lower_bound(prob, k, 0)
        if lb > e["start"]:
            e["start"] = lb
            e["end"] = lb + e["duration"]

    # Monotone order-preserving right-shift for existing baseline ops only
    base_unfrozen_by_m: Dict[str, List[OpKey]] = defaultdict(list)
    frozen_by_m: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for k, e in prob.baseline.items():
        if k in prob.cancelled_ops:
            continue
        if k in frozen:
            frozen_by_m[e["machine_id"]].append(e)
        else:
            base_unfrozen_by_m[e["machine_id"]].append(k)
    for m in base_unfrozen_by_m:
        base_unfrozen_by_m[m].sort(key=lambda k: (prob.baseline[k]["start"], k[0], k[1]))

    def _push(k: OpKey, ns: int) -> bool:
        e = sched[k]
        if ns > e["start"]:
            e["start"] = ns
            e["end"] = ns + e["duration"]
            return True
        return False

    for _ in range(3000):
        changed = False
        # Job precedence (baseline jobs)
        for jid, keys in ops_by_job.items():
            if prob.added_job and jid == prob.added_job["job_id"]:
                continue
            for i in range(len(keys) - 1):
                ka, kb = keys[i], keys[i + 1]
                if kb not in frozen:
                    changed |= _push(kb, sched[ka]["end"])
        # Frozen & blocked windows
        for k, e in sched.items():
            if k in frozen or (prob.added_job and k[0] == prob.added_job["job_id"]):
                continue
            mid = e["machine_id"]
            for wm, ws_t, we_t in prob.blocked_windows:
                if mid == wm and e["start"] < we_t and e["end"] > ws_t:
                    changed |= _push(k, we_t)
            for fe in frozen_by_m.get(mid, ()):
                if e["start"] < fe["end"] and e["end"] > fe["start"]:
                    changed |= _push(k, fe["end"])
        # Preserve original baseline machine order
        for mid, keys in base_unfrozen_by_m.items():
            for i in range(len(keys) - 1):
                ka, kb = keys[i], keys[i + 1]
                if sched[kb]["start"] < sched[ka]["end"]:
                    changed |= _push(kb, sched[ka]["end"])
        if not changed:
            break

    # Append any newly added rush ops into earliest free slot without disturbing existing ops
    if prob.added_ops:
        occ: Dict[str, List[Tuple[int, int]]] = {m: [] for m in prob.machines}
        for wm, ws_t, we_t in prob.blocked_windows:
            occ.setdefault(wm, []).append((ws_t, we_t))
        for k, e in sched.items():
            if prob.added_job and k[0] == prob.added_job["job_id"]:
                continue
            occ.setdefault(e["machine_id"], []).append((e["start"], e["end"]))
        prev_end = 0
        for op in sorted(prob.added_ops, key=lambda o: o["op_idx"]):
            k = (op["job_id"], op["op_idx"])
            est = _op_lower_bound(prob, k, prev_end)
            mid = op["machine_id"]
            dur = op["duration"]
            s = _earliest_free_slot(occ.get(mid, []), est, dur)
            sched[k] = {
                "job_id": op["job_id"],
                "op_idx": op["op_idx"],
                "machine_id": mid,
                "start": s,
                "end": s + dur,
                "duration": dur,
            }
            _insert_interval(occ, mid, s, s + dur)
            prev_end = s + dur

    return sched


# ---------------------------------------------------------------------------
# Heuristic 2: EDDDispatchBaseline (Earliest Due Date / LC shipping cut-off)
# ---------------------------------------------------------------------------


def _effective_due(prob: PublicProblem, jid: str) -> int:
    j = prob.orders[jid]
    due = int(j["due_date"])
    sid = j.get("shipping_slot_id")
    if sid and sid in prob.slots:
        return min(due, prob.slots[sid]["cutoff_time"])
    return due


def _solve_edd_dispatch(prob: PublicProblem) -> SchedMap:
    if not _baseline_has_hard_conflict(prob):
        return _clean_baseline_minus_cancelled(prob)

    frozen = prob.frozen_keys
    req = _required_ops(prob)
    sched: SchedMap = {k: dict(prob.baseline[k]) for k in frozen if k in req}
    occ = _initial_occupied(prob)

    ops_by_job: Dict[str, List[OpKey]] = defaultdict(list)
    for k in req:
        ops_by_job[k[0]].append(k)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda x: x[1])

    next_ptr: Dict[str, int] = {}
    job_ready_end: Dict[str, int] = {}
    for jid, keys in ops_by_job.items():
        ptr = 0
        rend = 0
        while ptr < len(keys) and keys[ptr] in frozen:
            rend = max(rend, sched[keys[ptr]]["end"])
            ptr += 1
        next_ptr[jid] = ptr
        job_ready_end[jid] = rend

    while True:
        ready: List[OpKey] = [
            ops_by_job[jid][ptr]
            for jid, ptr in next_ptr.items()
            if ptr < len(ops_by_job[jid])
        ]
        if not ready:
            break
        # EDD priority: earliest effective deadline (min(due_date, vessel cutoff)), higher weight first
        chosen = min(
            ready,
            key=lambda k: (
                _effective_due(prob, k[0]),
                -int(prob.orders[k[0]]["tardiness_weight"]),
                0 if prob.orders[k[0]].get("is_rush") else 1,
                _op_lower_bound(prob, k, job_ready_end[k[0]]),
                k[0],
                k[1],
            ),
        )
        op = req[chosen]
        mid = op["machine_id"]
        dur = op["duration"]
        est = _op_lower_bound(prob, chosen, job_ready_end[chosen[0]])
        s = _earliest_free_slot(occ.get(mid, []), est, dur)
        sched[chosen] = {
            "job_id": chosen[0],
            "op_idx": chosen[1],
            "machine_id": mid,
            "start": s,
            "end": s + dur,
            "duration": dur,
        }
        _insert_interval(occ, mid, s, s + dur)
        job_ready_end[chosen[0]] = s + dur
        next_ptr[chosen[0]] += 1

    return sched


# ---------------------------------------------------------------------------
# Heuristic 3: SPTBottleneckBaseline (SPT + bottleneck relief, FJSP-aware)
# ---------------------------------------------------------------------------


def _solve_spt_bottleneck(prob: PublicProblem) -> SchedMap:
    if not _baseline_has_hard_conflict(prob):
        return _clean_baseline_minus_cancelled(prob)

    frozen = prob.frozen_keys
    req = _required_ops(prob)
    sched: SchedMap = {k: dict(prob.baseline[k]) for k in frozen if k in req}
    occ = _initial_occupied(prob)

    ops_by_job: Dict[str, List[OpKey]] = defaultdict(list)
    for k in req:
        ops_by_job[k[0]].append(k)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda x: x[1])

    # Remaining unfrozen workload per machine (for bottleneck relief)
    mach_load: Dict[str, float] = defaultdict(float)
    job_rem_work: Dict[str, int] = defaultdict(int)
    for k, op in req.items():
        if k in frozen:
            continue
        job_rem_work[k[0]] += op["duration"]
        opts = op["eligible_machines"]
        share = 1.0 / len(opts)
        for m, d in opts.items():
            mach_load[m] += d * share

    next_ptr: Dict[str, int] = {}
    job_ready_end: Dict[str, int] = {}
    for jid, keys in ops_by_job.items():
        ptr = 0
        rend = 0
        while ptr < len(keys) and keys[ptr] in frozen:
            rend = max(rend, sched[keys[ptr]]["end"])
            ptr += 1
        next_ptr[jid] = ptr
        job_ready_end[jid] = rend

    while True:
        ready: List[OpKey] = [
            ops_by_job[jid][ptr]
            for jid, ptr in next_ptr.items()
            if ptr < len(ops_by_job[jid])
        ]
        if not ready:
            break

        # Evaluate best eligible machine for each ready op (FJSP-aware load balancing)
        def _best_choice(k: OpKey) -> Tuple[str, int, int, float]:
            op = req[k]
            est = _op_lower_bound(prob, k, job_ready_end[k[0]])
            base_m = prob.baseline[k]["machine_id"] if k in prob.baseline else op["machine_id"]
            best: Optional[Tuple[str, int, int, float]] = None
            for mid, dur in sorted(op["eligible_machines"].items()):
                s = _earliest_free_slot(occ.get(mid, []), est, dur)
                e = s + dur
                # Load-relief score penalizes bottleneck machines; slight tie bias keeps original machine
                load_pen = 0.25 * mach_load.get(mid, 0.0)
                keep_bonus = -0.05 if mid == base_m else 0.0
                score = e + load_pen + keep_bonus
                cand = (mid, s, dur, score)
                if best is None or cand[3] < best[3]:
                    best = cand
            assert best is not None
            return best

        # SPT + bottleneck relief priority: shorter duration, heavier bottleneck machine load, more remaining job work
        scored_ready = []
        for k in ready:
            mid, s, dur, _ = _best_choice(k)
            scored_ready.append((dur, -mach_load.get(mid, 0.0), -job_rem_work[k[0]], s, k[0], k[1], k, mid))
        scored_ready.sort()
        _, _, _, s, _, _, chosen, mid = scored_ready[0]
        dur = req[chosen]["eligible_machines"][mid]
        sched[chosen] = {
            "job_id": chosen[0],
            "op_idx": chosen[1],
            "machine_id": mid,
            "start": s,
            "end": s + dur,
            "duration": dur,
        }
        _insert_interval(occ, mid, s, s + dur)
        job_ready_end[chosen[0]] = s + dur
        job_rem_work[chosen[0]] -= req[chosen]["duration"]
        opts = req[chosen]["eligible_machines"]
        for m, d in opts.items():
            mach_load[m] = max(0.0, mach_load[m] - d / len(opts))
        next_ptr[chosen[0]] += 1

    return sched


# ---------------------------------------------------------------------------
# Heuristic 4: SimulatedAnnealingBaseline (seeded local search, strict 1.5s cap)
# ---------------------------------------------------------------------------


def _decode_priority_plan(
    prob: PublicProblem,
    rank: Dict[OpKey, int],
    machine_choice: Dict[OpKey, str],
    pin_base: Set[OpKey],
) -> SchedMap:
    """Topological earliest-feasible decoder respecting frozen prefix, ETAs, windows & pin-to-baseline."""
    frozen = prob.frozen_keys
    req = _required_ops(prob)
    sched: SchedMap = {k: dict(prob.baseline[k]) for k in frozen if k in req}
    occ = _initial_occupied(prob)

    ops_by_job: Dict[str, List[OpKey]] = defaultdict(list)
    for k in req:
        ops_by_job[k[0]].append(k)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda x: x[1])

    next_ptr: Dict[str, int] = {}
    job_ready_end: Dict[str, int] = {}
    for jid, keys in ops_by_job.items():
        ptr = 0
        rend = 0
        while ptr < len(keys) and keys[ptr] in frozen:
            rend = max(rend, sched[keys[ptr]]["end"])
            ptr += 1
        next_ptr[jid] = ptr
        job_ready_end[jid] = rend

    remaining = sum(len(keys) - next_ptr[jid] for jid, keys in ops_by_job.items())
    for _ in range(remaining):
        ready = [
            ops_by_job[jid][ptr]
            for jid, ptr in next_ptr.items()
            if ptr < len(ops_by_job[jid])
        ]
        chosen = min(ready, key=lambda k: (rank.get(k, 10**9), k[0], k[1]))
        op = req[chosen]
        mid = machine_choice[chosen]
        dur = op["eligible_machines"][mid]
        est = _op_lower_bound(prob, chosen, job_ready_end[chosen[0]])
        if chosen in pin_base and chosen in prob.baseline and mid == prob.baseline[chosen]["machine_id"]:
            est = max(est, prob.baseline[chosen]["start"])
        s = _earliest_free_slot(occ.get(mid, []), est, dur)
        sched[chosen] = {
            "job_id": chosen[0],
            "op_idx": chosen[1],
            "machine_id": mid,
            "start": s,
            "end": s + dur,
            "duration": dur,
        }
        _insert_interval(occ, mid, s, s + dur)
        job_ready_end[chosen[0]] = s + dur
        next_ptr[chosen[0]] += 1

    return sched


def _extract_encoding(prob: PublicProblem, sched: SchedMap) -> Tuple[List[OpKey], Dict[OpKey, str], Set[OpKey]]:
    frozen = prob.frozen_keys
    order = sorted(
        (k for k in sched if k not in frozen),
        key=lambda k: (sched[k]["start"], sched[k]["end"], k[0], k[1]),
    )
    m_choice = {k: sched[k]["machine_id"] for k in order}
    pin_base = {
        k
        for k in order
        if k in prob.baseline and sched[k]["start"] >= prob.baseline[k]["start"]
    }
    return order, m_choice, pin_base


def _solve_simulated_annealing(
    prob: PublicProblem,
    *,
    seed: int = 2027,
    time_budget_s: float = 1.5,
) -> SchedMap:
    t0 = time.perf_counter()
    if not _baseline_has_hard_conflict(prob):
        return _clean_baseline_minus_cancelled(prob)

    # Multi-start from the 3 constructive heuristics (+ baseline_minus_cancelled if feasible)
    candidates: List[SchedMap] = [
        _solve_right_shift(prob),
        _solve_edd_dispatch(prob),
        _solve_spt_bottleneck(prob),
    ]
    base_clean = _clean_baseline_minus_cancelled(prob)
    if _is_schedule_feasible(prob, base_clean):
        candidates.append(base_clean)

    best_sched = min(candidates, key=lambda sc: _eval_public_objective(prob, sc))
    best_obj = _eval_public_objective(prob, best_sched)
    if best_obj == 0:
        return best_sched

    order, m_choice, pin_base = _extract_encoding(prob, best_sched)
    if len(order) < 2 and not prob.is_flexible:
        return best_sched

    req = _required_ops(prob)
    flex_keys = [k for k in order if len(req[k]["eligible_machines"]) > 1]
    base_overlap_keys = [k for k in order if k in prob.baseline]

    rng = random.Random(f"{seed}|{prob.task_id}")
    cur_order = list(order)
    cur_m = dict(m_choice)
    cur_pin = set(pin_base)
    cur_obj = best_obj

    t_start = max(10.0, 0.15 * best_obj)
    t_end = 0.5
    iters = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= time_budget_s:
            break
        iters += 1
        frac = min(1.0, elapsed / time_budget_s)
        temp = t_start * ((t_end / t_start) ** frac)

        # Pick neighborhood move
        move_roll = rng.random()
        cand_order = cur_order
        cand_m = cur_m
        cand_pin = cur_pin

        if flex_keys and move_roll < 0.25:
            # FJSP eligible-machine reassignment
            k = rng.choice(flex_keys)
            alts = [m for m in req[k]["eligible_machines"] if m != cur_m[k]]
            if alts:
                cand_m = dict(cur_m)
                cand_m[k] = rng.choice(alts)
        elif base_overlap_keys and move_roll < 0.45:
            # Toggle pin-to-baseline-start (lets SA eliminate unnecessary early left-shifts)
            k = rng.choice(base_overlap_keys)
            cand_pin = set(cur_pin)
            if k in cand_pin:
                cand_pin.remove(k)
            else:
                cand_pin.add(k)
        elif len(cur_order) >= 2 and move_roll < 0.78:
            # Swap two unfrozen ops in dispatch priority list
            i, j = rng.sample(range(len(cur_order)), 2)
            cand_order = list(cur_order)
            cand_order[i], cand_order[j] = cand_order[j], cand_order[i]
        elif len(cur_order) >= 2:
            # Relocate one op to a new index
            i = rng.randrange(len(cur_order))
            j = rng.randrange(len(cur_order))
            if i != j:
                cand_order = list(cur_order)
                item = cand_order.pop(i)
                cand_order.insert(j, item)
        else:
            continue

        rank = {k: idx for idx, k in enumerate(cand_order)}
        cand_sched = _decode_priority_plan(prob, rank, cand_m, cand_pin)
        cand_obj = _eval_public_objective(prob, cand_sched)
        delta = cand_obj - cur_obj

        if delta <= 0 or (temp > 1e-6 and rng.random() < math.exp(-delta / temp)):
            cur_order = cand_order
            cur_m = cand_m
            cur_pin = cand_pin
            cur_obj = cand_obj
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_sched = cand_sched
                if best_obj == 0:
                    break

    return best_sched


# ---------------------------------------------------------------------------
# Public solver classes
# ---------------------------------------------------------------------------


class HeuristicSolver(Protocol):
    solver_id: str
    description: str

    def solve(self, workspace_dir: Path | str) -> Dict[str, Any]:
        ...


class BasePublicHeuristic:
    solver_id: str = "base"
    description: str = ""

    def _compute(self, prob: PublicProblem) -> SchedMap:
        raise NotImplementedError

    def solve(self, workspace_dir: Path | str) -> Dict[str, Any]:
        ws = Path(workspace_dir)
        t0 = time.perf_counter()
        prob = load_public_problem(ws)
        sched = self._compute(prob)
        _write_deliverables(ws, prob, sched)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "solver_id": self.solver_id,
            "task_id": prob.task_id,
            "elapsed_ms": round(elapsed_ms, 3),
            "public_objective": _eval_public_objective(prob, sched),
        }


class RightShiftBaseline(BasePublicHeuristic):
    solver_id = "RightShiftBaseline"
    description = "Pure minimal order-preserving right-shift (keeps original machine sequences intact)."

    def _compute(self, prob: PublicProblem) -> SchedMap:
        return _solve_right_shift(prob)


class EDDDispatchBaseline(BasePublicHeuristic):
    solver_id = "EDDDispatchBaseline"
    description = "Earliest Due Date / LC shipping cut-off priority dispatching."

    def _compute(self, prob: PublicProblem) -> SchedMap:
        return _solve_edd_dispatch(prob)


class SPTBottleneckBaseline(BasePublicHeuristic):
    solver_id = "SPTBottleneckBaseline"
    description = "Shortest Processing Time + bottleneck machine relief (FJSP-aware)."

    def _compute(self, prob: PublicProblem) -> SchedMap:
        return _solve_spt_bottleneck(prob)


class SimulatedAnnealingBaseline(BasePublicHeuristic):
    solver_id = "SimulatedAnnealingBaseline"
    description = "Deterministic seeded local-search SA (swap/relocate/FJSP re-route/pin-base, 1.5s budget)."

    def __init__(self, seed: int = 2027, time_budget_s: float = 1.5) -> None:
        self.seed = seed
        self.time_budget_s = time_budget_s

    def _compute(self, prob: PublicProblem) -> SchedMap:
        return _solve_simulated_annealing(prob, seed=self.seed, time_budget_s=self.time_budget_s)


def build_zoo(seed: int = 2027, sa_budget_s: float = 1.5) -> List[BasePublicHeuristic]:
    return [
        RightShiftBaseline(),
        EDDDispatchBaseline(),
        SPTBottleneckBaseline(),
        SimulatedAnnealingBaseline(seed=seed, time_budget_s=sa_budget_s),
    ]


# ---------------------------------------------------------------------------
# Evaluation harness (uses real TaskWorkspace + external verifier post-solve)
# ---------------------------------------------------------------------------


def _aggregate_solver_metrics(solver: BasePublicHeuristic, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    pass_cnt = sum(1 for r in rows if r["verdict"] == "PASS")
    part_cnt = sum(1 for r in rows if r["verdict"] == "PARTIAL")
    fail_cnt = sum(1 for r in rows if r["verdict"] == "FAIL")
    frz_cnt = sum(1 for r in rows if r["frozen_violated"])
    feas_cnt = sum(1 for r in rows if r["feasible"])
    clean_rows = [r for r in rows if r["is_clean_control"]]
    clean_fa = sum(1 for r in clean_rows if r["clean_control_false_alarm"])
    gaps = [r["optimality_gap_pct"] for r in rows if r["optimality_gap_pct"] is not None]

    return {
        "solver_id": solver.solver_id,
        "description": solver.description,
        "num_tasks": n,
        "pass_count": pass_cnt,
        "partial_count": part_cnt,
        "fail_count": fail_cnt,
        "pass_rate": round(pass_cnt / max(1, n), 4),
        "partial_rate": round(part_cnt / max(1, n), 4),
        "fail_rate": round(fail_cnt / max(1, n), 4),
        "feasible_count": feas_cnt,
        "feasible_rate": round(feas_cnt / max(1, n), 4),
        "frozen_violation_count": frz_cnt,
        "frozen_violation_rate": round(frz_cnt / max(1, n), 4),
        "clean_control_count": len(clean_rows),
        "clean_control_false_alarm_count": clean_fa,
        "clean_control_false_alarm_rate": round(clean_fa / max(1, len(clean_rows)), 4) if clean_rows else 0.0,
        "avg_score": round(statistics.mean(r["score"] for r in rows), 4) if rows else 0.0,
        "avg_optimality_gap_pct": round(statistics.mean(gaps), 4) if gaps else None,
        "median_optimality_gap_pct": round(statistics.median(gaps), 4) if gaps else None,
        "avg_elapsed_ms": round(statistics.mean(r["elapsed_ms"] for r in rows), 2) if rows else 0.0,
        "max_elapsed_ms": round(max(r["elapsed_ms"] for r in rows), 2) if rows else 0.0,
    }


def evaluate_zoo(
    suite_dirs: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
    *,
    seed: int = 2027,
    sa_budget_s: float = 1.5,
) -> Dict[str, Any]:
    # Imported strictly inside harness (NOT inside any solver) to run independent verification
    from resched_bench.verifier import verify_workspace
    from resched_bench.workspace import TaskWorkspace

    suites = suite_dirs or [REPO_ROOT / "tasks", REPO_ROOT / "tasks_v03"]
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    task_items: List[Tuple[str, Path]] = []
    for sdir in suites:
        if not sdir.is_dir():
            continue
        for spec_p in sorted(sdir.glob("*/private_eval/task_spec.json")):
            task_items.append((sdir.name, spec_p.parent.parent))

    solvers = build_zoo(seed=seed, sa_budget_s=sa_budget_s)
    per_task: List[Dict[str, Any]] = []
    by_solver: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for suite_name, task_dir in task_items:
        # Read task scenario metadata solely for post-hoc leaderboard grouping (never passed to solver)
        spec_meta = json.loads((task_dir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        scenario = spec_meta["disruption"]["scenario"]
        is_clean = scenario == "clean_no_conflict"
        is_fjsp = any(bool(o.get("eligible_machines")) for o in spec_meta["instance"]["operations"])

        for solver in solvers:
            ws = TaskWorkspace(task_dir)
            try:
                meta = solver.solve(ws.active_dir)
                rep = verify_workspace(task_dir, ws.active_dir)
            finally:
                ws.close()

            checks_by_name = {c.name: c for c in rep.checks}
            frz_check = checks_by_name.get("frozen_prefix_immutability")
            frozen_violated = bool(frz_check and not frz_check.passed)
            feasible = all(c.passed for c in rep.checks if c.is_hard)
            clean_fa = bool(is_clean and (rep.num_moved_ops > 0 or rep.verdict != "PASS"))

            row = {
                "solver_id": solver.solver_id,
                "suite": suite_name,
                "task_id": rep.task_id,
                "scenario": scenario,
                "is_fjsp": is_fjsp,
                "is_clean_control": is_clean,
                "verdict": rep.verdict,
                "score": round(rep.score, 4),
                "feasible": feasible,
                "frozen_violated": frozen_violated,
                "clean_control_false_alarm": clean_fa,
                "objective_value": rep.objective_value,
                "optimal_objective": rep.optimal_objective,
                "optimality_gap_pct": round(rep.optimality_gap_pct, 4) if rep.optimality_gap_pct is not None else None,
                "num_moved_ops": rep.num_moved_ops,
                "change_log_valid": rep.change_log_valid,
                "elapsed_ms": meta["elapsed_ms"],
                "public_objective_est": meta["public_objective"],
            }
            per_task.append(row)
            by_solver[solver.solver_id].append(row)

    rankings = [_aggregate_solver_metrics(s, by_solver[s.solver_id]) for s in solvers]
    rankings.sort(key=lambda r: (-r["pass_rate"], -r["avg_score"], r["avg_optimality_gap_pct"] or 1e9))
    for i, r in enumerate(rankings, start=1):
        r["rank"] = i

    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    for suite_name in sorted({r["suite"] for r in per_task}):
        sub = []
        for s in solvers:
            s_rows = [r for r in by_solver[s.solver_id] if r["suite"] == suite_name]
            sub.append(_aggregate_solver_metrics(s, s_rows))
        sub.sort(key=lambda r: (-r["pass_rate"], -r["avg_score"]))
        by_suite[suite_name] = sub

    by_scenario: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for scen in sorted({r["scenario"] for r in per_task}):
        by_scenario[scen] = {}
        for s in solvers:
            s_rows = [r for r in by_solver[s.solver_id] if r["scenario"] == scen]
            m = _aggregate_solver_metrics(s, s_rows)
            by_scenario[scen][s.solver_id] = {
                "pass_rate": m["pass_rate"],
                "avg_score": m["avg_score"],
                "avg_gap_pct": m["avg_optimality_gap_pct"],
            }

    leaderboard = {
        "benchmark": "ReschedBench",
        "track": "8.1",
        "non_cheating_policy": "Zero ortools imports in solvers; public_workspace only via TaskWorkspace; deterministic seeds.",
        "sa_time_budget_s": sa_budget_s,
        "sa_seed": seed,
        "num_tasks": len(task_items),
        "num_solvers": len(solvers),
        "rankings": rankings,
        "by_suite": by_suite,
        "by_scenario": by_scenario,
        "per_task": per_task,
    }

    (out_dir / "heuristic_zoo_leaderboard.json").write_text(
        json.dumps(leaderboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "heuristic_zoo_leaderboard.md").write_text(
        render_leaderboard_markdown(leaderboard), encoding="utf-8"
    )
    return leaderboard


def render_leaderboard_markdown(lb: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# ReschedBench Baseline Difficulty Ladder (Non-Cheating Heuristic Zoo)",
        "",
        f"> Tasks evaluated: **{lb['num_tasks']}** (`tasks/` + `tasks_v03/`) | Solvers: **{lb['num_solvers']}** | SA budget: `{lb['sa_time_budget_s']}s`/task (seed `{lb['sa_seed']}`)",
        "> Strict isolation: zero `ortools` imports in any solver; every solver reads strictly from a hermetic `TaskWorkspace` copy of `public_workspace/`.",
        "",
        "## Overall Leaderboard",
        "",
        "| Rank | Solver | PASS | PARTIAL | FAIL | Feasible | Frozen Viol | Clean FA | Avg Score | Avg Gap (%) | Med Gap (%) | Avg Time (ms) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in lb["rankings"]:
        gap = "-" if r["avg_optimality_gap_pct"] is None else f"{r['avg_optimality_gap_pct']:.2f}%"
        mgap = "-" if r["median_optimality_gap_pct"] is None else f"{r['median_optimality_gap_pct']:.2f}%"
        lines.append(
            f"| {r['rank']} | `{r['solver_id']}` | {r['pass_rate']*100:.1f}% ({r['pass_count']}) | "
            f"{r['partial_rate']*100:.1f}% ({r['partial_count']}) | {r['fail_rate']*100:.1f}% ({r['fail_count']}) | "
            f"{r['feasible_rate']*100:.1f}% | {r['frozen_violation_rate']*100:.1f}% | "
            f"{r['clean_control_false_alarm_rate']*100:.1f}% | **{r['avg_score']:.4f}** | {gap} | {mgap} | {r['avg_elapsed_ms']:.1f} |"
        )

    for suite_name, s_rows in lb["by_suite"].items():
        lines += [
            "",
            f"## Suite Breakdown: `{suite_name}` ({s_rows[0]['num_tasks'] if s_rows else 0} tasks)",
            "",
            "| Solver | PASS | PARTIAL | FAIL | Frozen Viol | Clean FA | Avg Score | Avg Gap (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in s_rows:
            gap = "-" if r["avg_optimality_gap_pct"] is None else f"{r['avg_optimality_gap_pct']:.2f}%"
            lines.append(
                f"| `{r['solver_id']}` | {r['pass_rate']*100:.1f}% | {r['partial_rate']*100:.1f}% | "
                f"{r['fail_rate']*100:.1f}% | {r['frozen_violation_rate']*100:.1f}% | "
                f"{r['clean_control_false_alarm_rate']*100:.1f}% | {r['avg_score']:.4f} | {gap} |"
            )

    solver_ids = [r["solver_id"] for r in lb["rankings"]]
    lines += [
        "",
        "## Scenario Matrix (PASS Rate / Avg Gap %)",
        "",
        "| Scenario | " + " | ".join(f"`{sid}`" for sid in solver_ids) + " |",
        "| :--- | " + " | ".join(":---:" for _ in solver_ids) + " |",
    ]
    for scen, smap in lb["by_scenario"].items():
        cells = []
        for sid in solver_ids:
            d = smap[sid]
            g = "-" if d["avg_gap_pct"] is None else f"{d['avg_gap_pct']:.1f}%"
            cells.append(f"{d['pass_rate']*100:.0f}% / {g}")
        lines.append(f"| `{scen}` | " + " | ".join(cells) + " |")

    # Per-task compact comparison table
    by_task: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in lb["per_task"]:
        by_task[row["task_id"]][row["solver_id"]] = row

    lines += [
        "",
        "## Per-Task Verdicts (Verdict / J / Gap%)",
        "",
        "| Task ID | J* | " + " | ".join(f"`{sid}`" for sid in solver_ids) + " |",
        "| :--- | ---: | " + " | ".join(":---:" for _ in solver_ids) + " |",
    ]
    for tid in sorted(by_task):
        sample = next(iter(by_task[tid].values()))
        cells = []
        for sid in solver_ids:
            row = by_task[tid][sid]
            g = "-" if row["optimality_gap_pct"] is None else f"{row['optimality_gap_pct']:.1f}%"
            j = "-" if row["objective_value"] is None else str(row["objective_value"])
            cells.append(f"{row['verdict']} ({j}, {g})")
        lines.append(f"| `{tid}` | {sample['optimal_objective']} | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 4 non-cheating heuristics across ReschedBench.")
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--sa-budget", type=float, default=1.5)
    args = parser.parse_args()
    suites = [Path(s) for s in args.suites] if args.suites else None
    lb = evaluate_zoo(suite_dirs=suites, output_dir=Path(args.out_dir), seed=args.seed, sa_budget_s=args.sa_budget)
    for r in lb["rankings"]:
        print(
            f"#{r['rank']} {r['solver_id']:28s} PASS={r['pass_rate']*100:5.1f}% "
            f"PARTIAL={r['partial_rate']*100:5.1f}% FAIL={r['fail_rate']*100:5.1f}% "
            f"Score={r['avg_score']:.4f} Gap={r['avg_optimality_gap_pct']:.2f}% "
            f"FrzViol={r['frozen_violation_rate']*100:.1f}% CleanFA={r['clean_control_false_alarm_rate']*100:.1f}% "
            f"t={r['avg_elapsed_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
