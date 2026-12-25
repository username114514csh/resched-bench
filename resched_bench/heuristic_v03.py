"""Classical repair heuristic for the coupled v0.3 workspaces (public files only, no solver, no private data).

A priority-rule decoder places every unfrozen operation in the first machine gap that respects routing, material ETAs,
job releases and CONFIRMED maintenance windows. A seeded annealing pass then perturbs priorities, start targets and
machine choices. The iteration budget is fixed, so the same files always give the same plan.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import re
from bisect import insort
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

Key = Tuple[str, int]
Entry = Dict[str, Any]
Schedule = Dict[Key, Entry]

SEARCH_ITERATIONS = 5000
_ID = r"`?([A-Za-z0-9_.-]+)`?"


@dataclass
class V03Problem:
    baseline: Schedule
    t_disrupt: int
    nervousness_weight: int
    shift_fixed_cost: int
    options: Dict[Key, Dict[str, int]]  # every operation that must be in the plan -> {machine: duration}
    release: Dict[Key, int]
    windows: Dict[str, List[Tuple[int, int]]]
    due: Dict[str, int]
    weight: Dict[str, int]
    cutoff: Dict[str, Tuple[int, int]]  # job -> (cutoff_time, missed_cutoff_penalty)
    cancelled_jobs: Set[str] = field(default_factory=set)
    cancelled_keys: Set[Key] = field(default_factory=set)
    scope_changed: bool = False

    def is_frozen(self, key: Key) -> bool:
        return key in self.baseline and self.baseline[key]["start"] < self.t_disrupt


def _rows(text: Optional[str]) -> List[Dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text))) if text else []


def parse_v03_notice(text: str) -> Dict[str, Any]:
    """Cancellations, amended due dates and rush orders: the items the notice is authoritative for."""
    cancelled = re.findall(rf"order\s+cancellation\*{{0,2}}\s*:[^\n]*?withdrew\s+{_ID}", text, re.IGNORECASE)
    due = {
        j: int(d)
        for j, d in re.findall(rf"lc\s+amendment\*{{0,2}}\s*:\s*{_ID}[^\n]*?due_date`?\s+of\s+`?(\d+)`?", text, re.IGNORECASE)
    }
    rush: Optional[Dict[str, Any]] = None
    m = re.search(rf"new\s+export\s+rush\s+order\*{{0,2}}\s*:\s*{_ID}", text, re.IGNORECASE)
    if m:
        block = text[m.end():]

        def _num(pattern: str) -> Optional[int]:
            hit = re.search(pattern, block, re.IGNORECASE)
            return int(hit.group(1)) if hit else None

        slot = re.search(rf"vessel\s+slot\s*:\s*{_ID}", block, re.IGNORECASE)
        rush = {
            "job_id": m.group(1),
            "release_time": _num(r"release\s+time\*{0,2}\s*:\s*`?t\s*>=\s*(\d+)"),
            "due_date": _num(r"due_date[^:\n]*:\s*`?(?:t\s*<=\s*)?(\d+)"),
            "weight": _num(r"tardiness\s+(?:penalty\s+)?weight\*{0,2}\s*:\s*`?(\d+)"),
            "slot_id": slot.group(1) if slot else None,
            "ops": [
                (int(i), mach, int(d))
                for i, mach, d in re.findall(
                    rf"op_idx\s*=\s*(\d+)`?\s*:\s*machine\s+{_ID}\s*,\s*duration\s+`?(\d+)", block, re.IGNORECASE
                )
            ],
        }
    return {"cancelled": cancelled, "due": due, "rush": rush}


def build_v03_problem(
    baseline: Schedule,
    notice_md_text: str,
    policies: Dict[str, Any],
    orders_csv_text: Optional[str],
    operations_csv_text: Optional[str],
    maintenance_log_text: Optional[str],
    inventory_csv_text: Optional[str],
    shipping_csv_text: Optional[str],
    fallback_window: Optional[Tuple[str, int, int]] = None,
) -> V03Problem:
    """Merge the public files by the ``data_precedence`` rules of ``policies.yaml``."""
    t_disrupt = int(policies["t_disrupt"])
    notice = parse_v03_notice(notice_md_text)
    cancelled_jobs = set(notice["cancelled"])

    options: Dict[Key, Dict[str, int]] = {k: {e["machine_id"]: e["duration"]} for k, e in baseline.items()}
    for row in _rows(operations_csv_text):
        key = (row["job_id"].strip(), int(row["op_idx"]))
        eligible = json.loads(row["eligible_machines"]) if row.get("eligible_machines") else {}
        options[key] = {str(m): int(d) for m, d in eligible.items()} or {row["machine_id"].strip(): int(row["duration"])}

    due: Dict[str, int] = {}
    weight: Dict[str, int] = {}
    slot_of: Dict[str, str] = {}
    job_release: Dict[str, int] = {}
    for row in _rows(orders_csv_text):
        jid = row["job_id"].strip()
        due[jid], weight[jid], job_release[jid] = int(row["due_date"]), int(row["tardiness_weight"]), int(row["release_time"])
        slot_of[jid] = (row.get("shipping_slot_id") or "").strip()
    due.update(notice["due"])

    rush = notice["rush"]
    if rush is not None:
        jid = rush["job_id"]
        job_release[jid] = rush["release_time"] if rush["release_time"] is not None else t_disrupt
        if rush["due_date"] is not None:
            due[jid] = rush["due_date"]
        weight[jid] = rush["weight"] if rush["weight"] is not None else 1
        slot_of[jid] = rush["slot_id"] or ""
        for op_idx, machine, duration in rush["ops"]:
            options[(jid, op_idx)] = {machine: duration}

    cancelled_keys = {k for k, e in baseline.items() if k[0] in cancelled_jobs and e["start"] >= t_disrupt}
    for key in cancelled_keys:
        options.pop(key, None)

    release = {k: max(t_disrupt, job_release.get(k[0], 0)) for k in options}
    for row in _rows(inventory_csv_text):
        key = (row["job_id"].strip(), int(row["op_idx"]))
        if key in release:
            release[key] = max(release[key], int(row["eta_time"]))

    windows: Dict[str, List[Tuple[int, int]]] = {}
    if maintenance_log_text:
        for item in json.loads(maintenance_log_text).get("entries", []):
            if str(item.get("status", "")).upper() == "CONFIRMED" and int(item["window_end"]) > int(item["window_start"]):
                windows.setdefault(str(item["machine_id"]), []).append((int(item["window_start"]), int(item["window_end"])))
    elif fallback_window is not None:
        windows[fallback_window[0]] = [(fallback_window[1], fallback_window[2])]

    slots = {r["slot_id"].strip(): (int(r["cutoff_time"]), int(r["missed_cutoff_penalty"])) for r in _rows(shipping_csv_text)}
    return V03Problem(
        baseline=baseline,
        t_disrupt=t_disrupt,
        nervousness_weight=int(policies.get("nervousness_weight", 1)),
        shift_fixed_cost=int(policies.get("shift_fixed_cost", 5)),
        options=options,
        release=release,
        windows=windows,
        due=due,
        weight=weight,
        cutoff={j: slots[s] for j, s in slot_of.items() if s in slots},
        cancelled_jobs=cancelled_jobs,
        cancelled_keys=cancelled_keys,
        scope_changed=bool(cancelled_keys or rush),
    )


def evaluate(p: V03Problem, sched: Schedule) -> int:
    """Public objective J(S) of ``policies.yaml``."""
    completion: Dict[str, int] = {}
    cost = 0
    for key, e in sched.items():
        completion[key[0]] = max(completion.get(key[0], 0), e["end"])
        base = p.baseline.get(key)
        if base is not None and (e["start"] != base["start"] or e["machine_id"] != base["machine_id"]):
            cost += p.shift_fixed_cost + p.nervousness_weight * abs(e["start"] - base["start"])
    for jid, end in completion.items():
        if jid in p.cancelled_jobs:
            continue
        if jid in p.due:
            cost += p.weight[jid] * max(0, end - p.due[jid])
        if jid in p.cutoff and end > p.cutoff[jid][0]:
            cost += p.cutoff[jid][1]
    return cost


def is_feasible(p: V03Problem, sched: Schedule) -> bool:
    """Every hard rule an unfrozen operation has to respect."""
    if set(sched) != set(p.options):
        return False
    by_machine: Dict[str, List[Tuple[int, int]]] = {}
    for key, e in sched.items():
        by_machine.setdefault(e["machine_id"], []).append((e["start"], e["end"]))
        if p.is_frozen(key):
            base = p.baseline[key]
            if (e["machine_id"], e["start"], e["end"]) != (base["machine_id"], base["start"], base["end"]):
                return False
            continue
        if p.options[key].get(e["machine_id"]) != e["end"] - e["start"] or e["start"] < p.release[key]:
            return False
        if any(e["start"] < w1 and e["end"] > w0 for w0, w1 in p.windows.get(e["machine_id"], ())):
            return False
        prev = sched.get((key[0], key[1] - 1))
        if prev is not None and e["start"] < prev["end"]:
            return False
    return all(b[0] >= a[1] for spans in by_machine.values() for a, b in zip(sorted(spans), sorted(spans)[1:]))


class _Search:
    """Array-based decoder plus annealing over (priority, target start, machine) per unfrozen operation."""

    def __init__(self, p: V03Problem) -> None:
        self.p = p
        self.keys = sorted(k for k in p.options if not p.is_frozen(k))
        index = {k: i for i, k in enumerate(self.keys)}
        self.n = len(self.keys)
        self.prev = [index.get((k[0], k[1] - 1), -1) for k in self.keys]
        self.base = [p.baseline.get(k) for k in self.keys]
        self.opts = [sorted(p.options[k].items()) for k in self.keys]
        self.dur = [dict(o) for o in self.opts]
        self.ready = []
        for k in self.keys:
            before = p.baseline.get((k[0], k[1] - 1))
            self.ready.append(max(p.release[k], before["end"] if before and (k[0], k[1] - 1) not in index else 0))
        self.chain: Dict[str, List[int]] = {}
        for i, k in enumerate(self.keys):
            self.chain.setdefault(k[0], []).append(i)
        self.busy: Dict[str, List[Tuple[int, int]]] = {m: [] for o in self.opts for m, _ in o}
        for m, spans in p.windows.items():
            self.busy.setdefault(m, []).extend(spans)
        for k, e in p.baseline.items():
            if p.is_frozen(k):
                self.busy.setdefault(e["machine_id"], []).append((e["start"], e["end"]))
        for spans in self.busy.values():
            spans.sort()
        # The last operation of each live job carries the tardiness and vessel terms.
        self.tail: List[Tuple[int, str]] = [(c[-1], j) for j, c in self.chain.items() if j not in p.cancelled_jobs]
        self.constant = 0
        for jid in {k[0] for k in p.options} - set(self.chain) - p.cancelled_jobs:
            self.constant += self._lateness(jid, max(e["end"] for k, e in p.baseline.items() if k[0] == jid))

    def _lateness(self, jid: str, end: int) -> int:
        p = self.p
        cost = p.weight[jid] * max(0, end - p.due[jid]) if jid in p.due else 0
        if jid in p.cutoff and end > p.cutoff[jid][0]:
            cost += p.cutoff[jid][1]
        return cost

    def initial(self) -> Tuple[List[float], List[int], List[str]]:
        prio, target, machine = [], [], []
        for i, b in enumerate(self.base):
            if b is not None:
                prio.append(float(b["start"]))
                target.append(b["start"])
                machine.append(b["machine_id"])
            else:
                j = self.prev[i]
                prio.append(float(self.ready[i]) if j < 0 else prio[j] + self.dur[j][machine[j]])
                target.append(0)
                machine.append(self.opts[i][0][0])
        return prio, target, machine

    def decode(self, prio: List[float], target: List[int], machine: List[str]) -> Tuple[int, List[int]]:
        eff = list(prio)
        prev, dur, ready = self.prev, self.dur, self.ready
        for i in range(self.n):  # keys are sorted, so a predecessor always comes first
            j = prev[i]
            if j >= 0 and eff[i] <= eff[j]:
                eff[i] = eff[j] + 1e-6
        busy = {m: list(s) for m, s in self.busy.items()}
        start = [0] * self.n
        end = [0] * self.n
        for i in sorted(range(self.n), key=eff.__getitem__):
            m = machine[i]
            d = dur[i][m]
            t = max(ready[i], target[i])
            if prev[i] >= 0 and end[prev[i]] > t:
                t = end[prev[i]]
            spans = busy[m]
            for s, e in spans:
                if e <= t:
                    continue
                if t + d <= s:
                    break
                t = e
            insort(spans, (t, t + d))
            start[i], end[i] = t, t + d
        return self._cost(start, end, machine), start

    def _cost(self, start: List[int], end: List[int], machine: List[str]) -> int:
        cost = self.constant
        fixed, nerv = self.p.shift_fixed_cost, self.p.nervousness_weight
        for i, b in enumerate(self.base):
            if b is not None and (start[i] != b["start"] or machine[i] != b["machine_id"]):
                cost += fixed + nerv * abs(start[i] - b["start"])
        for i, jid in self.tail:
            cost += self._lateness(jid, end[i])
        return cost

    def _neighbour(self, rng: random.Random, prio: List[float], target: List[int], machine: List[str], start: List[int]) -> None:
        moved = [i for i, b in enumerate(self.base) if b is None or start[i] != b["start"] or machine[i] != b["machine_id"]]
        i = rng.choice(moved) if moved and rng.random() < 0.6 else rng.randrange(self.n)
        base = self.base[i]
        roll = rng.random()
        if len(self.opts[i]) > 1 and roll < 0.25:
            machine[i] = rng.choice(self.opts[i])[0]
        elif roll < 0.55:  # reorder against another operation on the same machine
            peers = [k for k in range(self.n) if k != i and machine[k] == machine[i]]
            if peers:
                k = rng.choice(peers)
                prio[i] = prio[k] + rng.choice((-0.5, 0.5))
        elif roll < 0.70:  # pull or release the rest of the job
            chain = self.chain[self.keys[i][0]]
            pull = rng.random() < 0.6
            for k in chain[chain.index(i):]:
                b = self.base[k]
                target[k] = 0 if pull or b is None else b["start"]
                prio[k] = min(prio[k], float(start[k])) - (rng.random() * 20 if pull else 0)
        elif roll < 0.85 and base is not None:  # back to the baseline slot
            prio[i], target[i], machine[i] = float(base["start"]), base["start"], base["machine_id"]
        elif base is not None and target[i]:
            target[i] = 0
        else:
            target[i] = max(0, start[i] + rng.randint(-10, 10)) if base is None else base["start"]

    def run(self, iterations: int, seed: int = 0) -> Tuple[int, Schedule]:
        rng = random.Random(seed)
        cur = self.initial()
        cur_cost, cur_start = self.decode(*cur)
        best_cost, best_start, best_machine = cur_cost, cur_start, list(cur[2])
        hot = max(4.0, 0.03 * cur_cost)
        for step in range(iterations if self.n else 0):
            if best_cost == 0:
                break
            temperature = hot * (0.5 / hot) ** (step / iterations)
            cand = (list(cur[0]), list(cur[1]), list(cur[2]))
            for _ in range(1 if rng.random() < 0.7 else 2):
                self._neighbour(rng, *cand, cur_start)
            cost, start = self.decode(*cand)
            if cost <= cur_cost or rng.random() < math.exp((cur_cost - cost) / temperature):
                cur, cur_cost, cur_start = cand, cost, start
                if cost < best_cost:
                    best_cost, best_start, best_machine = cost, start, list(cand[2])
        start = self._settle(list(best_start), best_machine)
        sched = {k: dict(e) for k, e in self.p.baseline.items() if self.p.is_frozen(k)}
        for i, k in enumerate(self.keys):
            d = self.dur[i][best_machine[i]]
            sched[k] = {"job_id": k[0], "op_idx": k[1], "machine_id": best_machine[i], "start": start[i], "end": start[i] + d, "duration": d}
        return evaluate(self.p, sched), sched

    def _settle(self, start: List[int], machine: List[str]) -> List[int]:
        """Slide operations that were pulled too early back towards their baseline start while that lowers J."""
        dur = [self.dur[i][machine[i]] for i in range(self.n)]
        nxt = {j: i for i, j in enumerate(self.prev) if j >= 0}
        cost = self._cost(start, [s + d for s, d in zip(start, dur)], machine)
        for i in sorted(range(self.n), key=lambda x: -start[x]):
            b = self.base[i]
            if b is None or start[i] >= b["start"]:
                continue
            end = start[i] + dur[i]
            limit = b["start"] + dur[i]
            if i in nxt:
                limit = min(limit, start[nxt[i]])
            limits = [s for s, _ in self.busy[machine[i]] if s >= end]
            limits += [start[k] for k in range(self.n) if machine[k] == machine[i] and k != i and start[k] >= end]
            limit = min([limit, *limits])
            due_points = [limit]
            jid = self.keys[i][0]
            if i not in nxt:
                due_points += [x for x in (self.p.due.get(jid), self.p.cutoff.get(jid, (None,))[0]) if x is not None and end < x < limit]
            for point in due_points:
                trial = list(start)
                trial[i] = point - dur[i]
                trial_cost = self._cost(trial, [s + d for s, d in zip(trial, dur)], machine)
                if trial_cost < cost:
                    start, cost = trial, trial_cost
        return start


def solve_v03(p: V03Problem, iterations: int = SEARCH_ITERATIONS) -> Tuple[int, Schedule]:
    """Return ``(J, schedule)``; the baseline itself is returned when it is still valid and nothing can beat it."""
    keep = {k: dict(e) for k, e in p.baseline.items() if k in p.options}
    keep_cost = evaluate(p, keep) if is_feasible(p, keep) else None
    if keep_cost == 0:
        return 0, keep
    cost, sched = _Search(p).run(iterations)
    if not is_feasible(p, sched):
        raise RuntimeError("heuristic decoder produced an infeasible plan")
    return (keep_cost, keep) if keep_cost is not None and keep_cost <= cost else (cost, sched)
