"""Train-only exploration and replay of public rescheduling workspaces.

Use load_train_only_task_dirs for discovery, then explore for both exports.
Factory identity is checked before the first episode. Only sandbox observations
feed the planners, and only the independent verifier supplies labels and scores.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import statistics
import tempfile
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count, product
from pathlib import Path
from types import SimpleNamespace

from .agent_runner import DEFAULT_SYSTEM_PROMPT, _format_tool_schemas_text
from .sandbox import ReschedSandboxClient

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "training/unified_18factory_split_manifest.json"
PUBLIC_FILES = ("policies.yaml", "disruption_notice.md", "baseline_schedule.csv", "orders.csv",
                "operations.csv", "maintenance_log.json", "inventory_lots.csv", "shipping_slots.csv")


# These functions double as the source of the sandbox modules. In zero-code
# mode read() is backed exclusively by the observations of read_file actions.
# An operation key is (job, index), a placement is (machine, start, end).
def load_problem(read):
    def rows(path):
        return csv.DictReader(io.StringIO(read(path)))

    def key(r):
        return r["job_id"], int(r["op_idx"])

    policy = dict(re.findall(r"^(\w+): (\d+)", read("policies.yaml"), re.M))
    t = int(policy["t_disrupt"])
    base = {key(r): (r["machine_id"], int(r["start"]), int(r["end"]))
            for r in rows("baseline_schedule.csv")}
    frozen = {k: v for k, v in base.items() if v[1] < t}
    note = read("disruption_notice.md").replace(chr(96), "").replace("*", "")
    cancelled = set(re.findall(r"buyer withdrew (\S+)", note))
    options = {}
    for r in rows("operations.csv"):
        if key(r) not in frozen and r["job_id"] not in cancelled:
            options[key(r)] = json.loads(r.get("eligible_machines") or "{}") or {
                r["machine_id"]: int(r["duration"])}
    slots = {r["slot_id"]: (int(r["cutoff_time"]), int(r["missed_cutoff_penalty"]))
             for r in rows("shipping_slots.csv")}
    due, weight, release, slot = {}, {}, {}, {}
    for r in rows("orders.csv"):
        j = r["job_id"]
        due[j], weight[j] = int(r["due_date"]), int(r["tardiness_weight"])
        release[j], slot[j] = int(r["release_time"]), r.get("shipping_slot_id")
    for j, d in re.findall(r"LC amendment: (\S+).*?due_date of (\d+)", note):
        due[j] = int(d)
    rush = re.search(r"New export rush order: (\S+)", note)
    if rush:
        j = rush[1]
        release[j] = int(re.search(r"Release time: t >= (\d+)", note)[1])
        due[j] = int(re.search(r"due_date.*?: (?:t <= )?(\d+)", note)[1])
        weight[j] = int(re.search(r"tardiness (?:penalty )?weight: (\d+)", note, re.I)[1])
        vessel = re.search(r"vessel slot: (\S+)", note)
        slot[j] = vessel[1] if vessel else None
        for i, m, d in re.findall(r"op_idx = (\d+): machine (\w+), duration (\d+)", note):
            options[j, int(i)] = {m: int(d)}
    ready = {k: max(t, release[k[0]], frozen.get((k[0], k[1]-1), ("", 0, 0))[2])
             for k in options}
    def delay(k, eta):
        if k in ready:
            ready[k] = max(ready[k], int(eta))

    for r in rows("inventory_lots.csv"):
        delay(key(r), r["eta_time"])
    log = read("maintenance_log.json")
    blocks = [(r["machine_id"], r["window_start"], r["window_end"])
              for r in json.loads(log or "{}").get("entries", [])
              if r["status"] == "CONFIRMED"]
    if not log:
        for m, a, b in re.findall(r"(?:machine|mentioned): (\w+)\n.*?window: \[(\d+), (\d+)", note):
            blocks.append((m, int(a), int(b)))
        for j, i, a in re.findall(r"operation: (\w+) / op_idx = (\d+)\n.*?t >= (\d+)", note):
            delay((j, int(i)), a)
    cutoff = {j: slots.get(s, (10**9, 0)) for j, s in slot.items()}
    return SimpleNamespace(base=base, frozen=frozen, ops=options, ready=ready, due=due,
                           weight=weight, cutoff=cutoff, cancelled=cancelled, t=t,
                           blocks=blocks + list(frozen.values()), fixed=int(policy["shift_fixed_cost"]),
                           rate=int(policy["nervousness_weight"]))


def penalty(p, j, end):
    cutoff, fee = p.cutoff[j]
    return p.weight[j] * max(0, end - p.due[j]) + fee * (end > cutoff)


def cost(p, plan):
    total, last = 0, {}
    for k, v in plan.items():
        last[k[0]] = max(last.get(k[0], 0), v[2])
        if k in p.base and p.base[k] != v:
            total += p.fixed + p.rate * abs(v[1] - p.base[k][1])
    return total + sum(penalty(p, j, e) for j, e in last.items() if j not in p.cancelled)


def audit(p):
    issues = list((p.ops.keys() | p.frozen.keys()) ^ p.base.keys())
    for k in p.ops.keys() & p.base.keys():
        m, a, b = p.base[k]
        if (p.ops[k].get(m) != b-a or a < p.ready[k]
                or any(m == n and a < y and b > x for n, x, y in p.blocks)):
            issues.append(k)
    return sorted(issues)


def decode(p, order, pull=(), route=None, rank=None):
    busy, plan = {}, p.frozen.copy()
    for m, a, b in sorted(p.blocks):
        busy.setdefault(m, []).append((a, b))
    for k in order:
        start = max(p.ready[k], plan.get((k[0], k[1]-1), ("", 0, 0))[2])
        old, target, _ = p.base.get(k, ("", 0, 0))
        choices = []
        for m, d in p.ops[k].items():
            if route and k in route and m != route[k]:
                continue
            a = start if k in pull else max(start, target)
            windows = busy.setdefault(m, [])
            # Bound the gap scan even for the single greedy fallback decode.
            if len(windows) > 200:
                windows[:] = [(0, max(y for _, y in windows))]
            for x, y in windows:
                if a + d <= x:
                    break
                a = max(a, y)
            score = rank(k, m, a, a+d) if rank else a+d
            choices.append((score, a+d, m != old, m, a))
        _, b, _, m, a = min(choices)
        plan[k] = m, a, b
        busy[m].append((a, b))
        busy[m].sort()
    return plan


def baseline_order(p):
    return sorted(sorted(p.ops), key=lambda k: p.base[k][1] if k in p.base else p.ready[k])


def dispatch_budget(p):
    # Each machine choice triggers two full decodes per dispatch.
    return len(p.blocks) + sum(map(len, p.ops.values())) <= 200


def dispatch(p, order, route, pull):
    # Commit one choice at a time, estimating downstream cost by gap insertion.
    if not dispatch_budget(p):
        return decode(p, order, pull, route)
    best = p.frozen
    route = route.copy()
    for k in order:
        low = float("inf")
        for m in p.ops[k]:
            route[k] = m
            for early in (pull, pull ^ {k}):
                plan = decode(p, order, early, route)
                value = cost(p, plan)
                if value < low:
                    low, machine, flags, best = value, m, early, plan
        route[k], pull = machine, flags
    return best


def schedule_csv(plan):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["job_id", "op_idx", "machine_id", "start", "end"])
    for k in sorted(plan):
        writer.writerow((*k, *plan[k]))
    return buf.getvalue()


def change_log(base, plan):
    changes = []
    for j, i in sorted(base.keys() | plan.keys()):
        old, new = base.get((j, i)), plan.get((j, i))
        if old != new:
            kind = "added" if not old else "cancelled" if not new else "moved"
            changes.append(dict(job_id=j, op_idx=i, change_type=kind,
                                old_start=old and old[1], new_start=new and new[1]))
    return json.dumps(dict(status="rescheduled" if changes else "no_change_needed", changes=changes))


def fast_noop_audit(p):
    return p.base, "Check the notice against the baseline and submit it as a no-change candidate."


def greedy_dispatch_repair(p):
    conflicts = set(audit(p))
    if not conflicts:
        return p.base, "Verified zero baseline conflicts; keeping baseline schedule unchanged."
    order = baseline_order(p)
    best = decode(p, order)
    if not dispatch_budget(p):
        return best, "Work limit reached. Use baseline-order gap insertion."
    rule = "baseline order"
    stable = {k: p.base[k][0] for k in order if k not in conflicts}
    flexible = any(len(p.ops[k]) > 1 for k in order)
    remaining = {k: sum(min(p.ops[h].values()) for h in order if h[0] == k[0] and h >= k)
                 for k in order}

    def rank(k, m, a, b):
        # Completion includes waiting for a machine gap. Protect tight downstream slots.
        j = k[0]
        cutoff, _ = p.cutoff[j]
        finish = b + remaining.get((j, k[1]+1), 0)
        old, target, _ = p.base.get(k, (m, a, b))
        shift = p.rate * abs(a-target) + p.fixed * (m != old or a != target)
        return b + shift + penalty(p, j, finish) + p.weight[j] * max(0, finish-cutoff)

    def candidates(sequence):
        for pull in ((), conflicts, p.ops):
            for route, routing in ((None, None), (None, rank), (stable, rank)):
                yield decode(p, sequence, pull, route, routing)
        if flexible:
            for route in (stable, {}):
                for early in (set(), set(order)):
                    yield dispatch(p, sequence, route, early)

    for name in ("baseline", "EDD", "WSPT", "critical ratio", "cutoff", "cutoff WSPT", "vessel EDD"):
        def priority(k):
            j = k[0]
            if name == "baseline":
                return order.index(k)
            if name == "EDD":
                return p.due[j]
            if name == "vessel EDD":
                return min(p.due[j], p.cutoff[j][0])
            if name == "WSPT":
                return min(p.ops[k].values()) / max(1, p.weight[j])
            if name == "cutoff WSPT":
                cutoff, fee = p.cutoff[j]
                slack = cutoff - p.ready[k] - remaining[k]
                return remaining[k] / (max(1, p.weight[j]) + fee / max(1, slack))
            if name == "critical ratio":
                return (p.due[j] - p.ready[k]) / remaining[k]
            return p.cutoff[j][0] - remaining[k], -p.cutoff[j][1]

        queue, sequence = order.copy(), []
        while queue:
            ready = [k for k in queue if (k[0], k[1]-1) not in queue]
            k = min(ready, key=priority)
            queue.remove(k)
            sequence.append(k)
        candidate = min(candidates(sequence), key=lambda plan: cost(p, plan))
        if cost(p, candidate) < cost(p, best):
            best, rule = candidate, name
    return best, f"Compared priority rules with gap insertion. Select {rule}, J={cost(p, best)}."


def search_context(p, keys):
    tails = [j for j, i in keys if (j, i+1) not in p.ops]
    blocks = {}
    for m, a, b in sorted(p.blocks):
        if b > p.t:
            blocks.setdefault(m, []).append((a, b))
    data = {k: (p.ready[k], p.base.get(k, ("", 0, 0)), k[0], p.ops[k]) for k in keys}
    return p, data, blocks, tails


def urgent(p, keys):
    latest = {}
    for j, i in reversed(keys):
        latest[j,i] = latest.get((j,i+1), p.cutoff[j][0]) - min(p.ops[j,i].values())
    return sorted(keys, key=latest.get)


def evaluate(context, bias, scale, order, pull, routes):
    p, data, blocks, tails = context
    free, ends, plan = {}, {}, {}
    total = discount = 0
    for k in order:
        ready, (old, target, _), j, opts = data[k]
        start = max(ready, ends.get(j, 0))
        if target > start and k not in pull:
            start = target
        soon = math.inf
        fixed = routes.get(k)
        for m in (fixed,) if fixed else opts:
            a = max(start, free.get(m, 0))
            d = opts[m]
            for x, y in blocks.get(m, ()):
                if a < y and a+d > x:
                    a = y
            c = a+d + (m != old)*bias
            if c < soon:
                soon, chosen, end = c, m, a+d
        free[chosen] = ends[j] = end
        plan[k] = chosen, end
    free, starts = {}, {}
    for j in tails:
        end = ends[j]
        total += penalty(p, j, end)
        cutoff, fee = p.cutoff[j]
        if end > cutoff:
            discount += fee * scale / (scale + end - cutoff)
        starts[j] = max(end, min(cutoff, p.due[j]))
    for k in reversed(order):
        m, end = plan[k]
        _, (old, target, _), j, opts = data[k]
        d = opts[m]
        a = end-d
        if a < target:
            b = min(target+d, starts[j], free.get(m, math.inf))
            if m in blocks:
                for x, y in reversed(blocks[m]):
                    if b > x and b-d < y:
                        b = x
            a = b-d
        free[m] = starts[j] = a
        plan[k] = m, a, a+d
        if old and (a != target or old != m):
            total += p.fixed + p.rate * abs(a-target)
    return total, discount, plan


def iterative_bottleneck_ls(p):
    if not audit(p):
        return p.base, "Verified zero baseline conflicts; keeping baseline schedule unchanged."
    order = baseline_order(p)
    if not order:
        return p.frozen, "Remove cancelled operations outside the frozen prefix."
    fixed = {k: p.base[k][0] for k in order if k in p.base and p.base[k][0] in p.ops[k]}
    base = order, set(order), fixed
    if any(len(v) > 1 for v in p.ops.values()):
        auto = order, set(), {}
        seeds = [base, auto, (order, set(order), {}), auto]
        # New jobs have no baseline slot. Use shorter runs with more frequent restarts.
        runs, cap = (10, 4400) if p.ops.keys() - p.base.keys() else (12, 5400)
        plans = [polish(p, seeds, runs, cap, 290000, .35, .18, 100, (60, 25, 110), 3),
                 polish(p, seeds, 5, 4400, 145000, .35, .18, 50, (100, 50, 25))]
        best = min(plans, key=lambda plan: cost(p, plan))
    else:
        seeds = [base, (urgent(p, order), set(order), fixed)]
        best = polish(p, seeds, 9, 6500, 320000, 0, .18, 120, (300, 700, 180))
    return best, f"Compared shifts and routes, J={cost(p, best)}."


def polish(p, seeds, runs, cap, budget, reroute, shift, scale, temps, fade=4):
    rng = random.Random(0)
    keys = seeds[0][0]
    flex = [k for k in keys if len(p.ops[k]) > 1]
    context = search_context(p, keys)
    low = math.inf
    steps = min(cap, budget // len(keys))
    for run in range(runs):
        bias = (0, 5, 20)[run % 3] if flex else 0
        # Reheat the best state twice before starting again from a fresh seed.
        index = (run if flex else run+1) % len(seeds)
        order, pull, routes = incumbent if run % 3 else seeds[index]
        score, soft, plan = evaluate(context, bias, scale, order, pull, routes)
        if score < low:
            low, best, incumbent = score, plan, (order, pull, routes)
        for i in range(steps):
            trial, early, route = order, pull, routes
            u = rng.random()
            k = rng.choice(keys)
            j, h = k
            if flex and u < reroute:
                k = rng.choice(flex)
                route = routes.copy()
                route[k] = rng.choice([m for m in [None, *p.ops[k]] if m != routes.get(k)])
            elif (u > 1-shift if flex else .1 <= u < shift):
                early = pull ^ {k}
            elif (u > .7 if flex else u < .1):
                trial = [x for x in order if x[0] != j]
                a = rng.randint(0, len(trial))
                trial[a:a] = [x for x in order if x[0] == j]
            elif flex:
                trial = order.copy()
                trial.remove(k)
                a = trial.index((j,h-1))+1 if (j,h-1) in p.ops else 0
                b = trial.index((j,h+1)) if (j,h+1) in p.ops else len(trial)
                trial.insert(rng.randint(a, b), k)
            else:
                peers = [x for x in order if plan[x][0] == plan[k][0] and x[0] != j]
                if not peers:
                    continue
                x = min(peers, key=lambda x: abs(plan[x][1]-plan[k][1])) if u > .62 else rng.choice(peers)
                # Move the job's entire intervening segment to preserve precedence.
                a, b = sorted((order.index(k), order.index(x)))
                trial = order.copy()
                trial[a:b+1] = sorted(order[a:b+1], key=lambda x: x[0] == j, reverse=k == order[b])
            value, rebate, next_plan = evaluate(context, bias, scale, trial, early, route)
            if value < low:
                low, best, incumbent = value, next_plan, (trial, early, route)
            f = i / steps
            delta = value - score - (rebate - soft) * (1 - f**fade)
            temp = temps[run % len(temps)] * .01 ** f
            if delta <= 0 or rng.random() < math.exp(-delta/temp):
                order, pull, routes = trial, early, route
                score, soft, plan = value, rebate, next_plan
                if not flex and rng.random() < .35:
                    order = sorted(order, key=lambda x: plan[x][1])
    return p.frozen | best


def propagate(lo, hi, edges, dur):
    """Tighten start domains along job and machine arcs. Reject positive cycles."""
    for _ in dur:
        changed = False
        for u, v in edges:
            if lo[v] < lo[u] + dur[u]:
                lo[v] = lo[u] + dur[u]
                changed = True
            if hi[u] > hi[v] - dur[u]:
                hi[u] = hi[v] - dur[u]
                changed = True
        if not changed:
            return all(lo[k] <= hi[k] for k in dur)
    return not dur


def cp_sat_exact(p):
    # Best-first integer branch and bound over routes, machine orders and starts.
    if not audit(p):
        return p.base, "Verified zero baseline conflicts; keeping baseline schedule unchanged."
    keys = baseline_order(p)

    def machines(k):
        old = p.base.get(k, (None,))[0]
        return sorted(p.ops[k], key=lambda m: (m != old, p.ops[k][m]))

    choices = {k: machines(k) for k in keys}
    # Seed the upper bound with baseline routes and repairs local to conflicts.
    fixed = {k: options[0] for k, options in choices.items()}
    conflicts = set(audit(p))
    stable = {k: m for k, m in fixed.items() if k not in conflicts}
    plans = [decode(p, keys, pull, route) for route in (None, fixed, stable) for pull in ((), conflicts)]
    if any(len(v) > 1 for v in choices.values()):
        edd = sorted(keys, key=lambda k: min(p.due[k[0]], p.cutoff[k[0]][0]))
        plans.extend(dispatch(p, order, route, pull) for order in (keys, edd)
                     for route in (fixed, {}) for pull in (set(), set(keys)))
    best = min(plans, key=lambda plan: cost(p, plan))
    upper = cost(p, best)
    horizon = max([p.t, *p.ready.values()] + [b for _, _, b in p.blocks + list(p.base.values())])
    horizon += sum(max(o.values()) for o in p.ops.values())
    arcs = [((j, i-1), (j, i)) for j, i in keys if (j, i-1) in p.ops]
    tails = [k for k in keys if (k[0], k[1]+1) not in p.ops]
    nodes, serial = 0, count()
    for route in product(*choices.values()):
        if not upper:
            break
        machine = dict(zip(keys, route))
        dur = {k: p.ops[k][machine[k]] for k in keys}
        queue = [(0, next(serial), p.ready.copy(), dict.fromkeys(keys, horizon), arcs)]
        while queue and queue[0][0] < upper:
            _, _, lo, hi, edges = heappop(queue)
            nodes += 1
            if nodes * max(1, len(keys)) > 600000:
                return best, f"Node limit reached. Candidate cost: {upper}."
            if not propagate(lo, hi, edges, dur):
                continue
            # Bound movement at the nearest baseline starts, delivery at earliest ends.
            near = {k: min(hi[k], max(lo[k], p.base[k][1])) if k in p.base else lo[k] for k in keys}
            bound = sum(p.fixed + p.rate * abs(a-p.base[k][1]) for k, a in near.items()
                        if k in p.base and (machine[k], a) != p.base[k][:2])
            bound += sum(penalty(p, k[0], lo[k]+dur[k]) for k in tails)
            if bound >= upper:
                continue

            def branch(low, high, arcs):
                heappush(queue, (bound, next(serial), low.copy(), high.copy(), arcs))

            # Project onto precedence first to expose downstream machine conflicts.
            start = near.copy()
            propagate(start, hi, edges, dur)
            plan = p.frozen | {k: (machine[k], a, a+dur[k]) for k, a in start.items()}
            for k in keys:
                m, a, b = plan[k]
                hit = next(((x, y) for n, x, y in p.blocks if n == m and a < y and b > x), None)
                if hit:
                    branch(lo, {**hi, k: hit[0]-dur[k]}, edges)
                    branch({**lo, k: hit[1]}, hi, edges)
                    break
            else:
                pair = overlap(plan, keys)
                if pair:
                    branch(lo, hi, edges + [pair])
                    branch(lo, hi, edges + [pair[::-1]])
                    continue
                value = cost(p, plan)
                if value < upper:
                    upper, best = value, plan
                # Separate a shift/delivery tradeoff left in the relaxed bound.
                bad = next((u for u, v in edges if near[u]+dur[u] > near[v]), None)
                k = bad or next((k for k in tails if penalty(p, k[0], plan[k][2]) >
                                 penalty(p, k[0], lo[k]+dur[k])), None)
                if k:
                    pivot = (lo[k] + near[k]) // 2
                    branch({**lo, k: pivot+1}, hi, edges)
                    branch(lo, {**hi, k: pivot}, edges)
    return best, f"Candidate cost: {upper}."


def overlap(plan, keys):
    last = {}
    for k in sorted(keys, key=plan.get):
        m, a, b = plan[k]
        if m in last and plan[last[m]][2] > a:
            return last[m], k
        last[m] = k


STRATEGIES = {fn.__name__: fn for fn in (
    cp_sat_exact, greedy_dispatch_repair, iterative_bottleneck_ls, fast_noop_audit
)}


def _source(*functions):
    # Use two-space indentation to leave room for JSON action framing.
    source = "\n".join(inspect.getsource(f) for f in functions)
    source = re.sub(r"^ *#.*\n", "", source, flags=re.M)
    return re.sub(r"^ +", lambda m: " " * (len(m[0]) // 2), source, flags=re.M)


MAX_WRITE_MESSAGE_CHARS = 3800
SCRIPT_REASONS = {
    "inputs.py": "Merge constraints and audit the baseline.",
    "planning.py": "Price and record schedule changes.",
    "search.py": "Build the scheduling rule.",
}


def _action_json(thought, tool, args):
    return json.dumps(dict(thought=thought, tool=tool, args=args), ensure_ascii=False)


@lru_cache(maxsize=None)
def strategy_scripts(strategy: str) -> tuple[tuple[str, str], ...]:
    """Build the same three small importable modules used by the code trajectories."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    inputs = ("import csv, io, json, re\nfrom types import SimpleNamespace\nfrom pathlib import Path\n\n"
              + _source(load_problem, audit) + '''
def read(path):
    return Path(path).read_text(encoding="utf8") if Path(path).exists() else ""

p = load_problem(read)
''')
    helpers = [cost, penalty]
    if strategy in ("cp_sat_exact", "greedy_dispatch_repair"):
        helpers.extend([decode, baseline_order, dispatch_budget, dispatch])
    if strategy == "cp_sat_exact":
        helpers.extend([overlap, propagate])
    if strategy == "iterative_bottleneck_ls":
        helpers.extend([baseline_order, search_context, urgent, evaluate])
    common = ("import csv, io, json, math\n" if strategy == "iterative_bottleneck_ls"
              else "import csv, io, json\n")
    common += "from inputs import audit\n" + _source(*helpers, schedule_csv, change_log)
    imports = {"cp_sat_exact": "from heapq import heappop, heappush\nfrom itertools import count, product\n",
               "iterative_bottleneck_ls": "import math, random\n"}
    names = ", ".join(fn.__name__ for fn in [audit, *helpers])
    search = (imports.get(strategy, "") + f"from planning import {names}\n\n"
              + (_source(polish) if strategy == "iterative_bottleneck_ls" else "")
              + _source(STRATEGIES[strategy]))
    scripts = (("inputs.py", inputs), ("planning.py", common), ("search.py", search))
    for path, code in scripts:
        ast.parse(code, path)
        size = len(_action_json(SCRIPT_REASONS[path], "write_file", dict(path=path, content=code)))
        if size > MAX_WRITE_MESSAGE_CHARS:
            raise ValueError(f"{strategy}: {path} exceeds the message budget ({size})")
    return scripts


class _OversizedWrite(ValueError):
    pass


def _step(client, tool, thought, **args):
    if (not client.allow_python and tool == "write_file"
            and len(_action_json(thought, tool, args)) > MAX_WRITE_MESSAGE_CHARS):
        raise _OversizedWrite(args["path"])
    result = client.execute(tool, args, thought=thought)
    if not result.ok:
        raise RuntimeError(f"{tool} failed: {result.error} {result.observation}")
    return result.observation


def _inspect(client):
    files = _step(client, "list_files", "Identify the schedule, notice and authoritative data files.")
    data = {}
    for path in PUBLIC_FILES[:4] if client.allow_python else PUBLIC_FILES:
        if path in files:
            data[path] = _step(client, "read_file", f"Inspect {path} for binding constraints.", path=path)
    return data


def _prepare(client, strategy):
    if client.allow_python:
        for path, code in strategy_scripts(strategy):
            _step(client, "write_file", SCRIPT_REASONS[path], path=path, content=code)
            if path == "planning.py":
                _step(client, "run_python", "Locate baseline conflicts and count immutable operations.",
                      code="from inputs import p\nfrom planning import audit\nprint(len(p.frozen), audit(p))")


def _schedule_summary(p, plan):
    """Keep counts exact and truncate only between complete keys or placements."""
    def label(key):
        return f"({key[0]},{key[1]})"

    def placement(row):
        return f"{row[0]} [{row[1]},{row[2]}]" if row else "none"

    counts, edits = Counter(), []
    for key in sorted(p.base.keys() | plan.keys()):
        old, new = p.base.get(key), plan.get(key)
        if old != new:
            kind = "added" if not old else "cancelled" if not new else "moved"
            counts[kind] += 1
            edits.append(f"{label(key)}: {placement(old)} -> {placement(new)}")
    limit, ellipsis = 1200, " ..."
    prefix = f"Frozen: {len(p.frozen)}. Baseline conflicts: "
    totals = f" Changes: {counts['moved']} moved, {counts['added']} added, {counts['cancelled']} cancelled."
    # Reserve room for the first concrete change even on a large disruption.
    space = limit - len(prefix) - len(totals) - len(ellipsis)
    if edits:
        space -= min(len(edits[0]) + 1, space // 2)
    conflicts = ""
    for key in audit(p):
        item = (", " if conflicts else "") + label(key)
        if len(conflicts) + len(item) + len(ellipsis) > space:
            conflicts += ellipsis
            break
        conflicts += item
    else:
        conflicts = (conflicts or "none") + "."
    summary = prefix + conflicts + totals
    for edit in edits:
        if len(summary) + len(edit) + 1 > limit - len(ellipsis):
            return summary + ellipsis
        summary += " " + edit
    return summary


def _plan(client, strategy, data, edit=None, plan=None):
    if client.allow_python:
        adjustment = f"plan[{edit[0]!r}] = {edit[1]!r}\n" if edit else ""
        _step(client, "run_python", "Apply the scheduling rule and write the candidate schedule.",
              code=f"""from inputs import p, Path
from planning import schedule_csv
from search import {strategy}
plan, summary = {strategy}(p)
{adjustment}Path('revised_schedule.csv').write_bytes(schedule_csv(plan).encode())
print(summary)""")
        return None
    p = load_problem(lambda path: data.get(path, ""))
    if plan is None:
        plan, _ = STRATEGIES[strategy](p)
    if edit:
        key, placement = edit
        plan = plan | {key: placement}
    thought = _schedule_summary(p, plan)
    _step(client, "write_file", thought, path="revised_schedule.csv", content=schedule_csv(plan))
    return change_log(p.base, plan)


def _submit(client, log, repair=False):
    reason = "Record every addition, cancellation and move."
    if repair:
        check = client.execute("check_schema", {}, thought="Check the deliverables before submission.")
        if check.ok or check.observation["issues"] != ["missing change_log.json"]:
            raise RuntimeError(f"Unexpected repair observation: {check.observation}")
        reason = "The schema check found a missing change_log.json. Write the exact diff and recheck."
    if client.allow_python:
        # Only the changelog mismatch fork supplies a modified log in code mode.
        edit = "log['changes'] = log['changes'][:-1]\nlog['status'] = 'rescheduled'\n" if log is not None else ""
        _step(client, "run_python", reason, code="""from inputs import p, Path, read
import json
from planning import csv, io, change_log
rows = csv.DictReader(io.StringIO(read('revised_schedule.csv')))
plan = {(r['job_id'], int(r['op_idx'])): (r['machine_id'], int(r['start']), int(r['end']))
        for r in rows}
log = json.loads(change_log(p.base, plan))
""" + edit + """Path('change_log.json').write_bytes(json.dumps(log).encode())""")
    else:
        log = json.dumps(json.loads(log), separators=(",", ":"))
        _step(client, "write_file", reason, path="change_log.json", content=log)
    _step(client, "check_schema", "Validate the schedule and change log.")
    _step(client, "finish", "Submit both files for independent verification.", answer="Schedule and log submitted.")
    record = client.finalize_and_verify()
    schedule = (client.workspace.active_dir / "revised_schedule.csv").read_bytes()
    record["solution_fingerprint"] = hashlib.sha256(schedule).hexdigest()
    return record


def _source_sha256(entry):
    value = entry.get("source_sha256")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing or empty source_sha256")
    return value.strip().lower()


def _train_pair(split, task, factory, source):
    """Validate manifest entries and workspace identities against the same Train-10 sources."""
    sha = _source_sha256(source)
    pair = factory, sha
    if (not isinstance(task, str) or not task.strip() or task.lower() in split.heldout_ids
            or split.banned.intersection(re.split("[^a-z0-9]+", task.lower()))
            or not isinstance(factory, str) or factory not in split.train or source.get("factory_id") != factory
            or sha in split.heldout_sources or pair not in split.sources or split.identities.get(task, pair) != pair):
        raise ValueError(f"Invalid train factory or source_sha256 for {task}")
    return pair


def _split(manifest_path, allowed_factories=None, forbidden_factories=()):
    canonical = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf8"))
    train = set(manifest["train_factories"]) & set(canonical["train_factories"])
    val = set(manifest.get("val_factories", ())) | set(canonical["val_factories"])
    test = set(manifest.get("test_factories", ())) | set(canonical["test_factories"])
    banned = val | test | set(canonical.get("heldout_factories", ())) | set(manifest.get("heldout_factories", ()))
    protected = [entry for m in (canonical, manifest) for group in ("val_tasks", "test_tasks", "heldout_tasks")
                 for entry in m.get(group, ())]
    banned.update(e["factory_id"] for e in protected if "factory_id" in e)
    official = {e["task_id"]: (e["factory_id"], _source_sha256(e)) for e in canonical["train_tasks"]}
    split = SimpleNamespace(train=train - banned, val=val, test=test, banned=banned, known={},
                            sources=set(official.values()), identities=official,
                            heldout_ids={e["task_id"].lower() for e in protected},
                            heldout_sources={_source_sha256(e) for e in protected})
    for entry in manifest.get("train_tasks", ()):
        task = entry["task_id"]
        pair = _train_pair(split, task, entry["factory_id"], entry)
        if task in split.known:
            raise ValueError(f"Duplicate train task {task}")
        split.known[task] = pair
    split.identities.update(split.known)
    # Runtime filters select a subset of an already validated manifest.
    if allowed_factories is not None:
        split.train.intersection_update(allowed_factories)
    split.banned.update(forbidden_factories)
    split.train -= split.banned
    return split


def _check_name(path, split):
    if path.name.lower() in split.heldout_ids or set(re.split("[^a-z0-9]+", path.name.lower())) & split.banned:
        raise ValueError(f"Forbidden factory in {path.name}")


def _identity(path, split):
    # Reject held-out names before even resolving the path. Also check aliases.
    _check_name(path, split)
    _check_name(path.resolve(), split)
    spec = json.loads((path / "private_eval/task_spec.json").read_text(encoding="utf8"))
    task, factory = spec["task_id"], spec["factory_id"]
    _, sha = _train_pair(split, task, factory, spec["instance"])
    return dict(task_id=task, factory_id=factory, scenario=spec["disruption"]["scenario"],
                source_sha256=sha)


def load_train_only_task_dirs(manifest_path=DEFAULT_MANIFEST, tasks_root="tasks_v03", *,
                              allowed_factories=None, forbidden_factories=(), strict_train_only=True) -> list[Path]:
    """Discover only train candidates. Strict discovery also requires manifest task IDs."""
    split = _split(manifest_path, allowed_factories, forbidden_factories)
    root = Path(tasks_root)
    _check_name(root, split)
    _check_name(root.resolve(), split)
    if (root / "private_eval/task_spec.json").is_file():
        candidates = [root]
    else:
        candidates = []
        for child in sorted(root.iterdir()):
            if child.name in split.known:
                if split.known[child.name][0] in split.train:
                    candidates.append(child)
            elif not strict_train_only and set(child.name.split("_")) & split.train:
                _check_name(child, split)
                if (child / "private_eval/task_spec.json").is_file():
                    candidates.append(child)
    paths = []
    for path in candidates:
        identity = _identity(path, split)
        if strict_train_only and identity["task_id"] not in split.known:
            raise ValueError(f"Task absent from training manifest: {identity['task_id']}")
        paths.append(path)
    if not paths:
        raise ValueError("No train tasks found for the selected manifest and tasks root")
    return paths


@contextmanager
def _sandbox(path, allow_python):
    # Explicit work roots inherit the temp directory ACL on Windows, including
    # the restricted runner's access. Each episode owns only its fresh directory.
    root = Path(tempfile.gettempdir()) / ("resched_" + uuid.uuid4().hex)
    root.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        with closing(ReschedSandboxClient(path, work_root=root, allow_python=allow_python,
                                          python_timeout_s=15.0)) as client:
            yield client
    finally:
        shutil.rmtree(root)


def _replay(path, record, allow_python):
    """Replay in a fresh sandbox, including observations and intentional schema errors."""
    with _sandbox(path, allow_python) as client:
        for step in record["steps"]:
            client.execute(**step["action"], thought=step["thought"])
            actual = client.steps[-1]
            if any(actual[k] != step[k] for k in (
                    "state_hash_before", "state_hash_after", "ok", "observation", "error", "code")):
                return False
        replay = client.finalize_and_verify()
        return all(replay[k] == record[k] for k in (
            "workspace_init_hash", "workspace_final_hash", "verdict", "score", "final_answer"))


def _messages(client, record):
    schemas = _format_tool_schemas_text([s.to_dict() for s in client.list_tools()])
    messages = [
        dict(role="system", content=f"{DEFAULT_SYSTEM_PROMPT}\nAvailable tools:\n{schemas}"),
        dict(role="user", content=(
            f"Task ID: {record['task_id']}. Inspect the workspace files and resolve any production "
            "disruption (or preserve baseline untouched if there is no conflict). "
            'Respond with strict JSON: {"thought": "...", "tool": "...", "args": {...}}.')),
    ]
    for step in record["steps"]:
        action = _action_json(step["thought"], **step["action"])
        if step["action"]["tool"] == "write_file" and len(action) > MAX_WRITE_MESSAGE_CHARS:
            raise ValueError(f"Write exceeds the message budget ({len(action)})")
        obs = step["observation"]
        if not isinstance(obs, str):
            obs = json.dumps(obs, ensure_ascii=False)
        if not step["ok"]:
            obs = f"ERROR({step['code']}): {step['error'] or obs}"
        messages.append(dict(role="assistant", content=action))
        messages.append(dict(role="tool", content=obs))
    return messages


def _verified_messages(client, record):
    if "replay_ok" not in record:
        record["replay_ok"] = _replay(client.task_dir, record, client.allow_python)
    if not record["replay_ok"]:
        raise RuntimeError(f"Replay mismatch for {record['task_id']}")
    return _messages(client, record)


def _export_sft(client, identity, strategy, chosen, repair):
    messages = _verified_messages(client, chosen)
    meta = dict(workspace_init_hash=chosen["workspace_init_hash"], workspace_final_hash=chosen["workspace_final_hash"],
                num_steps=chosen["num_steps"], replay_ok=chosen["replay_ok"],
                solution_fingerprint=chosen["solution_fingerprint"])
    return dict(**identity, strategy=strategy, self_repair=repair, verdict=chosen["verdict"],
                score=chosen["score"], messages=messages, metadata=meta)


def _export_fork(client, identity, strategy, chosen, other, bad, fork, fork_type):
    """Check the actual state at the last shared turn before separating the tails."""
    messages, negative = _verified_messages(client, chosen), _verified_messages(client, bad)
    initial = chosen["workspace_init_hash"]
    prefix = 2 + 2 * fork["step_count"]
    if (chosen["verdict"] == "FAIL"
            or (fork_type != "better_strategy_vs_suboptimal" and (not chosen["success"] or bad["success"]))
            or chosen["score"] <= bad["score"] or initial != bad["workspace_init_hash"]
            or initial != fork["sha256"] or messages[:prefix] != negative[:prefix]):
        raise RuntimeError("Invalid preference fork")
    while prefix < min(len(messages), len(negative)) and messages[prefix] == negative[prefix]:
        if messages[prefix+1] != negative[prefix+1]:
            raise RuntimeError("Inconsistent observation on shared prefix")
        prefix += 2
    index = (prefix - 2) // 2
    fork_hash = chosen["steps"][index]["state_hash_before"]
    if fork_hash != bad["steps"][index]["state_hash_before"]:
        raise RuntimeError("Mismatched workspace at preference fork")

    return dict(
        **identity, strategy=strategy, rejected_strategy=other, fork_type=fork_type, prompt_turn_count=prefix,
        prompt=messages[:prefix], chosen=messages[prefix:], rejected=negative[prefix:],
        chosen_verdict=chosen["verdict"], rejected_verdict=bad["verdict"],
        chosen_score=chosen["score"], rejected_score=bad["score"],
        score_margin=chosen["score"] - bad["score"],
        metadata=dict(workspace_init_hash=initial, chosen_workspace_init_hash=initial,
                      rejected_workspace_init_hash=bad["workspace_init_hash"],
                      fork_workspace_hash=fork_hash, source_verified=True,
                      replay_ok=chosen["replay_ok"] and bad["replay_ok"]))


def _read_plan(csv_text):
    return {(r["job_id"], int(r["op_idx"])): (r["machine_id"], int(r["start"]), int(r["end"]))
            for r in csv.DictReader(io.StringIO(csv_text))}


def _single_moves(plan, t, frozen):
    """Delay one row without crossing its job successor. Prefer the smallest shift."""
    order = sorted(plan, key=plan.get)
    moves = []
    for i, key in enumerate(order):
        machine, start, end = plan[key]
        if (start < t) != frozen:
            continue
        nxt = plan[order[i+1]] if i+1 < len(order) else None
        boundary = nxt[1] if nxt and nxt[0] == machine else math.inf
        # Leave capacity intact for a frozen move, or overlap the next row by one tick.
        if frozen and boundary == end or not frozen and boundary == math.inf:
            continue
        shift = 1 if frozen else boundary + 1 - end
        successor = plan.get((key[0], key[1]+1))
        if not successor or end + shift <= successor[1]:
            moves.append((shift, key, (machine, start + shift, end + shift)))
    for _, key, placement in sorted(moves):
        yield key, placement


def _near_miss(client, data, strategy, before, schedule, kind, *, repair):
    """Fork a verified schedule and keep only the intended verifier failure."""
    client.restore(schedule)
    plan = _read_plan((client.workspace.active_dir / "revised_schedule.csv").read_text(encoding="utf8"))
    if kind == "changelog_mismatch":
        log = json.loads(change_log(_read_plan(data["baseline_schedule.csv"]), plan))
        if log["changes"]:
            log["changes"].pop()
        else:
            log["status"] = "rescheduled"
        bad = _submit(client, json.dumps(log), repair=repair)
        failed = [c["name"] for c in bad["verification"]["checks"] if not c["passed"]]
        if bad["verdict"] != "PARTIAL" or failed != ["change_log_consistency"]:
            raise RuntimeError("Expected a feasible schedule with a mismatched change log")
        return bad

    frozen = kind == "frozen_move"
    expected = "frozen_prefix_immutability" if frozen else "machine_no_overlap"
    t = int(re.search(r"^t_disrupt: (\d+)", data["policies.yaml"], re.M)[1])
    for edit in _single_moves(plan, t, frozen):
        client.restore(before)
        log = _plan(client, strategy, data, edit, plan)
        bad = _submit(client, log, repair=repair)
        failed = [c["name"] for c in bad["verification"]["checks"] if not c["passed"]]
        if bad["verdict"] == "FAIL" and failed == [expected]:
            return bad


def _run_task(path, identity, strategies, allow_python, ratio, seed):
    identity = dict(identity, mode="code" if allow_python else "zerocode")
    rng = random.Random(f"{seed}/{identity['task_id']}")
    branches, records, repaired = {}, {}, {}
    rows, pairs = [], []
    skipped = 0

    @contextmanager
    def branch():
        nonlocal skipped
        try:
            yield
        except _OversizedWrite:
            skipped += 1

    with _sandbox(path, allow_python) as client:
        data = _inspect(client)
        fork = client.snapshot()
        for strategy in strategies:
            client.restore(fork)
            _prepare(client, strategy)
            before = client.snapshot() if allow_python else fork
            with branch():
                log = _plan(client, strategy, data)
                branches[strategy] = before, client.snapshot(), log
                records[strategy] = _submit(client, log)

        # Sample only verified passes, with seeded rounding of fractional counts.
        passed = [name for name, record in records.items() if record["success"]]
        count_to_repair = math.floor(len(passed) * ratio + rng.random())
        repairs = set(rng.sample(passed, count_to_repair))

        def submission(strategy, repair):
            if not repair:
                return records[strategy]
            if strategy not in repaired:
                _, schedule, log = branches[strategy]
                client.restore(schedule)
                repaired[strategy] = _submit(client, log, repair=True)
                if repaired[strategy]["workspace_final_hash"] != records[strategy]["workspace_final_hash"]:
                    raise RuntimeError("Self-repair changed the deliverables")
            return repaired[strategy]

        for strategy in passed:
            repair = strategy in repairs
            with branch():
                rows.append(_export_sft(client, identity, strategy, submission(strategy, repair), repair))

        @branch()
        def pair(strategy, other, kind, bad=None):
            # Match schema checks on both sides so repair itself cannot identify the winner.
            repair = strategy in repairs
            chosen = submission(strategy, repair)
            if bad is None:
                bad = submission(other, repair)
            pairs.append(_export_fork(client, identity, strategy, chosen, other, bad, fork, kind))

        feasible = [name for name, record in records.items()
                    if name != "fast_noop_audit" and record["verdict"] in ("PASS", "PARTIAL")
                    and record["verification"]["change_log_valid"]]
        # Compare all feasible solvers, including limit-stopped searches. A tie
        # provides no verified preference, regardless of the search method.
        feasible.sort(key=lambda name: (records[name]["verdict"] == "PASS", records[name]["score"]),
                      reverse=True)
        for better, worse in combinations(feasible, 2):
            if records[better]["score"] > records[worse]["score"]:
                pair(better, worse, "better_strategy_vs_suboptimal")

        if passed:
            # Rotate the source plans independently of the repair draw.
            kinds = ["changelog_mismatch", "frozen_move", "overlap"]
            if passed == ["fast_noop_audit"]:
                kinds = kinds[:1]
            for i, kind in enumerate(kinds):
                strategy = passed[i % len(passed)]
                before, schedule, _ = branches[strategy]
                with branch():
                    bad = _near_miss(client, data, strategy, before, schedule, kind, repair=strategy in repairs)
                    if bad:
                        other = "near_miss_single_overlap" if kind == "overlap" else f"near_miss_{kind}"
                        pair(strategy, other, f"pass_vs_{kind}", bad)
            noop = records.get("fast_noop_audit")
            if noop and not noop["success"]:
                pair(passed[0], "fast_noop_audit", "pass_vs_noop")
        return rows, pairs, {name: record["verdict"] for name, record in records.items()}, skipped


@lru_cache(maxsize=128)
def _structure(source):
    tree = ast.parse(source)
    # Node trigrams retain control-flow context without rewarding renaming.
    kinds = [type(node).__name__ for node in ast.walk(tree)]
    return tuple(kinds), set(zip(kinds, kinds[1:], kinds[2:]))


def compute_diversity_metrics(sft_rows) -> dict:
    """Measure SFT actions, excluding tool responses from the turn count.

    Similarity averages AST-node trigram Jaccard over cross-strategy row
    pairs. Without such a pair it is undefined, including in zero-code mode.
    """
    rows = list(sft_rows)
    counts = Counter(row["strategy"] for row in rows)
    entropy = -sum((n / len(rows)) * math.log2(n / len(rows)) for n in counts.values())
    turns, structures, solutions = [], set(), set()
    signatures = Counter()
    for row in rows:
        actions = [json.loads(m["content"]) for m in row["messages"] if m["role"] == "assistant"]
        turns.append(len(actions))
        code = []
        for action in actions:
            args = action["args"]
            if action["tool"] == "write_file" and args["path"].endswith(".py"):
                code.append(args["content"])
            elif action["tool"] == "run_python":
                code.append(args["code"])
        if code:
            source = "\n".join(code)
            signatures[row["strategy"], source] += 1
            structures.add(_structure(source)[0])
        if fingerprint := row.get("metadata", {}).get("solution_fingerprint"):
            solutions.add(fingerprint)
    total, pairs = 0.0, 0
    for ((a, left), n), ((b, right), m) in combinations(signatures.items(), 2):
        if a != b:
            x, y = _structure(left)[1], _structure(right)[1]
            total += n * m * (len(x & y) / len(x | y) if x or y else 1.0)
            pairs += n * m
    repaired = sum(bool(row.get("self_repair")) for row in rows)
    replay = [row["metadata"]["replay_ok"] for row in rows if "replay_ok" in row.get("metadata", {})]
    return dict(
        strategy_counts=dict(counts), strategy_shannon_entropy_bits=entropy,
        strategy_shannon_entropy_normalized=entropy / math.log2(len(counts)) if len(counts) > 1 else 0.0,
        code_similarity=total / pairs if pairs else None,
        unique_solution_fingerprints=len(solutions), unique_code_structures=len(structures),
        self_repair_count=repaired, self_repair_ratio_actual=repaired / len(rows) if rows else 0.0,
        sft_count=len(rows), replay_pass_rate=statistics.mean(replay) if replay else None,
        turn_count_stats=dict(min=min(turns), max=max(turns), mean=statistics.mean(turns),
                              median=statistics.median(turns)) if turns else {})


def _cap_noops(pairs):
    # n / (n + other) <= 1/4 iff 3n <= other. Preserve input order.
    other = sum(p["rejected_strategy"] != "fast_noop_audit" for p in pairs)
    if not other:
        return pairs
    remaining = other // 3
    kept = []
    for pair in pairs:
        if pair["rejected_strategy"] == "fast_noop_audit":
            if not remaining:
                continue
            remaining -= 1
        kept.append(pair)
    return kept


def explore(task_dirs, out_dir: Path | str, *, manifest_path=DEFAULT_MANIFEST, allowed_factories=None,
            forbidden_factories=(), allow_python: bool = True, strategies=None, include_self_repair: bool = True,
            self_repair_ratio: float = 0.25, max_tasks: int | None = None, workers: int = 1,
            seed: int = 42, strict_train_only: bool = False) -> dict:
    """Validate all tasks before limiting the batch. Write replay-verified SFT and DPO rows.

    Factory checks always apply. Strict mode additionally checks task membership.
    The repair fraction is rounded per task, reproducibly across worker counts.
    SFT requires a PASS. Optimality comparisons require two feasible schedules with valid logs.
    """
    split = _split(manifest_path, allowed_factories, forbidden_factories)
    tasks = [(Path(d), _identity(Path(d), split)) for d in task_dirs]
    if strict_train_only and any(info["task_id"] not in split.known for _, info in tasks):
        raise ValueError("Task absent from training manifest")
    if not 0 <= self_repair_ratio <= 1 or workers < 1 or (max_tasks is not None and max_tasks < 1):
        raise ValueError("Expected a ratio in [0, 1], positive workers and positive task limit")
    names = tuple(STRATEGIES if strategies is None else strategies)
    if not names or set(names) - STRATEGIES.keys() or len(set(names)) != len(names):
        raise ValueError(f"Expected distinct strategies from {list(STRATEGIES)}")
    tasks = tasks[:max_tasks]

    def run(task):
        return _run_task(*task, names, allow_python, self_repair_ratio if include_self_repair else 0, seed)

    sft, dpo = [], []
    skipped = 0
    outcomes = {name: Counter() for name in names}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows, pairs, verdicts, count_skipped in pool.map(run, tasks):
            sft.extend(rows)
            dpo.extend(pairs)
            skipped += count_skipped
            for name, verdict in verdicts.items():
                outcomes[name][verdict] += 1
    dpo = _cap_noops(dpo)
    factories = {info["factory_id"] for _, info in tasks}
    metrics = compute_diversity_metrics(sft)
    max_turns = metrics["turn_count_stats"].get("max", 0)
    for pair in dpo:
        turns = (len(pair["prompt"]) - 2 + max(len(pair["chosen"]), len(pair["rejected"]))) // 2
        max_turns = max(max_turns, turns)
    stats = dict(**metrics, dpo_pair_count=len(dpo), strategy_verdict_counts=outcomes, oversized_write_skips=skipped,
                 fork_type_counts=dict(Counter(p["fork_type"] for p in dpo)), max_steps_recommended=max_turns + 4,
                 task_ids=[info["task_id"] for _, info in tasks], strategies=list(names), seed=seed,
                 leakage_check_passed=factories <= split.train and not factories & split.banned,
                 train_factories=sorted(factories), val_overlap_count=len(factories & split.val),
                 test_overlap_count=len(factories & split.test), task_count=len(tasks))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train", sft), ("dpo_train", dpo)):
        with (out / f"{name}.jsonl").open("w", encoding="utf8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "diversity_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    return stats
