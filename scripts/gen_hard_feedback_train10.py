"""Generate Train-10-only tool demonstrations and matched preference pairs on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from resched_bench.hard_feedback import (
    CHECK_LIMIT, Case, Dispatch, Schedule, Workspace, _solve_visible, certify,
    frozen_prefix_violations, grade, make_dispatch,
)
from scripts.build_ood_d_hard_feedback import (
    PINS, PIN_SHA, TRAIN10, checked_json, make_template, read_source, read_split,
)

SEED = 20270102
SYSTEM = (
    "Repair a fixed-route job shop. Each job is [id,release,due,weight,operations]. "
    "Each operation is [machine,baseline_start,duration], indexed from zero. "
    "Preserve starts before t_disrupt and never backdate other operations. "
    "Minimize weighted tardiness plus shift costs. Up to two nonterminal operations "
    'may have hidden material delays. Reply with one JSON object {"thought":"","tool":name,"args":{...}} per turn. '
    "check_dispatch(schedule) reports only the first conflict and earliest_start, "
    "in (start,job_id,op_idx) order. Two checks maximum, including successful checks. "
    "solve(releases) reoptimizes from all supplied {job_id,op_idx,earliest_start} bounds. "
    "At most two solves. submit_schedule(schedule) is final. A schedule is a list "
    "of [job_id,op_idx,new_start] changes relative to baseline. [] means unchanged."
)


def pinned_train_sources() -> dict[str, str]:
    """Only consult source fingerprints, never OOD tasks or results."""
    known = checked_json(PINS, PIN_SHA)["forbidden"]
    return {fid: known[fid] for fid in TRAIN10}


def train_sources(split: dict) -> dict[str, str]:
    train = set(TRAIN10)
    held_out = set(split["val_factories"] + split["test_factories"])
    sources = {row["factory_id"]: row["source_sha256"] for row in split["train_tasks"]}
    if (set(split["train_factories"]) != train or sources != pinned_train_sources() or train & held_out
            or len(set(sources.values())) != len(train)
            or any(sources[r["factory_id"]] != r["source_sha256"] for r in split["train_tasks"])
            or any(r["factory_id"] in train or r["source_sha256"] in sources.values()
                   for part in ("val_tasks", "test_tasks") for r in split[part])):
        raise ValueError("Train-10 leakage or inconsistent split")
    return sources


def message(role: str, body: dict) -> dict:
    return {"role": role, "content": json.dumps(body, separators=(",", ":"))}


def action(tool: str, **args) -> dict:
    return message("assistant", {"thought": "", "tool": tool, "args": args})


def initial_messages(view: Workspace) -> list[dict]:
    """Agent input for training and evaluation. No task identifier or private fields."""
    routes = {j.job_id: [] for j in view.jobs}
    for e in sorted(view.baseline, key=lambda row: row.key()):
        routes[e.job_id].append([e.machine_id, e.start, e.end - e.start])
    public = dict(t_disrupt=view.t_disrupt, nervousness_weight=view.nervousness_weight,
                  shift_fixed_cost=view.shift_fixed_cost,
                  jobs=[[j.job_id, j.release_time, j.due_date, j.tardiness_weight, routes[j.job_id]]
                        for j in view.jobs])
    return [{"role": "system", "content": SYSTEM}, message("user", public)]


def expand(view: Workspace, changes: list) -> Schedule:
    """Decode an explicit schedule. Routes, durations and unlisted starts stay fixed."""
    if not isinstance(changes, list):
        raise ValueError("Expected a list of schedule changes")
    result = {e.key(): e for e in view.baseline}
    seen = set()
    for jid, op, start in changes:
        key = jid, op
        if key in seen or key not in result or type(op) is not int or type(start) is not int:
            raise ValueError("Invalid schedule change")
        seen.add(key)
        e = result[key]
        result[key] = replace(e, start=start, end=start + e.end - e.start)
    return result


def solve(view: Workspace, releases: list[dict]) -> dict:
    """Public re-solve tool. It knows only the bounds the agent explicitly supplies."""
    if (not isinstance(releases, list) or len(releases) > CHECK_LIMIT
            or any(not isinstance(r, dict) or set(r) != {"job_id", "op_idx", "earliest_start"}
                   or type(r["op_idx"]) is not int or not isinstance(r["job_id"], str)
                   for r in releases)):
        raise ValueError("Invalid release list")
    known = {(r["job_id"], r["op_idx"]): r["earliest_start"] for r in releases}
    horizon = sum(e.end - e.start for e in view.baseline) * 2
    if (len(known) != len(releases) or not known.keys() <= {e.key() for e in view.baseline}
            or any(type(t) is not int or not 0 <= t <= horizon for t in known.values())):
        raise ValueError("Invalid release bound")
    schedule = _solve_visible(view, known, None)
    return {"schedule": [[e.job_id, e.op_idx, schedule[e.key()].start] for e in view.baseline
                         if schedule[e.key()] != e]}


def demonstrate(view: Workspace, dispatch: Dispatch) -> list[dict]:
    """A single policy for all worlds, including the early-stop decision."""
    messages = initial_messages(view)
    changes, releases = [], []
    keys = {e.key() for e in view.baseline}
    last = max((e for e in view.baseline if (e.job_id, e.op_idx + 1) in keys),
               key=lambda e: (e.start, e.key()))
    for _ in range(CHECK_LIMIT):
        schedule = expand(view, changes)
        if frozen_prefix_violations(view, schedule):
            raise ValueError("Frozen prefix changed in probe")
        messages.append(action("check_dispatch", schedule=changes))
        reply = dispatch(schedule)
        messages.append(message("tool", reply))
        if reply["ok"]:
            break
        conflict, = reply["conflicts"]
        releases.append(conflict)
        messages.append(action("solve", releases=releases))
        result = solve(view, releases)
        messages.append(message("tool", result))
        changes = result["schedule"]
        # If the first baseline conflict was the last possible delayed operation,
        # no earlier delay could have gone unreported on that probe.
        if (conflict["job_id"], conflict["op_idx"]) == last.key():
            break
    messages.append(action("submit_schedule", schedule=changes))
    return messages


def training_case(template: Case, rng: Random, *, last_lot: bool, group: int) -> Case:
    """Vary the freeze time and delay sizes. Include genuine one-check repairs."""
    span = max(e.end for e in template.baseline.values())
    lots = list(template.late_lots)
    freeze = template.disruption.t_disrupt
    eligible = sorted(
        (e for e in template.baseline.values() if (e.job_id, e.op_idx + 1) in template.baseline),
        key=lambda e: (e.start, e.key()), reverse=True,
    )
    last = eligible[0]
    if last_lot:
        other = next(e for e in eligible
                     if e.job_id != last.job_id and e.machine_id != last.machine_id)
        freeze = min(freeze, other.start)
        lots = [replace(lot, job_id=e.job_id, op_idx=e.op_idx)
                for lot, e in zip(lots, (other, last), strict=True)]
    else:
        # A conflict on the final eligible operation triggers the one-check shortcut.
        # Keep both single-delay worlds eligible for a successful second probe.
        for i, lot in enumerate(lots):
            if (lot.job_id, lot.op_idx) == last.key():
                other = lots[1 - i]
                machine = template.baseline[other.job_id, other.op_idx].machine_id
                earlier = next(e for e in eligible[1:]
                               if e.job_id != other.job_id and e.machine_id != machine)
                lots[i] = replace(lot, job_id=earlier.job_id, op_idx=earlier.op_idx)
                freeze = min(freeze, earlier.start)
    # Offset after clipping to eligible rows, so short horizons also vary by group.
    freeze -= (group % 10) * max(1, span // 100)
    delayed = tuple(replace(lot, eta_time=template.baseline[lot.job_id, lot.op_idx].start
                            + rng.randint(8 * span // 100, 25 * span // 100)) for lot in lots)
    return replace(template, disruption=replace(template.disruption, t_disrupt=freeze),
                   late_lots=delayed)


def submitted(view: Workspace, messages: list[dict]) -> Schedule:
    final = json.loads(messages[-1]["content"])
    if final["tool"] != "submit_schedule":
        raise ValueError("Missing submission")
    return expand(view, final["args"]["schedule"])


def preference(row: dict, case: Case, optimum: int, kind: str) -> dict:
    """Fork under the exact same observed history. A rejected submission must fail."""
    messages = row["messages"]
    view = case.observe()
    if kind == "frozen_prefix":
        fork = len(messages) - 1
        e = next(e for e in view.baseline if e.start < view.t_disrupt)
        bad = json.loads(messages[-1]["content"])["args"]["schedule"]
        bad.append([e.job_id, e.op_idx, e.start + 1])
    elif kind == "blind":
        # No tool output, including the first conflict, can appear in a blind prompt.
        fork = 2
        bad = []
    elif kind == "ignore_feedback":
        # The second check has just invalidated the first repair.
        fork = len(messages) - 3
        bad = json.loads(messages[fork - 2]["content"])["args"]["schedule"]
    else:
        raise ValueError(f"Unknown rejection: {kind}")
    rejected = [action("submit_schedule", schedule=bad)]
    if grade(case, "11", submitted(view, rejected), optimum)["passed"]:
        raise ValueError("Rejected submission unexpectedly passed")
    return {k: v for k, v in row.items() if k not in ("messages", "category")} | {
        "category": "negative", "rejection": kind,
        "prompt": messages[:fork], "chosen": messages[fork:], "rejected": rejected,
    }


def generate_factory(template: Case, groups: int, rng: Random) -> tuple[list, list]:
    fid = template.instance.factory_id
    if fid not in TRAIN10 or pinned_train_sources()[fid] != template.instance.source_sha256:
        raise ValueError(f"Non-Train-10 factory or source: {fid}")
    sft, dpo = [], []
    for group in range(groups):
        # Alternate the rechecked delay across groups and factories, even for odd group counts.
        single = (("01", False), ("10", False))[(group + TRAIN10.index(fid)) % 2]
        for index, (world, last_lot) in enumerate((("00", True), ("01", True),
                                                   single, ("11", False))):
            category = ("clean", "one_call", "single_delay", "progressive")[index]
            for _ in range(40):
                case = training_case(template, rng, last_lot=last_lot, group=group)
                view = case.observe()
                try:
                    proof = certify(case)
                except ValueError as exc:
                    if "overlapping PASS sets" not in str(exc):
                        raise
                    continue
                messages = demonstrate(view, make_dispatch(view, case.releases(world)))
                optimum = proof["optima"][world]
                verdict = grade(case, world, submitted(view, messages), optimum)
                tools = [json.loads(m["content"])["tool"] for m in messages if m["role"] == "assistant"]
                if (verdict["passed"] and not verdict["frozen_prefix_violations"]
                        and tools.count("check_dispatch") == (1, 1, 2, 2)[index]
                        and tools.count("solve") == (0, 1, 1, 2)[index]):
                    break
            else:
                raise RuntimeError(f"{fid}: no validated {category} demonstration")
            row = dict(task_id=f"train_hf_{fid}_{group:03}_{index}", factory_id=fid,
                       source_sha256=template.instance.source_sha256, category=category, world=world,
                       messages=messages)
            sft.append(row)
            if world == "11":
                kind = ("ignore_feedback", "blind", "frozen_prefix")[group % 3]
                dpo.append(preference(row, case, optimum, kind))
    return sft, dpo


def audit_rows(sft: list, dpo: list, sources: dict, groups: int) -> dict:
    rows = sft + dpo
    if (sources != pinned_train_sources() or {r["factory_id"] for r in rows} != set(TRAIN10)
            or any(r["source_sha256"] != sources[r["factory_id"]] for r in rows)):
        raise ValueError("Train-10 leakage in output")
    counts = Counter(r["category"] for r in rows)
    categories = ("clean", "one_call", "single_delay", "progressive")
    if (groups < 1 or Counter((r["factory_id"], r["category"]) for r in sft)
            != {(fid, cat): groups for fid in TRAIN10 for cat in categories}
            or Counter(r["world"] for r in sft if r["category"] == "single_delay")
            != {"01": len(TRAIN10) * groups // 2, "10": len(TRAIN10) * groups // 2}
            or Counter((r["factory_id"], r["category"]) for r in dpo)
            != {(fid, "negative"): groups for fid in TRAIN10}):
        raise ValueError("Expected 40/40/20 mix")
    return dict(train_factories=TRAIN10, source_sha256=sources, groups_per_factory=groups,
                val=0, test=0, ood=0, seed=SEED,
                sft=len(sft), dpo=len(dpo), counts=dict(counts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--groups-per-factory", type=int, default=5)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if args.groups_per_factory < 1 or out.exists() or out.is_relative_to(ROOT / "training/npu_results"):
        parser.error("Use a positive group count and a new directory outside the results archives")
    sources = train_sources(read_split())
    rng = Random(SEED)
    sft, dpo = [], []
    for fid in TRAIN10:
        raw = read_source(ROOT / "data/orlib_raw" / fid, fid, sources[fid])
        demos, pairs = generate_factory(make_template(raw), args.groups_per_factory, rng)
        sft.extend(demos)
        dpo.extend(pairs)
        print(f"{fid}: {len(demos)} verified demonstrations, {len(pairs)} preferences", flush=True)
    report = audit_rows(sft, dpo, sources, args.groups_per_factory)
    out.mkdir(parents=True, exist_ok=False)
    report["sha256"] = {}
    for name, rows in (("sft_train.jsonl", sft), ("dpo_train.jsonl", dpo)):
        rng.shuffle(rows)
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        with (out / name).open("xb") as stream:
            stream.write(raw)
        report["sha256"][name] = sha256(raw).hexdigest()
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
