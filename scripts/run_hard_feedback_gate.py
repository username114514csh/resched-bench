"""Run the fixed Train-only CPU gate. Output is private evaluation data."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter_ns

import ortools

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from resched_bench.hard_feedback import (
    DEV_FACTORIES, SOLVE_DET_TIME, SOLVE_SECONDS, SOLVE_SEED, WORLDS,
    Case, Dispatch, Schedule, certify, frozen_prefix_violations, grade, make_case, make_dispatch, plan,
)

OUTPUT = ROOT / "build" / "hard_feedback" / "summary.json"
ETA_SEED = 20270101
SHUFFLE_SEED = 317
ADAPTIVE = ("rerun_after_feedback", "incremental_repair")
STRATEGIES = ("blind_v4", *ADAPTIVE, "shuffled_feedback")


def wrong_worlds(rng: Random) -> dict[str, str]:
    """Sample a derangement so each feedback world is used exactly once."""
    sources = list(WORLDS)
    while True:
        rng.shuffle(sources)
        if all(w != source for w, source in zip(WORLDS, sources)):
            return dict(zip(WORLDS, sources))


def record_checks(dispatch: Dispatch, probes: list[tuple[Schedule, dict]]) -> Dispatch:
    def check_dispatch(schedule: Schedule) -> dict:
        response = dispatch(schedule)
        probes.append((schedule, response))
        return response

    return check_dispatch


def run_factory(case: Case, proof: dict, shuffle: dict[str, str]) -> list[dict]:
    view = case.observe()
    records = []
    blind = None
    reruns = {}
    for strategy in STRATEGIES:
        for world in WORLDS:
            source = shuffle[world] if strategy == "shuffled_feedback" else world
            probes = []
            tool = None
            if strategy != "blind_v4":
                tool = record_checks(make_dispatch(view, case.releases(source)), probes)

            start = perf_counter_ns()
            schedule = plan(view, tool, incremental=strategy == "incremental_repair")
            elapsed = perf_counter_ns() - start
            # Audit determinism and matched compute without reusing any solution.
            if strategy == "blind_v4":
                if blind is not None and schedule != blind:
                    raise RuntimeError("Blind submissions differ across identical workspaces")
                blind = schedule
            elif strategy == "rerun_after_feedback":
                reruns[world] = (schedule, probes)
            elif strategy == "shuffled_feedback":
                if source == world or (schedule, probes) != reruns[source]:
                    raise RuntimeError("Unmatched shuffled control")
            records.append({
                "factory": case.instance.factory_id, "world": world, "strategy": strategy,
                "feedback_world": source if tool else None,
                "checks": [response for _, response in probes],
                "solver_calls": 1 + sum(not response["ok"] for _, response in probes),
                "probe_frozen_prefix_violations": sum(
                    frozen_prefix_violations(view, proposal) for proposal, _ in probes
                ),
                "wall_ns": elapsed,
                **grade(case, world, schedule, proof["optima"][world]),
            })
    return records


def summarize(records: list[dict]) -> dict:
    expected = {(f, w) for f in DEV_FACTORIES for w in WORLDS}
    n = len(expected)
    metrics = {}
    for strategy in STRATEGIES:
        rows = [r for r in records if r["strategy"] == strategy]
        if len(rows) != n or {(r["factory"], r["world"]) for r in rows} != expected:
            raise ValueError("Incomplete or duplicated factory/world matrix")
        passed = sum(r["passed"] for r in rows)
        metrics[strategy] = {
            "passed": passed, "episodes": n, "pass_pct": 100 * passed / n,
            "frozen_prefix_violations": sum(r["frozen_prefix_violations"] for r in rows),
            "probe_frozen_prefix_violations": sum(r["probe_frozen_prefix_violations"] for r in rows),
            "solver_calls": sum(r["solver_calls"] for r in rows),
            "dispatch_calls": sum(len(r["checks"]) for r in rows),
            "mean_wall_ms": sum(r["wall_ns"] for r in rows) / (n * 1_000_000),
        }
    best = max(ADAPTIVE, key=lambda s: metrics[s]["passed"])
    wins = metrics[best]["passed"]
    drop = wins - metrics["shuffled_feedback"]["passed"]
    criteria = {
        "blind_lt_40pct": 100 * metrics["blind_v4"]["passed"] < 40 * n,
        "best_adaptive_ge_75pct": 100 * wins >= 75 * n,
        "drop_ge_25pp": 100 * drop >= 25 * n,
        "zero_adaptive_frozen_violations": all(
            metrics[s]["frozen_prefix_violations"] == metrics[s]["probe_frozen_prefix_violations"] == 0
            for s in ADAPTIVE
        ),
    }
    return {
        "metrics": metrics, "best_adaptive": best, "drop_pp": 100 * drop / n,
        "incremental_minus_rerun_passes": (
            metrics["incremental_repair"]["passed"] - metrics["rerun_after_feedback"]["passed"]
        ),
        "criteria": {k: "GATE_PASS" if ok else "GATE_FAIL" for k, ok in criteria.items()},
        "verdict": "GATE_PASS" if all(criteria.values()) else "GATE_FAIL",
    }


def main() -> int:
    start = perf_counter_ns()
    eta_rng, shuffle_rng = Random(ETA_SEED), Random(SHUFFLE_SEED)
    certificates = {}
    records = []
    for factory in DEV_FACTORIES:
        case = make_case(factory, eta_rng)
        proof = certify(case)
        public = json.dumps(asdict(case.observe()), sort_keys=True).encode()
        certificates[factory] = {
            "workspace_sha256": sha256(public).hexdigest(),
            "t_disrupt": case.disruption.t_disrupt,
            "private_lots": [lot.to_dict() for lot in case.late_lots],
            **proof,
        }
        records.extend(run_factory(case, proof, wrong_worlds(shuffle_rng)))
        print(factory, proof["optima"], flush=True)

    summary = summarize(records)
    report = {
        **summary, "world_order": WORLDS, "certificates": certificates,
        "blind_ceiling_pct": 100 / len(WORLDS),
        "config": {
            "ortools": ortools.__version__, "workers": 1, "solve_seed": SOLVE_SEED,
            "agent_call_wall_s": SOLVE_SECONDS, "agent_call_det_time": SOLVE_DET_TIME,
            "eta_seed": ETA_SEED, "shuffle_seed": SHUFFLE_SEED,
            "shuffled_policy": "rerun_after_feedback",
            "timing": "Agent planning including dispatch, excluding generation, proof and grading",
        },
        "elapsed_s": (perf_counter_ns() - start) / 1e9, "records": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(OUTPUT)
    return int(summary["verdict"] != "GATE_PASS")


if __name__ == "__main__":
    raise SystemExit(main())
