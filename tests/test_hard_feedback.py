from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resched_bench.hard_feedback import (
    WORLDS, certify, grade, make_case, make_dispatch, plan,
)
from scripts.run_hard_feedback_gate import run_factory, wrong_worlds
sys.path.pop(0)


@pytest.fixture(scope="module")
def case():
    return make_case("ft06", Random(20270101))


@pytest.fixture(scope="module")
def proof(case):
    return certify(case)


def test_observation_and_first_conflict_reveal_no_other_lot(case):
    lots = tuple(replace(lot, eta_time=10001 + i) for i, lot in enumerate(case.late_lots))
    private = replace(case, late_lots=lots)
    view = private.observe()
    assert view == case.observe()
    public = json.dumps(asdict(view))
    for forbidden in ("world", "eta_time", "optimal", "J*", "10001", "10002"):
        assert forbidden not in public

    first, second = sorted(
        private.releases("11"), key=lambda key: (case.baseline[key].start, key)
    )
    eta = private.releases("11")[first]
    expected = {"ok": False, "conflicts": [
        {"job_id": first[0], "op_idx": first[1], "earliest_start": eta}
    ]}
    assert make_dispatch(view, private.releases("11"))(case.baseline) == expected
    assert make_dispatch(view, {first: eta})(case.baseline) == expected
    assert make_dispatch(view, {first: eta, second: 99999})(case.baseline) == expected
    assert make_dispatch(view, {})(case.baseline) == {"ok": True, "conflicts": []}


@pytest.mark.parametrize("world", ["00", "11"])
def test_two_checks_per_episode_including_successes(case, world):
    dispatch = make_dispatch(case.observe(), case.releases(world))
    assert dispatch(case.baseline) == dispatch(case.baseline)
    with pytest.raises(RuntimeError, match="call limit"):
        dispatch(case.baseline)
    assert make_dispatch(case.observe(), case.releases(world))(case.baseline)["ok"] == (world == "00")


@pytest.mark.parametrize("frozen", [True, False])
def test_frozen_prefix_and_backdating_are_hard_failures(case, frozen):
    view = case.observe()
    row = next(e for e in view.baseline if (e.start < view.t_disrupt) == frozen)
    start = row.start + 1 if frozen else view.t_disrupt - 1
    edited = dict(case.baseline)
    edited[row.key()] = replace(row, start=start, end=start + row.end - row.start)
    response = make_dispatch(view, {})(edited)
    assert not response["ok"] and len(response["conflicts"]) == 1
    result = grade(case, "00", edited, 0)
    assert result["frozen_prefix_violations"] == 1
    assert result["objective"] is None and not result["passed"]


@pytest.mark.parametrize("violation", ["missing", "duration", "machine", "precedence", "overlap"])
def test_dispatch_checks_public_constraints(case, violation):
    schedule = dict(case.baseline)
    view = case.observe()
    row = next(e for e in view.baseline if e.start >= view.t_disrupt)
    if violation == "missing":
        del schedule[row.key()]
    elif violation == "duration":
        schedule[row.key()] = replace(row, end=row.end + 1)
    elif violation == "machine":
        schedule[row.key()] = replace(row, machine_id="wrong")
    else:
        # Shift a tight operation into its preceding job step or machine interval.
        row = next(
            e for e in view.baseline if e.start > view.t_disrupt
            and any(p.end == e.start and
                    (p.job_id == e.job_id if violation == "precedence" else p.machine_id == e.machine_id)
                    for p in view.baseline)
        )
        schedule[row.key()] = replace(row, start=row.start - 1, end=row.end - 1)
    assert not make_dispatch(view, {})(schedule)["ok"]
    assert grade(case, "00", schedule, 0)["objective"] is None


def test_optimal_costs_and_all_six_intersections(proof):
    assert proof["status"] == "OPTIMAL"
    assert tuple(proof["optima"]) == WORLDS
    assert len(proof["pairs"]) == 6
    assert all(p["joint_min"] > p["common_max"] for p in proof["pairs"])


def test_unproven_reference_cannot_be_certified(case, monkeypatch):
    monkeypatch.setattr(
        "resched_bench.hard_feedback.solve_reschedule",
        lambda *args, **kwargs: (case.baseline, 0, "FEASIBLE", 0.0),
    )
    with pytest.raises(RuntimeError, match="unproven optimum"):
        certify(case)


def test_overlapping_pass_sets_with_distinct_optima_are_rejected(case):
    # A very expensive first delay makes the second delay affordable within 10%.
    a, b = case.late_lots
    overlapping = replace(case, late_lots=(
        replace(a, eta_time=500),
        replace(b, eta_time=case.baseline[b.job_id, b.op_idx].start + 1),
    ))
    with pytest.raises(ValueError, match="overlapping PASS sets 10/11"):
        certify(overlapping)


def test_two_sequential_discoveries_and_final_grading(case, proof):
    view = case.observe()
    releases = case.releases("11")
    dispatch = make_dispatch(view, releases)
    discovered = {}

    def check(schedule):
        response = dispatch(schedule)
        conflict, = response["conflicts"]
        discovered[conflict["job_id"], conflict["op_idx"]] = conflict["earliest_start"]
        return response

    result = plan(view, check)
    assert discovered == releases
    assert grade(case, "11", result, proof["optima"]["11"])["passed"]
    assert not grade(case, "00", result, 0)["passed"]


def test_matched_control_is_wrong_and_balanced(case, proof):
    mapping = wrong_worlds(Random(7))
    assert set(mapping.values()) == set(WORLDS)
    assert all(w != mapping[w] for w in WORLDS)
    records = run_factory(case, proof, mapping)
    assert len(records) == 16
    for row in records:
        assert len(row["checks"]) <= 2
        assert row["frozen_prefix_violations"] == row["probe_frozen_prefix_violations"] == 0
        if row["strategy"] == "blind_v4":
            assert not row["checks"] and row["solver_calls"] == 1
            assert row["passed"] == (row["world"] == "00")
        elif row["strategy"] == "shuffled_feedback":
            assert row["feedback_world"] == mapping[row["world"]]
            assert not row["passed"]
        elif row["strategy"] == "rerun_after_feedback":
            assert row["passed"]
