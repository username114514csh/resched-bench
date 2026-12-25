from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from resched_bench.dataflow_adapter import (
    DataFlowReschedClient,
    SnapshotIntegrityError,
    SnapshotTreeExplorer,
    export_dpo_pairs_jsonl,
    export_msswift_sft_jsonl,
    verl_compute_score,
    verl_reward_fn,
)
from resched_bench.exporter import export_split_manifest
from resched_bench.generator import V03_PLAN, generate_task_pack
from resched_bench.models import SCENARIOS, ScheduleEntry
from resched_bench.orlib_parser import parse_instance, sha256_file
from resched_bench.solver import compute_objective, compute_slot_penalty
from resched_bench.verifier import _make_log, _write_schedule_and_log, calibrate_task, load_task_private, verify_workspace

ROOT = Path(__file__).resolve().parent.parent
ORLIB_DIR = ROOT / "data" / "orlib_raw"
FJSP_DIR = ROOT / "data" / "fjsp_raw"
TASKS_V03 = ROOT / "tasks_v03"
V03_TASKS = sorted(p.parent.parent for p in TASKS_V03.glob("*/private_eval/task_spec.json"))
COLS = ["job_id", "op_idx", "machine_id", "start", "end"]


def _reference(task_dir: Path) -> tuple[dict, dict]:
    ref = json.loads((task_dir / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
    sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"]))
        for r in ref["reference_schedule"]
    }
    return ref, sched


def _csv(rows) -> str:
    return "\n".join([",".join(COLS)] + [",".join(str(r[c]) for c in COLS) for r in rows]) + "\n"


def _quality(report) -> dict:
    """Evidence of the verifier's objective check, wherever it sits in the report."""

    def walk(x):
        if isinstance(x, dict):
            if "objective_value" in x and "slot_penalty" in x:
                yield x
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)

    return next(walk(report.to_dict()))


@pytest.fixture(scope="module")
def rush_task(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("v03") / "la04_rush"
    return generate_task_pack(ORLIB_DIR / "la04", out, "export_rush_order", coupled=True)


# --------------------------------------------------------------------------- data


def test_data_sources_match_files_on_disk() -> None:
    text = (ROOT / "data" / "DATA_SOURCES.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| `(\w+)` \| (https://\S+) \| (\d+) \| `([0-9a-f]{64})` \|", text)
    listed = {name: (url, int(size), sha) for name, url, size, sha in rows}
    on_disk = {p.stem: p for d in (ORLIB_DIR, FJSP_DIR) for p in d.iterdir() if p.is_file()}
    assert set(listed) == set(on_disk)
    for name, path in on_disk.items():
        url, size, sha = listed[name]
        assert url.rsplit("/", 1)[-1] == path.name
        assert size == path.stat().st_size
        assert sha == hashlib.sha256(path.read_bytes()).hexdigest() == sha256_file(path)


def test_fjsp_parses_with_eligible_machines_and_jsp_stays_single_route() -> None:
    flex = parse_instance(FJSP_DIR / "mk01.txt")
    assert (len(flex.jobs), flex.num_machines, flex.is_flexible) == (10, 6, True)
    assert any(len(op.machine_options()) > 1 for op in flex.operations)
    jsp = parse_instance(ORLIB_DIR / "ft06")
    assert not jsp.is_flexible
    assert all("eligible_machines" not in op.to_dict() for op in jsp.operations)


# --------------------------------------------------------------------------- objective agreement


@pytest.mark.parametrize("task_dir", V03_TASKS, ids=lambda p: p.name)
def test_slot_penalty_and_objective_agree_exactly(task_dir: Path, tmp_path: Path) -> None:
    ref, opt = _reference(task_dir)
    _, _, instance, disruption, baseline = load_task_private(task_dir)
    with (task_dir / "public_workspace" / "shipping_slots.csv").open(encoding="utf-8", newline="") as fh:
        slots = {r["slot_id"]: r for r in csv.DictReader(fh)}
    late = {
        k: (e if e.start < disruption.t_disrupt else ScheduleEntry(e.job_id, e.op_idx, e.machine_id, e.start + 5000, e.end + 5000))
        for k, e in opt.items()
    }
    penalties = []
    for name, sched in (("optimal", opt), ("all_late", late)):
        _write_schedule_and_log(tmp_path / name, sched, _make_log(baseline, sched, disruption.cancelled_operations))
        report = verify_workspace(task_dir, tmp_path / name)
        quality = _quality(report)
        total = compute_objective(instance, baseline, sched, disruption)[0]
        penalty, missed = compute_slot_penalty(instance, sched, disruption)
        assert report.objective_value == quality["objective_value"] == total
        assert quality["slot_penalty"] == penalty
        # Recompute every reported miss from the public CSV alone.
        ends: dict[str, int] = {}
        for e in sched.values():
            ends[e.job_id] = max(ends.get(e.job_id, 0), e.end)
        for m in missed:
            slot = slots[m["slot_id"]]
            assert ends[m["job_id"]] == m["completion"] > int(slot["cutoff_time"])
            assert m["penalty"] == int(slot["missed_cutoff_penalty"])
        assert penalty == sum(m["penalty"] for m in missed)
        penalties.append(penalty)
    assert compute_objective(instance, baseline, opt, disruption)[0] == ref["optimal_objective"]
    assert penalties[0] == ref["optimal_slot_penalty"]
    assert penalties[1] > penalties[0]


def test_slot_penalty_is_a_step_at_the_cutoff(rush_task: Path) -> None:
    _, sched = _reference(rush_task)
    _, _, instance, disruption, _ = load_task_private(rush_task)
    slots = {s.slot_id: s for s in instance.shipping_slots}
    job = next(j for j in instance.jobs if j.shipping_slot_id in slots)
    slot = slots[job.shipping_slot_id]
    key = max(k for k in sched if k[0] == job.job_id)

    def penalty(end: int) -> int:
        e = sched[key]
        moved = {**sched, key: ScheduleEntry(e.job_id, e.op_idx, e.machine_id, end - (e.end - e.start), end)}
        return compute_slot_penalty(instance, moved, disruption)[0]

    on_time = penalty(slot.cutoff_time)
    assert penalty(slot.cutoff_time - 10) == on_time
    assert penalty(slot.cutoff_time + 1) == penalty(slot.cutoff_time + 500) == on_time + slot.missed_cutoff_penalty


def test_legacy_tasks_have_no_slot_penalty() -> None:
    legacy = sorted(p.parent.parent for p in (ROOT / "tasks").glob("*/private_eval/task_spec.json"))
    assert legacy
    for task_dir in legacy:
        _, sched = _reference(task_dir)
        _, _, instance, disruption, _ = load_task_private(task_dir)
        assert compute_slot_penalty(instance, sched, disruption) == (0, [])


# --------------------------------------------------------------------------- scenarios and pack


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_each_scenario_generates_solves_and_calibrates(scenario: str, tmp_path: Path) -> None:
    task_dir = generate_task_pack(ORLIB_DIR / "la04", tmp_path / scenario, scenario, coupled=True)
    ref, _ = _reference(task_dir)
    assert ref["solver_status"] == "OPTIMAL"
    assert ref["solver_wall_s"] <= 15.0
    assert (ref["optimal_objective"] == 0) == (scenario == "clean_no_conflict")
    for name in ("shipping_slots.csv", "inventory_lots.csv", "maintenance_log.json"):
        assert (task_dir / "public_workspace" / name).is_file()
    cal = calibrate_task(task_dir)
    assert len(cal.fixtures) == 5
    assert cal.all_matched, [f for f in cal.fixtures if not f.matched]


def test_v03_pack_covers_the_plan() -> None:
    assert len(V03_TASKS) == len(V03_PLAN) == 24
    specs = [json.loads((t / "private_eval" / "task_spec.json").read_text(encoding="utf-8")) for t in V03_TASKS]
    scenarios = [s["disruption"]["scenario"] for s in specs]
    assert {s: scenarios.count(s) for s in SCENARIOS} == {s: 4 for s in SCENARIOS}
    assert len({s["factory_id"] for s in specs}) == 10
    for t, spec in zip(V03_TASKS, specs):
        ref, _ = _reference(t)
        assert max(ref["solver_wall_s"], spec["baseline_solver_wall_s"]) <= 15.0, t.name
        assert (ref["solver_status"] == "OPTIMAL") == (ref["proven_gap_pct"] == 0), t.name
        assert not list((t / "public_workspace").rglob("*reference*"))


@pytest.mark.parametrize("task_dir", V03_TASKS, ids=lambda p: p.name)
def test_v03_pack_calibrates(task_dir: Path) -> None:
    cal = calibrate_task(task_dir)
    assert len(cal.fixtures) == 5
    assert cal.all_matched, [f for f in cal.fixtures if not f.matched]


def test_factory_grouped_split_has_no_leakage(tmp_path: Path) -> None:
    factories = {json.loads((t / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))["factory_id"] for t in V03_TASKS}
    heldout = sorted(factories)[:3]
    m = export_split_manifest(TASKS_V03, heldout, tmp_path / "split.json")
    train, held = m["train_tasks"], m["heldout_tasks"]
    assert len(train) + len(held) == 24 and train and held
    assert set(m["heldout_factories"]) == set(heldout)
    for key in ("task_id", "factory_id", "source_sha256"):
        assert {e[key] for e in train}.isdisjoint({e[key] for e in held}), key


# --------------------------------------------------------------------------- tree exploration


def _tree_proposer(task_dir: Path):
    """Root branches: good deliverables, polluting junk then finish, bare finish. All three claim success."""
    ref, _ = _reference(task_dir)
    good = _csv(ref["reference_schedule"])
    log = json.dumps(ref["reference_change_log"])
    baseline = (task_dir / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")

    def propose(state):
        history = state["history"]
        if not history:
            return [
                {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": good}, "thought": "optimal plan"},
                {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": baseline}, "thought": "keep baseline"},
                {"tool": "finish", "args": {"answer": "success"}, "thought": "claim success"},
            ]
        if len(history) == 1:
            return [
                {"tool": "write_file", "args": {"path": "change_log.json", "content": log}},
                {"tool": "write_file", "args": {"path": "change_log.json", "content": "{}"}},
            ]
        return [{"tool": "finish", "args": {"answer": "success"}}]

    return propose


@pytest.fixture(scope="module")
def tree(rush_task: Path) -> dict:
    return SnapshotTreeExplorer(rush_task, _tree_proposer(rush_task)).explore()


def test_tree_has_zero_sibling_pollution(tree: dict, rush_task: Path) -> None:
    assert tree["rollback_checks"] and len(tree["rollback_checks"]) == tree["num_nodes"]
    assert all(c["expected"] == c["restored"] for c in tree["rollback_checks"])
    root_children = tree["tree"]["children"]
    assert len(root_children) == 3
    assert {c["parent_hash"] for c in root_children} == {tree["workspace_init_hash"]}
    # Replaying each path alone in a fresh workspace gives the same hashes and verdict.
    for traj in tree["trajectories"]:
        with DataFlowReschedClient(rush_task) as client:
            for step in traj["steps"]:
                client.execute(step["action"]["tool"], step["action"]["args"], thought=step["thought"])
            alone = client.finalize()
        assert [s["state_hash_after"] for s in alone["steps"]] == [s["state_hash_after"] for s in traj["steps"]]
        assert (alone["workspace_final_hash"], alone["verdict"], alone["score"]) == (
            traj["workspace_final_hash"], traj["verdict"], traj["score"])


def test_finish_never_grants_success(tree: dict) -> None:
    trajs = tree["trajectories"]
    assert all(t["submitted"] and t["final_answer"] == "success" for t in trajs)
    assert [t["verdict"] for t in trajs].count("PASS") == tree["num_success"] == 1
    for t in trajs:
        assert t["success"] == (t["verdict"] == "PASS") == (t["verification"]["verdict"] == "PASS")
        assert t["score"] == t["verification"]["score"]
    bare = next(t for t in trajs if t["num_steps"] == 1)
    assert (bare["success"], bare["verdict"]) == (False, "FAIL")


def test_tampered_snapshot_is_detected(rush_task: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Hardened run_python must block attempts to reach ../.snapshots directly.
    code = "import pathlib; [(p / 'evil.txt').write_text('x') for p in pathlib.Path('../.snapshots').iterdir()]"

    def propose_escape(state):
        if state["depth"] == 0:
            return [{"tool": "run_python", "args": {"code": code}}, {"tool": "finish", "args": {"answer": "x"}}]
        return []

    out = SnapshotTreeExplorer(rush_task, propose_escape).explore()
    first_step = out["tree"]["children"][0]
    assert first_step["ok"] is False

    # 2. If an external fault tampers with a stored snapshot on disk, restore() must raise SnapshotIntegrityError.
    orig_snapshot = DataFlowReschedClient.snapshot

    def corrupting_snapshot(self, worker_id=None):
        snap = orig_snapshot(self, worker_id=worker_id)
        snap_dir = self.session(worker_id).workspace._snapshots[snap["snap_id"]]
        (snap_dir / "evil.txt").write_text("tampered", encoding="utf-8")
        return snap

    monkeypatch.setattr(DataFlowReschedClient, "snapshot", corrupting_snapshot)

    def propose_two(state):
        if state["depth"] == 0:
            return [{"tool": "list_files", "args": {}}, {"tool": "finish", "args": {"answer": "x"}}]
        return []

    with pytest.raises(SnapshotIntegrityError):
        SnapshotTreeExplorer(rush_task, propose_two).explore()


def test_client_matches_dataflow_call_shape(rush_task: Path) -> None:
    with DataFlowReschedClient(rush_task) as client:
        a, b = client.new_worker_id(), client.new_worker_id()
        assert client.create_session("resched", worker_id=a) == a
        assert client.execute("fs:write_file", {"path": "x.txt", "content": "1"}, worker_id=a, timeout=5).ok
        assert "x.txt" in client.execute("list_files", {}, worker_id=a).observation
        assert "x.txt" not in client.execute("list_files", {}, worker_id=b).observation
        res = client.execute("finish", {"answer": "done"}, worker_id=a)
        assert res.is_final and "success" not in res.to_dict()
        assert client.execute("list_files", {}, worker_id=a).code == 4090
        client.destroy_session("resched", worker_id=a)
        assert "x.txt" not in client.execute("list_files", {}, worker_id=a).observation


# --------------------------------------------------------------------------- exports


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_msswift_sft_export(tree: dict, tmp_path: Path) -> None:
    out = tmp_path / "sft.jsonl"
    assert export_msswift_sft_jsonl(tree["trajectories"], out) == 1
    (row,) = _read_jsonl(out)
    assert row["verdict"] == "PASS"
    names = {t["function"]["name"] for t in json.loads(row["tools"])}
    roles = [m["role"] for m in row["messages"]]
    assert roles[:2] == ["system", "user"] and roles[-1] == "tool_call"
    assert set(roles) <= {"system", "user", "assistant", "tool_call", "tool_response"}
    for m in row["messages"]:
        assert isinstance(m["content"], str)
        if m["role"] == "tool_call":
            assert json.loads(m["content"])["name"] in names
        elif m["role"] == "tool_response":
            json.loads(m["content"])
    # A forged headline verdict is not exported.
    forged = [{**t, "verdict": "PASS", "success": True} for t in tree["trajectories"] if t["verdict"] != "PASS"]
    assert export_msswift_sft_jsonl(forged, tmp_path / "forged.jsonl") == 0


def test_dpo_pairs_export(tree: dict, tmp_path: Path) -> None:
    out = tmp_path / "dpo.jsonl"
    n = export_dpo_pairs_jsonl(tree, out)
    rows = _read_jsonl(out)
    assert n == len(rows) == tree["num_trajectories"] - 1
    for r in rows:
        assert r["chosen_verdict"] == "PASS" and r["rejected_verdict"] in ("PARTIAL", "FAIL")
        assert r["workspace_init_hash"] == tree["workspace_init_hash"]
        assert r["messages"] != r["rejected_messages"] and r["messages"][:2] == r["rejected_messages"][:2]
    assert {r["branch_step"] for r in rows} == {0, 1}
    deep = next(r for r in rows if r["branch_step"] == 1)
    assert deep["branch_parent_hash"] == tree["tree"]["children"][0]["state_hash"]
    # A different starting workspace is never paired.
    moved = [{**t, "workspace_init_hash": "0" * 64} if t["verdict"] != "PASS" else t for t in tree["trajectories"]]
    assert export_dpo_pairs_jsonl(moved, tmp_path / "none.jsonl") == 0


def test_verl_reward_equals_verifier_score(rush_task: Path, tmp_path: Path) -> None:
    ref, sched = _reference(rush_task)
    _write_schedule_and_log(tmp_path / "good", sched, ref["reference_change_log"])
    (tmp_path / "empty").mkdir()
    good = verl_reward_fn(rush_task, tmp_path / "good")
    assert isinstance(good, float)
    assert good == verify_workspace(rush_task, tmp_path / "good").score == 1.0
    score, meta = verl_reward_fn(rush_task, tmp_path / "empty", return_metadata=True)
    assert (score, meta["verdict"], meta["success"]) == (0.0, "FAIL", False)
    out = verl_compute_score("resched", "SUCCESS", None, {"task_dir": rush_task, "workspace_dir": tmp_path / "empty"})
    assert out["score"] == 0.0 and out["success"] is False
