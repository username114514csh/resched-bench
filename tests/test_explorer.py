"""Exercise train trajectories against the real guarded interpreter and verifier."""
import ast
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from resched_bench import explorer as ex
from resched_bench.cli import main
from resched_bench.sandbox import ReschedSandboxClient


TASKS = Path(__file__).resolve().parents[1] / "tasks_v03"
CLEAN = TASKS / "v03_ft06_clean_no_conflict"
BREAKDOWN = TASKS / "v03_la01_machine_breakdown"


@pytest.fixture(autouse=True)
def fixture_manifest(monkeypatch):
    # Exercise the real split checks with synthetic exclusions and only Train fixtures.
    tasks = [CLEAN, BREAKDOWN, TASKS / "v03_la02_material_delay", TASKS / "v03_la04_material_delay"]
    specs = [json.loads((p / "private_eval/task_spec.json").read_text(encoding="utf8")) for p in tasks]
    split = json.dumps({
        "train_factories": ["ft06", "la01", "la02", "la04"],
        "train_tasks": [dict(task_id=s["task_id"], factory_id=s["factory_id"],
                             source_sha256=s["instance"]["source_sha256"]) for s in specs],
        "val_factories": ["reserveda"],
        "test_factories": ["reservedb"],
        "val_tasks": [{"task_id": "synthetic_alias", "source_sha256": "f"*64}],
    })
    read = Path.read_text

    def read_fixture(path, *args, **kwargs):
        return split if path == ex.DEFAULT_MANIFEST else read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)


@pytest.fixture
def output():
    # Inherit the Windows runner's temporary-directory ACL.
    path = Path(tempfile.gettempdir()) / ("test_explorer_" + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def rows(output, kind):
    return [json.loads(line) for line in (output / f"{kind}_train.jsonl").read_text(encoding="utf8").splitlines()]


def actions(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "assistant"]


def replay_messages(output, task, messages, code):
    """Replay serialized actions independently of the explorer's in-memory records."""
    client = ReschedSandboxClient(task, work_root=output / uuid.uuid4().hex, allow_python=code,
                                  python_timeout_s=15.0)
    try:
        for call, obs in zip(actions(messages), messages[3::2], strict=True):
            result = client.execute(**call)
            if call["tool"] == "run_python":
                assert code and result.ok, result.observation
            value = result.observation
            content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            if not result.ok:
                content = f"ERROR({result.code}): {result.error or content}"
            assert obs == dict(role="tool", content=content)
        assert client.finished
        return client.finalize_and_verify()
    finally:
        client.close()


@pytest.mark.parametrize("strategy", ex.STRATEGIES)
def test_strategy_scripts_json_budget(strategy):
    for path, script in ex.strategy_scripts(strategy):
        action = dict(thought=ex.SCRIPT_REASONS[path], tool="write_file", args=dict(path=path, content=script))
        assert len(json.dumps(action)) <= ex.MAX_WRITE_MESSAGE_CHARS == 3800, path


def test_strategies_are_structurally_distinct():
    assert set(ex.STRATEGIES) == {
        "cp_sat_exact", "greedy_dispatch_repair", "iterative_bottleneck_ls", "fast_noop_audit"}
    structures, signatures = set(), []
    for name in ex.STRATEGIES:
        scripts = ex.strategy_scripts(name)
        assert [path for path, _ in scripts] == ["inputs.py", "planning.py", "search.py"]
        modules = {Path(path).stem for path, _ in scripts}
        for path, script in scripts:
            tree = ast.parse(script)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                    assert {n.split(".")[0] for n in names} <= sys.stdlib_module_names | modules
        kinds, trigrams = ex._structure(dict(scripts)["search.py"])
        structures.add(kinds)
        signatures.append(trigrams)
    assert len(structures) == 4
    for a, b in combinations(signatures, 2):
        assert len(a & b) / len(a | b) < .72


def test_legacy_eta_respects_frozen_predecessor():
    files = {
        "policies.yaml": "t_disrupt: 5\nshift_fixed_cost: 1\nnervousness_weight: 1",
        "baseline_schedule.csv": "job_id,op_idx,machine_id,start,end\nJ,0,M,0,12",
        "operations.csv": "job_id,op_idx,machine_id,duration\nJ,1,N,2",
        "orders.csv": "job_id,due_date,tardiness_weight,release_time\nJ,20,1,0",
    }
    for eta in (8, 15):
        files["disruption_notice.md"] = f"operation: J / op_idx = 1\nETA: t >= {eta}"
        assert ex.load_problem(lambda path: files.get(path, "")).ready["J", 1] == max(12, eta)


@pytest.mark.parametrize("code", [False, True])
def test_clean_fjsp_decoy(output, code):
    task = Path(shutil.copytree(CLEAN, output / CLEAN.name))
    private = task / "private_eval/task_spec.json"
    spec = json.loads(private.read_text(encoding="utf8"))
    operations = spec["instance"]["operations"]
    with (task / "public_workspace/operations.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*operations[0], "eligible_machines"])
        writer.writeheader()
        for op in operations:
            machine = op["machine_id"]
            alternate = "M0" if machine != "M0" else "M1"
            op["eligible_machines"] = {alternate: 1, machine: op["duration"]}
            writer.writerow({**op, "eligible_machines": json.dumps(op["eligible_machines"])})
    private.write_text(json.dumps(spec), encoding="utf8")
    with ex._sandbox(task, code) as client:
        assert client.python_timeout_s == 15.0
        data = ex._inspect(client)
        p = ex.load_problem(lambda path: (task / "public_workspace" / path).read_text(encoding="utf8"))
        assert not ex.audit(p) and ex.decode(p, ex.baseline_order(p)) != p.base
        fork = client.snapshot()
        for strategy in ex.STRATEGIES:
            client.restore(fork)
            ex._prepare(client, strategy)
            log = ex._plan(client, strategy, data)
            result = ex._submit(client, log)
            workspace = client.workspace.active_dir
            assert json.loads((workspace / "change_log.json").read_text()) == {
                "status": "no_change_needed", "changes": []}
            assert ex._read_plan((workspace / "revised_schedule.csv").read_text()) == p.base
            assert (result["verdict"], result["score"]) == ("PASS", 1.0)
            assert result["verification"]["num_moved_ops"] == 0


@pytest.fixture
def routing_problem():
    # A's fastest machine is the only way for B to meet its vessel cutoff.
    a, b = ("A", 0), ("B", 0)
    return SimpleNamespace(
        base={a: ("M0", 0, 10), b: ("M2", 9, 10)}, frozen={}, t=0, blocks=[("M2", 0, 50)],
        ops={a: {"M0": 10, "M1": 12}, b: {"M2": 1, "M0": 1}}, ready={a: 0, b: 0},
        due={"A": 20, "B": 10}, weight={"A": 1, "B": 1}, cutoff={"A": (20, 100), "B": (10, 100)},
        fixed=5, rate=1, cancelled=set())


def test_large_dispatch_uses_one_decode(routing_problem, monkeypatch):
    p = routing_problem
    p.ops["A", 0].update({f"X{i}": 50 for i in range(250)})
    calls = []
    decode = ex.decode

    def counted(*args):
        calls.append(1)
        return decode(*args)

    monkeypatch.setattr(ex, "decode", counted)
    assert ex.greedy_dispatch_repair(p)[0] == decode(p, ex.baseline_order(p))
    order = ex.baseline_order(p)
    assert ex.dispatch(p, order, {}, set()) == decode(p, order)
    assert len(calls) == 2


def test_large_fjsp_fallback():
    keys = [("J", i) for i in range(25_000)]
    p = SimpleNamespace(base={}, frozen={}, blocks=[("M0", 0, 1)],
                        ops={k: {"M0": 1, "M1": 2} for k in keys}, ready=dict.fromkeys(keys, 0))
    plan, summary = ex.greedy_dispatch_repair(p)
    assert "Work limit" in summary
    assert len(plan) == len(keys)
    assert all(plan[k][1] >= plan[prev][2] for prev, k in zip(keys, keys[1:]))
    assert plan == ex.dispatch(p, keys, {}, set())


def test_polish_reroutes_to_protect_vessel_cutoff(routing_problem, monkeypatch):
    p = routing_problem
    a, b = order = ex.baseline_order(p)
    expected = {a: ("M1", 0, 12), b: ("M0", 9, 10)}
    assert ex.cost(p, expected) < ex.cost(p, ex.decode(p, order))
    # Isolate route mutations from changes of order, pull flags or seed.
    seed = order, set(), {a: "M0", b: "M0"}
    with monkeypatch.context() as patch:
        patch.setattr(ex.random.Random, "random", lambda self: .25)
        patch.setattr(ex.random.Random, "choice", lambda self, options: options[-1] if None in options else options[0])
        plan = ex.polish(p, [seed], runs=1, cap=1, budget=2, reroute=.35, shift=.18, scale=100, temps=(1,))
    assert plan == expected
    assert ex.iterative_bottleneck_ls(p)[0] == expected
    assert ex.greedy_dispatch_repair(p)[0] == expected


def test_cutoff_guidance_keeps_full_cost_for_incumbents(routing_problem):
    p = routing_problem
    order = ex.baseline_order(p)
    routes = dict.fromkeys(order, "M0")
    total, near, plan = ex.evaluate(ex.search_context(p, order), 0, 10, order, set(), routes)
    assert total == ex.cost(p, plan)
    # The flat fee is unchanged. Only the annealing discount falls.
    p.cutoff["B"] = (9, 100)
    later, far, _ = ex.evaluate(ex.search_context(p, order), 0, 10, order, set(), routes)
    assert total == later
    assert near == 100 * 10 / 11
    assert far == 100 * 10 / 12


def test_route_enumeration_prefers_baseline_then_duration(routing_problem, monkeypatch):
    p = routing_problem
    a, b = ex.baseline_order(p)
    p.ops[a] = {"M1": 7, "M0": 10, "M3": 3}
    p.ops[b] = {"M3": 4, "M0": 1}
    choices = []
    product = ex.product

    def capture(*options):
        choices.extend(options)
        return product(*options)

    monkeypatch.setattr(ex, "product", capture)
    ex.cp_sat_exact(p)
    assert choices == [["M0", "M3", "M1"], ["M0", "M3"]]


def test_grounded_summary_truncates_between_moves():
    base = {("J", i): ("M0", i, i+1) for i in range(100)}
    p = SimpleNamespace(base=base, frozen={}, ops={k: {"M0": 1} for k in base},
                           ready=dict.fromkeys(base, 0), blocks=[])
    text = ex._schedule_summary(p, {k: ("M1", a, b) for k, (_, a, b) in base.items()})
    assert "100 moved" in text and "(J,0): M0 [0,1] -> M1 [0,1]" in text
    assert len(text) <= 1200 and text.endswith("] ...")
    p.base = {("Order", i): ("M0", i, i+1) for i in range(200)}
    p.ops = {}
    text = ex._schedule_summary(p, {})
    assert len(text) <= 1200 and "200 cancelled" in text and " -> none" in text
    assert "..." in text


def test_zero_code_write_explains_actual_conflicts_and_moves():
    with ex._sandbox(BREAKDOWN, False) as client:
        data = ex._inspect(client)
        p = ex.load_problem(lambda path: data.get(path, ""))
        ex._plan(client, "greedy_dispatch_repair", data)
        step = client.steps[-1]
        args = step["action"]["args"]
        assert step["action"]["tool"] == "write_file" and args["path"] == "revised_schedule.csv"
        plan = ex._read_plan(args["content"])
        thought = step["thought"]
        conflicts = ", ".join(f"({j},{i})" for j, i in ex.audit(p))
        assert conflicts and f"Baseline conflicts: {conflicts}." in thought
        assert f"Frozen: {len(p.frozen)}." in thought and len(thought) <= 1200
        moved = [k for k in sorted(plan) if p.base[k] != plan[k]]
        assert f"{len(moved)} moved, 0 added, 0 cancelled" in thought
        j, i = moved[0]
        m, a, b = p.base[j, i]
        n, x, y = plan[j, i]
        assert f"({j},{i}): {m} [{a},{b}] -> {n} [{x},{y}]" in thought


def test_zero_code_skips_oversized_schedule(output, monkeypatch):
    # Escaping alone pushes this content beyond the serialized action limit.
    monkeypatch.setattr(ex, "schedule_csv", lambda plan: '"' * 2000)
    stats = ex.explore([CLEAN], output, allow_python=False, strategies=["fast_noop_audit"])
    assert stats["oversized_write_skips"] == 1
    assert rows(output, "sft") == rows(output, "dpo") == []


def test_zero_code_skips_oversized_log_only(output, monkeypatch):
    change_log = ex.change_log

    def oversized(base, plan):
        log = json.loads(change_log(base, plan))
        if len(log["changes"]) > 1:
            log["changes"] *= 8
        return json.dumps(log)

    monkeypatch.setattr(ex, "change_log", oversized)
    stats = ex.explore([BREAKDOWN, CLEAN], output, allow_python=False, self_repair_ratio=0,
                       strategies=["greedy_dispatch_repair", "fast_noop_audit"])
    assert stats["oversized_write_skips"] == 1
    assert stats["strategy_verdict_counts"]["fast_noop_audit"] == {"FAIL": 1, "PASS": 1}
    assert [r["task_id"] for r in rows(output, "sft")] == [CLEAN.name, CLEAN.name]
    assert stats["fork_type_counts"]["pass_vs_overlap"] == 1


@pytest.mark.parametrize("code", [True, False])
def test_verified_forks_and_diversity(output, code):
    stats = ex.explore([CLEAN, BREAKDOWN], output, allow_python=code, self_repair_ratio=0, workers=2)
    assert json.loads((output / "diversity_stats.json").read_text()) == stats
    sft, pairs = rows(output, "sft"), rows(output, "dpo")
    assert stats["sft_count"] == len(sft) == 7
    assert stats["dpo_pair_count"] == len(pairs)
    assert stats["fork_type_counts"] == Counter(p["fork_type"] for p in pairs)
    assert {"pass_vs_frozen_move", "pass_vs_overlap", "pass_vs_changelog_mismatch"} <= stats["fork_type_counts"].keys()
    noops = sum(p["rejected_strategy"] == "fast_noop_audit" for p in pairs)
    assert 0 < noops == stats["fork_type_counts"]["pass_vs_noop"] <= len(pairs) / 4
    assert stats["max_steps_recommended"] == stats["turn_count_stats"]["max"] + 4 >= 16
    assert stats["self_repair_count"] == 0
    assert stats["leakage_check_passed"] is True
    assert stats["val_overlap_count"] == stats["test_overlap_count"] == 0
    assert stats["train_factories"] == ["ft06", "la01"]
    assert stats["strategy_shannon_entropy_bits"] > 0
    assert .9 < stats["strategy_shannon_entropy_normalized"] <= 1
    assert stats["unique_solution_fingerprints"] == len({r["metadata"]["solution_fingerprint"] for r in sft}) == 2
    assert stats["replay_pass_rate"] == 1
    assert set(stats["strategy_counts"]) == set(ex.STRATEGIES)
    assert stats["strategy_verdict_counts"]["fast_noop_audit"] == {"PASS": 1, "FAIL": 1}
    assert ex.compute_diversity_metrics(sft).items() <= stats.items()
    if code:
        assert stats["unique_code_structures"] == 4
        assert 0 <= stats["code_similarity"] < 1
    else:
        assert stats["unique_code_structures"] == 0 and stats["code_similarity"] is None
    by_plan = {(row["task_id"], row["strategy"]): row for row in sft}
    for pair in pairs:
        row = by_plan[pair["task_id"], pair["strategy"]]
        assert row["verdict"] == pair["chosen_verdict"] == "PASS"
        assert pair["rejected_verdict"] in ("PARTIAL", "FAIL")
        assert row["score"] == pair["chosen_score"] > pair["rejected_score"]
        assert pair["prompt"] + pair["chosen"] == row["messages"]
        assert pair["chosen"][0] != pair["rejected"][0]
        assert len(pair["prompt"]) > 2
        assert [m["role"] for m in pair["prompt"][:4]] == ["system", "user", "assistant", "tool"]
        assert row["messages"][0]["content"].startswith(ex.DEFAULT_SYSTEM_PROMPT)
        meta = pair["metadata"]
        assert meta["chosen_workspace_init_hash"] == meta["rejected_workspace_init_hash"]
        assert meta["workspace_init_hash"] == row["metadata"]["workspace_init_hash"]
        assert meta["replay_ok"] and row["metadata"]["replay_ok"]
        if pair["fork_type"] == "pass_vs_changelog_mismatch":
            assert meta["fork_workspace_hash"] != meta["workspace_init_hash"]
            for side in ("chosen", "rejected"):
                write = actions(pair[side])[0]
                assert write["tool"] == ("run_python" if code else "write_file")
                assert "change_log.json" in write["args"]["code" if code else "path"]
            assert pair["rejected_verdict"] == "PARTIAL"
        for call in actions(pair["prompt"] + pair["chosen"] + pair["rejected"]):
            assert "optimal" not in call["thought"].lower()
            assert not any(name in call["thought"] for name in ex.STRATEGIES)
            assert "found" not in call["thought"].lower() or "conflict" not in call["thought"].lower()
            if not code:
                assert not any(s in call["thought"] for s in ("J=", "nodes", "Bottleneck descent", "Compared priority"))
    for row in sft:
        calls = actions(row["messages"])
        tools = [a["tool"] for a in calls]
        assert tools.count("check_schema") == 1 and tools[-2:] == ["check_schema", "finish"]
        assert ("run_python" in tools) == code
        if code:
            for msg in row["messages"][2::2]:
                assert len(msg["content"]) <= 3800
                call = json.loads(msg["content"])
                if call["tool"] == "run_python":
                    ast.parse(call["args"]["code"])
        else:
            writes = [a["args"] for a in calls if a["tool"] == "write_file"]
            assert [w["path"] for w in writes] == ["revised_schedule.csv", "change_log.json"]
            digest = hashlib.sha256(writes[0]["content"].encode("utf8")).hexdigest()
            assert row["metadata"]["solution_fingerprint"] == digest
    disrupted = {p["fork_type"]: p for p in pairs if p["task_id"] == BREAKDOWN.name}
    for kind, expected in (("pass_vs_frozen_move", "frozen_prefix_immutability"),
                           ("pass_vs_overlap", "machine_no_overlap"),
                           ("pass_vs_changelog_mismatch", "change_log_consistency"),
                           ("pass_vs_noop", "disruption_constraints")):
        pair = disrupted[kind]
        assert pair["chosen_score"] == 1
        for side in ("chosen", "rejected"):
            record = replay_messages(output, BREAKDOWN, pair["prompt"] + pair[side], code)
            assert record["workspace_init_hash"] == pair["metadata"]["workspace_init_hash"]
            fork_step = (len(pair["prompt"]) - 2) // 2
            assert record["steps"][fork_step]["state_hash_before"] == pair["metadata"]["fork_workspace_hash"]
            assert record["verdict"] == pair[f"{side}_verdict"]
            assert record["score"] == pair[f"{side}_score"]
            if side == "rejected":
                failed = [c for c in record["verification"]["checks"] if not c["passed"]]
                assert [c["name"] for c in failed] == [expected]
                assert record["verdict"] == ("PARTIAL" if expected == "change_log_consistency" else "FAIL")
                evidence = failed[0]["evidence"]
                if kind == "pass_vs_frozen_move":
                    violation, = evidence["frozen_violations"]
                    assert violation["actual_start"] == violation["frozen_start"] + 1
                elif kind == "pass_vs_overlap":
                    overlap, = evidence["overlaps"]
                    assert overlap["range_a"][1] == overlap["range_b"][0] + 1
                elif kind == "pass_vs_changelog_mismatch":
                    assert evidence["actual_count"] == evidence["expected_count"] - 1


@pytest.mark.parametrize("code", [True, False])
def test_real_self_repair_single_factor(output, code):
    kwargs = dict(allow_python=code, strategies=["fast_noop_audit"], self_repair_ratio=1.0)
    stats = ex.explore([CLEAN], output, **kwargs)
    assert stats["self_repair_count"] == stats["self_repair_ratio_actual"] == 1
    row, = rows(output, "sft")
    assert row["self_repair"] and row["verdict"] == "PASS"
    assert sum(m["content"].startswith("ERROR(4001):") for m in row["messages"]) == 1
    record = replay_messages(output, CLEAN, row["messages"], code)
    checks = [s for s in record["steps"] if s["action"]["tool"] == "check_schema"]
    assert [s["ok"] for s in checks] == [False, True]
    assert checks[0]["observation"]["issues"] == ["missing change_log.json"]
    assert record["verdict"] == "PASS"
    pair, = rows(output, "dpo")
    assert pair["fork_type"] == "pass_vs_changelog_mismatch"
    assert pair["prompt"][-1]["content"].startswith("ERROR(4001):")
    assert pair["prompt"] + pair["chosen"] == row["messages"]
    assert actions(pair["chosen"])[0]["thought"] == actions(pair["rejected"])[0]["thought"]
    ex.explore([CLEAN], output, include_self_repair=False, **kwargs)
    plain, = rows(output, "sft")
    assert not plain["self_repair"]
    assert len(plain["messages"]) + 2 == len(row["messages"])
    assert plain["metadata"]["workspace_final_hash"] == row["metadata"]["workspace_final_hash"]
    assert sum(a["tool"] == "check_schema" for a in actions(plain["messages"])) == 1


def test_seeded_repair_fraction_and_reproducibility(output):
    stats = ex.explore([CLEAN], output, allow_python=False, seed=23)
    first = rows(output, "sft")
    assert len(first) == 4 and stats["self_repair_ratio_actual"] == 0.25
    decisions = {a["thought"] for row in first for a in actions(row["messages"])
                 if a["args"].get("path") == "revised_schedule.csv"}
    assert len(decisions) == 1
    assert "conflicts: none" in decisions.pop()
    assert ex.explore([CLEAN], output, allow_python=False, workers=2, seed=23) == stats
    assert rows(output, "sft") == first


def test_repair_ablation_preserves_task_and_strategy_order(output):
    tasks = [BREAKDOWN, CLEAN, TASKS / "v03_ft06_export_rush_order"]
    names = ["greedy_dispatch_repair", "fast_noop_audit", "cp_sat_exact"]
    kwargs = dict(allow_python=False, seed=17, strategies=names, self_repair_ratio=0.5)
    plain = ex.explore(tasks, output, include_self_repair=False, **kwargs)
    baseline, forks = rows(output, "sft"), rows(output, "dpo")
    repaired = ex.explore(tasks, output, include_self_repair=True, workers=2, **kwargs)
    assert plain["self_repair_count"] == 0 < repaired["self_repair_count"]
    assert plain["task_ids"] == repaired["task_ids"] == [p.name for p in tasks]
    assert plain["strategies"] == repaired["strategies"] == names
    assert plain["seed"] == repaired["seed"] == 17
    assert plain["fork_type_counts"] == repaired["fork_type_counts"]
    assert repaired["fork_type_counts"]["better_strategy_vs_suboptimal"] > 0
    assert repaired["max_steps_recommended"] == plain["max_steps_recommended"] + 1 == 18
    for a, b in zip(baseline, rows(output, "sft"), strict=True):
        assert (a["task_id"], a["strategy"]) == (b["task_id"], b["strategy"])
        assert a["metadata"]["workspace_final_hash"] == b["metadata"]["workspace_final_hash"]
    for a, b in zip(forks, rows(output, "dpo"), strict=True):
        for field in ("task_id", "strategy", "rejected_strategy", "fork_type", "chosen_score", "rejected_score"):
            assert a[field] == b[field]
        assert [m for m in b["chosen"] if m["content"].startswith("ERROR(4001):")] == [
            m for m in b["rejected"] if m["content"].startswith("ERROR(4001):")]


def test_verified_local_search_beats_node_limited_search(output, monkeypatch):
    task = TASKS / "v03_la01_compound_cascade"
    exact, local = "cp_sat_exact", "iterative_bottleneck_ls"
    summaries = []

    def record_limit(p):
        plan, summary = ex.cp_sat_exact(p)
        summaries.append(summary)
        return plan, summary

    monkeypatch.setitem(ex.STRATEGIES, exact, record_limit)
    ex.explore([task], output, allow_python=False, strategies=[exact, local], self_repair_ratio=0)
    assert summaries[0].startswith("Node limit reached")
    pair, = [p for p in rows(output, "dpo") if p["fork_type"] == "better_strategy_vs_suboptimal"]
    assert (pair["strategy"], pair["rejected_strategy"]) == (local, exact)
    assert (pair["chosen_verdict"], pair["rejected_verdict"]) == ("PASS", "PARTIAL")
    assert pair["chosen_score"] > pair["rejected_score"]
    for side in ("chosen", "rejected"):
        messages = pair["prompt"] + pair[side]
        for call in actions(messages):
            assert "optimal" not in call["thought"].lower()
            assert not any(name in call["thought"] for name in ex.STRATEGIES)
        result = replay_messages(output, task, messages, False)
        assert result["score"] == pair[f"{side}_score"]
        assert result["verification"]["change_log_valid"]


def test_strategy_preferences_use_real_scores(output):
    tasks = [TASKS / "v03_ft06_export_rush_order", TASKS / "v03_la02_material_delay",
             TASKS / "v03_la04_material_delay"]
    stats = ex.explore(tasks, output, allow_python=False, self_repair_ratio=0)
    pairs = [p for p in rows(output, "dpo") if p["fork_type"] == "better_strategy_vs_suboptimal"]
    assert stats["fork_type_counts"]["better_strategy_vs_suboptimal"] == len(pairs) > 0
    assert {p["rejected_verdict"] for p in pairs} <= {"PASS", "PARTIAL"}
    assert "greedy_dispatch_repair" in {p["rejected_strategy"] for p in pairs}
    for pair in pairs:
        assert pair["strategy"] != pair["rejected_strategy"]
        assert pair["chosen_verdict"] == "PASS" or pair["rejected_verdict"] == "PARTIAL"
        assert pair["chosen_score"] > pair["rejected_score"]
        for side in ("chosen", "rejected"):
            record = replay_messages(output, TASKS / pair["task_id"], pair["prompt"] + pair[side], False)
            assert record["score"] == pair[f"{side}_score"]
            assert record["verification"]["change_log_valid"]


def test_noop_cap_rounds_down_across_tasks():
    noop = dict(rejected_strategy="fast_noop_audit")
    other = dict(rejected_strategy="near_miss_frozen_move")
    assert ex._cap_noops([noop, other, other]) == [other, other]
    assert ex._cap_noops([noop, other, noop, other, other]) == [noop, other, other, other]
    assert ex._cap_noops([noop]) == [noop]


def test_rejection_alone_is_not_training_data(output):
    stats = ex.explore([BREAKDOWN], output, strategies=["fast_noop_audit"], allow_python=False)
    assert stats["strategy_verdict_counts"] == {"fast_noop_audit": {"FAIL": 1}}
    assert stats["sft_count"] == stats["dpo_pair_count"] == 0
    assert stats["replay_pass_rate"] is None
    assert rows(output, "sft") == rows(output, "dpo") == []


@pytest.mark.parametrize("name", ["v03_reserveda_machine_breakdown", "v03_reservedb_clean_no_conflict", "synthetic_alias"])
def test_reject_heldout_before_workspace_or_limit(output, monkeypatch, name):
    resolve = Path.resolve

    def reject_lookup(path, *args, **kwargs):
        if name in path.parts:
            pytest.fail("resolved a held-out path")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", reject_lookup)
    monkeypatch.setattr(ex, "ReschedSandboxClient", lambda *a, **kw: pytest.fail("opened workspace"))
    with pytest.raises(ValueError, match="factory"):
        ex.explore([CLEAN, TASKS / name], output, max_tasks=1, allowed_factories={"ft06", "reserveda", "reservedb"})
    with pytest.raises(ValueError, match="factory"):
        ex.load_train_only_task_dirs(tasks_root=TASKS / name)
    assert not list(output.iterdir())


def test_factory_overrides_and_train_discovery(output):
    for task in (CLEAN, BREAKDOWN):
        shutil.copytree(task, output / task.name)
    paths = ex.load_train_only_task_dirs(tasks_root=output, allowed_factories={"ft06"})
    assert paths == [output / CLEAN.name]
    with pytest.raises(ValueError, match="factory"):
        ex.explore([BREAKDOWN], output, allowed_factories={"ft06"})
    with pytest.raises(ValueError, match="factory"):
        ex.explore([CLEAN], output, forbidden_factories={"ft06"})


@pytest.mark.parametrize("digest", ["f"*64, "  " + "F"*64 + "\t", None, "   ", "a"*64])
def test_relabelled_task_cannot_bypass_factory_guard(output, digest):
    # Use train metadata and a manifest digest. Never open a held-out workspace.
    private = output / CLEAN.name / "private_eval"
    private.mkdir(parents=True)
    spec = json.loads((CLEAN / "private_eval/task_spec.json").read_text(encoding="utf8"))
    if digest is None:
        del spec["instance"]["source_sha256"]
    else:
        spec["instance"]["source_sha256"] = digest
    (private / "task_spec.json").write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError, match="source_sha256"):
        ex.load_train_only_task_dirs(tasks_root=output)


def test_normalized_train_source_and_custom_exclusion(output):
    split = json.loads(ex.DEFAULT_MANIFEST.read_text(encoding="utf8"))
    entry = split["train_tasks"][0]
    sha = entry["source_sha256"]
    entry["source_sha256"] = f" {sha.upper()} "
    manifest = output / "split.json"
    manifest.write_text(json.dumps(split), encoding="utf8")
    private = output / CLEAN.name / "private_eval"
    private.mkdir(parents=True)
    spec = json.loads((CLEAN / "private_eval/task_spec.json").read_text(encoding="utf8"))
    spec["instance"]["source_sha256"] = entry["source_sha256"]
    (private / "task_spec.json").write_text(json.dumps(spec), encoding="utf8")
    assert ex._identity(private.parent, ex._split(manifest))["source_sha256"] == sha
    split["heldout_tasks"] = [dict(task_id="excluded", source_sha256=entry["source_sha256"])]
    manifest.write_text(json.dumps(split), encoding="utf8")
    with pytest.raises(ValueError, match="source_sha256"):
        ex.load_train_only_task_dirs(manifest, CLEAN)


@pytest.mark.parametrize("change", ["missing", "empty", "wrong_source", "wrong_pair", "heldout_id"])
def test_invalid_manifest_identity(output, change):
    split = json.loads(ex.DEFAULT_MANIFEST.read_text(encoding="utf8"))
    entry, other = split["train_tasks"][:2]
    if change == "missing":
        del entry["source_sha256"]
    elif change == "empty":
        entry["source_sha256"] = "  "
    elif change == "wrong_source":
        entry["source_sha256"] = other["source_sha256"]
    elif change == "wrong_pair":
        # The pair is valid for a different canonical task only.
        entry.update(factory_id=other["factory_id"], source_sha256=other["source_sha256"])
    else:
        entry["task_id"] = "SYNTHETIC_ALIAS"
    manifest = output / "split.json"
    manifest.write_text(json.dumps(split), encoding="utf8")
    with pytest.raises(ValueError, match="source_sha256"):
        ex._split(manifest)


@pytest.mark.parametrize(("task", "kind"), [
    ("v03_ft06_export_rush_order", "added"),
    ("v03_la01_order_scope_change", "cancelled"),
])
def test_scope_edits_and_exact_search(output, task, kind):
    ex.explore([TASKS / task], output, allow_python=False, strategies=["cp_sat_exact"], self_repair_ratio=0)
    row, = rows(output, "sft")
    writes = [a for a in actions(row["messages"]) if a["tool"] == "write_file"]
    thought = writes[0]["thought"]
    assert "optimal" not in thought.lower() and "nodes" not in thought
    changes = json.loads(writes[1]["args"]["content"])["changes"]
    edits = [c for c in changes if c["change_type"] == kind]
    assert edits and f"{len(edits)} {kind}" in thought
    assert ("none -> " if kind == "added" else " -> none") in thought
    assert row["verdict"] == "PASS" and row["score"] == 1


def test_explore_cli_help_and_invocation(output, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["explore", "--help"])
    assert exc.value.code == 0 and "--strict-train-only" in capsys.readouterr().out
    main(["explore", "--tasks-root", str(CLEAN), "--manifest", str(ex.DEFAULT_MANIFEST),
          "--out-dir", str(output), "--mode", "zerocode", "--strategies", "fast_noop_audit",
          "--no-self-repair", "--self-repair-ratio", "1", "--strict-train-only",
          "--max-tasks", "1", "--workers", "1", "--seed", "5"])
    stats = json.loads(capsys.readouterr().out)
    assert stats["sft_count"] == stats["dpo_pair_count"] == 1
    assert stats["self_repair_count"] == 0


def test_no_heavy_imports():
    tree = ast.parse(Path(ex.__file__).read_text(encoding="utf8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            assert not {n.split(".")[0] for n in names} & {"torch", "torch_npu", "ortools"}
