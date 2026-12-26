"""Exercise train trajectories against the real guarded interpreter and verifier."""
import ast
import hashlib
import json
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path

import pytest

from resched_bench import explorer as ex
from resched_bench.cli import main
from resched_bench.sandbox import ReschedSandboxClient


TASKS = Path(__file__).resolve().parents[1] / "tasks_v03"
CLEAN = TASKS / "v03_ft06_clean_no_conflict"
BREAKDOWN = TASKS / "v03_la01_machine_breakdown"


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
    client = ReschedSandboxClient(task, work_root=output / uuid.uuid4().hex, allow_python=code)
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


def test_strategies_are_structurally_distinct():
    assert set(ex.STRATEGIES) == {
        "cp_sat_exact", "greedy_dispatch_repair", "iterative_bottleneck_ls", "fast_noop_audit"}
    structures = set()
    for name in ex.STRATEGIES:
        scripts = ex.strategy_scripts(name)
        assert 2 <= len(scripts) <= 3
        for _, script in scripts:
            assert len(script) <= 3800
            ast.parse(script)
            assert "import yaml" not in script and "ortools" not in script
        structures.add(tuple(type(n).__name__ for n in ast.walk(ast.parse(scripts[-1][1]))))
    assert len(structures) == 4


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
    assert 0 < stats["strategy_shannon_entropy_normalized"] <= 1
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
            assert actions(pair["rejected"])[0]["args"]["path"] == "change_log.json"
            assert pair["rejected_verdict"] == "PARTIAL"
        for call in actions(pair["prompt"] + pair["chosen"] + pair["rejected"]):
            assert "Optimal J=" not in call["thought"]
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
    assert len(decisions) == 4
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
    assert repaired["fork_type_counts"]["exact_vs_suboptimal"] > 0
    assert repaired["max_steps_recommended"] == plain["max_steps_recommended"] + 1 == 18
    for a, b in zip(baseline, rows(output, "sft"), strict=True):
        assert (a["task_id"], a["strategy"]) == (b["task_id"], b["strategy"])
        assert a["metadata"]["workspace_final_hash"] == b["metadata"]["workspace_final_hash"]
    for a, b in zip(forks, rows(output, "dpo"), strict=True):
        for field in ("task_id", "strategy", "rejected_strategy", "fork_type", "chosen_score", "rejected_score"):
            assert a[field] == b[field]
        assert [m for m in b["chosen"] if m["content"].startswith("ERROR(4001):")] == [
            m for m in b["rejected"] if m["content"].startswith("ERROR(4001):")]


def test_exact_preferences_use_real_scores(output):
    tasks = [TASKS / "v03_ft06_export_rush_order", TASKS / "v03_la02_material_delay",
             TASKS / "v03_la04_material_delay"]
    stats = ex.explore(tasks, output, allow_python=False, self_repair_ratio=0)
    pairs = [p for p in rows(output, "dpo") if p["fork_type"] == "exact_vs_suboptimal"]
    assert stats["fork_type_counts"]["exact_vs_suboptimal"] == len(pairs) == 4
    assert {p["rejected_verdict"] for p in pairs} == {"PASS", "PARTIAL"}
    assert {p["rejected_strategy"] for p in pairs} == {"greedy_dispatch_repair", "iterative_bottleneck_ls"}
    for pair in pairs:
        assert pair["strategy"] == "cp_sat_exact" and pair["chosen_verdict"] == "PASS"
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


@pytest.mark.parametrize("name", ["v03_la06_machine_breakdown", "v03_ft10_clean_no_conflict"])
def test_reject_heldout_before_workspace_or_limit(output, monkeypatch, name):
    resolve = Path.resolve

    def reject_lookup(path, *args, **kwargs):
        if name in path.parts:
            pytest.fail("resolved a held-out path")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", reject_lookup)
    monkeypatch.setattr(ex, "ReschedSandboxClient", lambda *a, **kw: pytest.fail("opened workspace"))
    with pytest.raises(ValueError, match="factory"):
        ex.explore([CLEAN, TASKS / name], output, max_tasks=1, allowed_factories={"ft06", "la06", "ft10"})
    with pytest.raises(ValueError, match="factory"):
        ex.load_train_only_task_dirs(tasks_root=TASKS / name)
    assert not list(output.iterdir())


def test_factory_overrides_and_train_discovery(output):
    paths = ex.load_train_only_task_dirs(tasks_root=TASKS, allowed_factories={"ft06"})
    assert CLEAN in paths and all("_ft06_" in p.name for p in paths)
    with pytest.raises(ValueError, match="factory"):
        ex.explore([BREAKDOWN], output, allowed_factories={"ft06"})
    with pytest.raises(ValueError, match="factory"):
        ex.explore([CLEAN], output, forbidden_factories={"ft06"})


def test_relabelled_task_cannot_bypass_factory_guard(output):
    # Use train metadata and a manifest digest. Never open a held-out workspace.
    private = output / CLEAN.name / "private_eval"
    private.mkdir(parents=True)
    spec = json.loads((CLEAN / "private_eval/task_spec.json").read_text(encoding="utf8"))
    split = json.loads(ex.DEFAULT_MANIFEST.read_text(encoding="utf8"))
    spec["instance"]["source_sha256"] = split["val_tasks"][0]["source_sha256"]
    (private / "task_spec.json").write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError, match="factory"):
        ex.load_train_only_task_dirs(tasks_root=output)


@pytest.mark.parametrize(("task", "kind"), [
    ("v03_ft06_export_rush_order", "added"),
    ("v03_la01_order_scope_change", "cancelled"),
])
def test_scope_edits_and_exact_search(output, task, kind):
    ex.explore([TASKS / task], output, allow_python=False, strategies=["cp_sat_exact"], self_repair_ratio=0)
    row, = rows(output, "sft")
    writes = [a for a in actions(row["messages"]) if a["tool"] == "write_file"]
    assert "Optimal J=" not in writes[0]["thought"] and "nodes" not in writes[0]["thought"]
    changes = json.loads(writes[1]["args"]["content"])["changes"]
    assert kind in {c["change_type"] for c in changes}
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
