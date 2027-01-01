"""Phase 5 regression tests use synthetic exports and never write to the archive."""

import ast
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compile_master_leaderboard as master
import ingest_phase5_results as ingest
sys.path.pop(0)

PHASE5 = Path("training/npu_results/phase5")


@pytest.fixture
def tmp_path():
    with ingest.staging_directory() as root:
        yield root


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def evaluation(agent="hf_npu/Qwen2.5-7B-SFT-s42", seed=42):
    rows = []
    for i, (verdict, gap) in enumerate(zip(
        ["PASS", "PASS", "PARTIAL", "FAIL"], [0.0, 2.0, 25456.0, 99999.0],
    )):
        rows.append({
            "agent_id": agent, "task_id": f"t{i}", "verdict": verdict,
            "optimality_gap_pct": gap, "score": 0.8, "is_clean_control": i in (0, 3),
            "clean_control_false_alarm": i == 3, "frozen_prefix_violated": i == 3,
        })
    return {"per_task": rows, "rankings": [{"agent_id": agent}],
            "eval_config": {"agent_id": agent, "seed": seed, "model_path": "/private/model",
                            "adapter_path": "relative", "sft_adapter_path": "/private/sft",
                            "dpo_adapter_path": "/private/dpo", "extra": [r"X:\private\dir", "/private/a"]}}


def test_phase5_excluded_from_auto_discovery(tmp_path):
    assert master.build_phase5(tmp_path)["present"] is False
    assert master.render_phase5(master.build_phase5(tmp_path)) == []
    before = master.build_axis4_npu_finetuning(tmp_path)
    write(tmp_path / PHASE5 / "base_eval.json", evaluation())
    write(tmp_path / PHASE5 / "gain_report_unseen15.json", {})
    assert master.build_axis4_npu_finetuning(tmp_path) == before


@pytest.mark.parametrize("same_file", [True, False])
def test_duplicate_even_identical(tmp_path, same_file):
    panel = tmp_path / PHASE5 / "ood_a"
    data = evaluation()
    if same_file:
        data["per_task"].append(data["per_task"][0])
    else:
        write(panel / "copy.json", data)
    write(panel / "run.json", data)
    with pytest.raises(ValueError, match="(?i)duplicate"):
        master.build_phase5(tmp_path)


def test_panels_metrics_and_counters(tmp_path):
    root = tmp_path / PHASE5
    for panel in ("ood_a", "ood_b"):
        write(root / panel / "run.json", evaluation())
        write(root / panel / "rollout_summary.json", evaluation())
    write(root / "ood_a/ils.json", evaluation("cpu/ILS"))
    write(root / "stats/ignored.json", evaluation())
    write(root / "wp3/design2_summary.json", {"n": 59, "ils_pass": 51, "refine_pass": 53})
    phase = master.build_phase5(tmp_path)
    assert phase["episode_totals"] == {
        "phase5_total": 12, "phase5_ood_a": 8, "phase5_ood_b": 4,
        "phase5_ascend_a3": 8, "phase5_cpu_baselines": 4,
    }
    run = phase["panels"]["ood_a"]["models"]["cpu/ILS"]
    assert run["median_gap_feasible_pct"] == 2.0
    assert run["mean_gap_feasible_pct"] == 8486.0
    assert run["feasible_count"] == 3
    assert run["pass_rate"] == 0.5
    assert run["avg_score"] == pytest.approx(0.6)
    assert run["frozen_prefix_violation_rate"] == 0.25
    assert run["clean_control_pass"] == 1 and run["clean_control_total"] == 2
    assert run["clean_control_false_alarm_rate"] == 0.5
    md = "\n".join(master.render_phase5(phase))
    assert "OOD-A" in md and "OOD-B" in md and "59/60" in md and "8/59" in md
    assert "private" not in md + json.dumps(phase)


def test_sanitize_paths():
    config = master.sanitize_phase5(evaluation())["eval_config"]
    assert set(config) == {"agent_id", "seed", "extra"}
    assert config["extra"] == ["[redacted]", "[redacted]"]
    assert config["agent_id"] == "hf_npu/Qwen2.5-7B-SFT-s42"


def test_manifest_mismatch_stops_publication(tmp_path):
    src, repo = tmp_path / "raw", tmp_path / "repo"
    manifest = tmp_path / "manifest.json"
    write(manifest, {"other_task": "factory"})
    write(src / "ood_a/run.json", evaluation())
    with pytest.raises(ValueError, match="task_id mismatch"):
        ingest.ingest(src, repo, manifest, manifest)
    assert not (repo / PHASE5).exists()


def test_ingest_and_recompute_stats(tmp_path, capsys):
    src, repo = tmp_path / "raw", tmp_path / "repo"
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write(a, {"tasks": [{"task_id": f"t{i}", "factory_id": f"a{i % 2}"} for i in range(4)]})
    write(b, {f"t{i}": f"b{i % 2}" for i in range(4)})
    for seed in (42, 101):
        for stage in ("SFT", "DPO"):
            write(src / f"ood_a/{stage}_s{seed}.json", evaluation(f"hf_npu/Qwen2.5-7B-{stage}-s{seed}", seed))
    for name in ("7B-SFT", "7B-DPO", "7B-OffPolicyDPO-N39", "14B-SFT"):
        write(src / f"ood_b/{name}.json", evaluation(f"hf_npu/Qwen2.5-{name}-s42"))
    write(src / "wp3/design1_summary.json", {"n": 60, "model_path": "/private/run"})
    write(src / "stats/stale.json", {"n": 123})
    ingest.ingest(src, repo, a, b)
    stdout = capsys.readouterr().out
    for path in (repo / PHASE5).glob("*/*.json"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in stdout
        assert b"private" not in path.read_bytes()
        if path.parent.name.startswith("ood_"):
            assert json.loads(path.read_bytes())["per_task"][0]["factory_id"] == path.parent.name[-1] + "0"
    result = master.build_phase5(repo)
    assert result["episode_totals"]["phase5_total"] == 32
    assert len(result["stats"]) == 7
    assert "stale" not in result["stats"]
    assert result["stats"]["ood_a_qwen25_7b_v8_multi_seed"]["seeds"] == [42, 101]
    md = "\n".join(master.render_phase5(result))
    assert "mean ± sample SD" in md and "McNemar" in md and "N=39" in md


def test_checkout_historical_totals():
    result = master.compile_master(ROOT, ROOT / "scripts")
    totals = result["episode_totals"]
    assert result["schema_version"] == "1.3"
    assert totals["total"] == totals["historical_total"] == 1310
    assert totals["phase6b_total"] == 1482
    assert totals["grand_total"] == 1310 + totals["phase5_total"] + totals["phase6b_total"] == 5384
    assert totals["phase6b_ascend_a3"] == 1254
    assert totals["phase6b_cpu_baselines"] == 228
    assert len(result["phase6b"]["leaderboard"]) == 13
    assert len(result["phase6b"]["contrasts"]) == 16
    assert not result["phase6b"]["pending_contrasts"]
    assert "| Llama 3.1 8B DPO | 84/114 | 73.68% | 0.8844 | 43.43% | 0.00% |" in master.render_markdown(result)
    assert ("## Phase 5" in master.render_markdown(result)) == result["phase5"]["present"]


def test_explicit_incomplete_archive_still_fails(tmp_path):
    write(tmp_path / "graded_summary.json", {})
    with pytest.raises(ValueError, match="Incomplete archive"):
        master.compile_master(ROOT, tmp_path)


@pytest.mark.parametrize("name", ["compile_master_leaderboard", "ingest_phase5_results"])
def test_no_torch_imports(name):
    tree = ast.parse((ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        assert not {m.split(".")[0] for m in modules} & {"torch", "torch_npu"}
