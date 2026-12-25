"""CPU pytest suite for ReschedBench hardware-portable SFT/DPO training pipeline."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

TRAINING_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TRAINING_DIR.parent
DEMO_DIR = REPO_ROOT / "demo_outputs"
TASKS_V03_DIR = REPO_ROOT / "tasks_v03"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import device_utils  # noqa: E402
import eval_gain_report  # noqa: E402
import prepare_dataset  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero torch_npu lock-in (AST static check + runtime probe)
# ---------------------------------------------------------------------------


def test_zero_top_level_torch_npu_imports() -> None:
    py_files = sorted(p for p in TRAINING_DIR.rglob("*.py") if p.is_file())
    assert py_files, "Expected Python modules inside training/"
    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch_npu" and not alias.name.startswith("torch_npu."), (
                        f"Forbidden top-level import {alias.name!r} in {py_path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch_npu" and not mod.startswith("torch_npu."), (
                    f"Forbidden top-level from-import {mod!r} in {py_path}"
                )
        # Also verify no nested unconditional import torch_npu in non-test modules
        if "tests" not in py_path.parts:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all("torch_npu" not in alias.name for alias in node.names), (
                        f"Use importlib.util.find_spec('torch_npu') instead of direct import in {py_path}"
                    )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "torch_npu" not in mod, (
                        f"Use importlib.util.find_spec('torch_npu') instead of direct from-import in {py_path}"
                    )


def test_device_utils_auto_cpu_and_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_utils, "is_cuda_available", lambda: False)
    monkeypatch.setattr(device_utils, "is_torch_npu_available", lambda: False)
    info = device_utils.detect_device("auto")
    assert info.backend == "cpu"
    assert info.device_str == "cpu"
    assert info.dtype == "float32"
    assert info.distributed_backend == "gloo"

    with pytest.raises(ValueError, match="Unsupported device preference"):
        device_utils.detect_device("tpu")

    with pytest.raises(RuntimeError, match="npu"):
        device_utils.detect_device("npu")

    s1 = device_utils.set_deterministic_seed(123, deterministic=True)
    assert s1["seed"] == 123
    assert s1["python_random"] is True

    # Verify hints adapt cleanly for simulated NPU vs CUDA DeviceInfo
    npu_info = device_utils.DeviceInfo(
        backend="npu",
        device_str="npu:0",
        index=0,
        dtype="bfloat16",
        bf16_supported=True,
        attn_implementation="sdpa",
        distributed_backend="hccl",
        device_count=8,
        device_name="Ascend910B",
        has_torch=True,
        has_torch_npu=True,
    )
    hints = device_utils.get_training_env_hints(npu_info)
    assert "HCCL_CONNECT_TIMEOUT" in hints
    assert "HF_ENDPOINT" in hints


def test_adapter_checksum_roundtrip_and_tamper(tmp_path: Path) -> None:
    adapter = tmp_path / "lora_adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"fake-safetensors-weights-v1")
    (adapter / ".DS_Store").write_bytes(b"ignored-os-junk")

    payload = device_utils.write_adapter_checksum(adapter)
    assert payload["file_count"] == 2
    assert (adapter / "adapter_sha256.json").is_file()
    assert (adapter / "adapter_sha256.txt").is_file()

    ok_json, errs_json = device_utils.verify_adapter_checksum(adapter, adapter / "adapter_sha256.json")
    assert ok_json and errs_json == []

    ok_txt, errs_txt = device_utils.verify_adapter_checksum(adapter, adapter / "adapter_sha256.txt")
    assert ok_txt and errs_txt == []

    # Determinism check
    second = device_utils.compute_adapter_checksum(adapter)
    assert second["aggregate_sha256"] == payload["aggregate_sha256"]

    # Tamper detection
    (adapter / "adapter_model.safetensors").write_bytes(b"CORRUPTED-WEIGHTS")
    ok_bad, errs_bad = device_utils.verify_adapter_checksum(adapter)
    assert not ok_bad
    assert any("mismatch" in e.lower() for e in errs_bad)


# ---------------------------------------------------------------------------
# 2. prepare_dataset.py — demo_outputs export + strict factory leakage guards
# ---------------------------------------------------------------------------


def test_prepare_dataset_on_demo_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "prepared"
    stats = prepare_dataset.prepare_dataset(
        manifest_path=DEMO_DIR / "bench_split_manifest.json",
        out_dir=out_dir,
        sft_paths=[DEMO_DIR / "sft_dataset.jsonl"],
        dpo_paths=[DEMO_DIR / "dpo_pairs.jsonl"],
        tasks_dirs=[TASKS_V03_DIR] if TASKS_V03_DIR.is_dir() else [],
    )
    assert stats["leakage_check_passed"] is True
    assert stats["train_factories"] == ["ft06"]
    assert stats["test_factories"] == ["la01", "la02"]
    assert stats["sft"]["kept_rows"] == 1
    assert stats["sft"]["counts_by_split"] == {"train": 1, "val": 0, "test": 0}
    assert stats["sft"]["counts_by_scenario"] == {"machine_breakdown": 1}
    assert stats["sft"]["avg_turns"] > 2
    assert stats["dpo"]["kept_pairs"] == 1
    assert stats["dpo"]["counts_by_split"] == {"train": 1, "val": 0, "test": 0}
    assert stats["dpo"]["margin_stats"]["mean"] == pytest.approx(1.0)
    assert stats["dpo"]["margin_stats"]["positive_margin_count"] == 1
    assert stats["dpo"]["avg_common_prefix_turns"] >= 2

    # Check exported file formats for all 3 frameworks
    swift_sft = [json.loads(line) for line in (out_dir / "ms_swift" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(swift_sft) == 1
    assert swift_sft[0]["messages"][0]["role"] == "system"
    assert swift_sft[0]["factory_id"] == "ft06"

    swift_dpo = [json.loads(line) for line in (out_dir / "ms_swift" / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(swift_dpo) == 1
    assert "messages" in swift_dpo[0] and "rejected_messages" in swift_dpo[0]
    assert swift_dpo[0]["messages"] != swift_dpo[0]["rejected_messages"]

    trl_dpo = [json.loads(line) for line in (out_dir / "trl" / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(trl_dpo) == 1
    assert isinstance(trl_dpo[0]["prompt"], list)
    assert isinstance(trl_dpo[0]["chosen"], list) and len(trl_dpo[0]["chosen"]) >= 1
    assert isinstance(trl_dpo[0]["rejected"], list) and len(trl_dpo[0]["rejected"]) >= 1
    assert trl_dpo[0]["chosen"] != trl_dpo[0]["rejected"]

    lf_info = json.loads((out_dir / "llamafactory" / "dataset_info.json").read_text(encoding="utf-8"))
    assert "reschedbench_sft_train" in lf_info
    assert "reschedbench_dpo_train" in lf_info
    lf_dpo = [json.loads(line) for line in (out_dir / "llamafactory" / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lf_dpo) == 1
    assert lf_dpo[0]["chosen"]["from"] == "gpt"
    assert lf_dpo[0]["rejected"]["from"] == "gpt"

    # Verify dataset_stats.json and split_audit_manifest.json written cleanly
    assert json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))["leakage_check_passed"] is True
    assert json.loads((out_dir / "split_audit_manifest.json").read_text(encoding="utf-8"))["leakage_check_passed"] is True


def test_prepare_dataset_rejects_train_test_factory_leakage(tmp_path: Path) -> None:
    leaked_manifest = {
        "split_policy": "leaky_test",
        "train_factories": ["ft06", "la01"],
        "heldout_factories": ["la01", "la02"],
        "train_tasks": [
            {"task_id": "ft06_breakdown", "factory_id": "ft06", "scenario": "machine_breakdown", "source_sha256": "aaa"},
        ],
        "heldout_tasks": [
            {"task_id": "la01_breakdown", "factory_id": "la01", "scenario": "machine_breakdown", "source_sha256": "bbb"},
        ],
    }
    manifest_path = tmp_path / "leaky_manifest.json"
    manifest_path.write_text(json.dumps(leaked_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Factory leakage detected"):
        prepare_dataset.prepare_dataset(
            manifest_path=manifest_path,
            out_dir=tmp_path / "out",
            sft_paths=[DEMO_DIR / "sft_dataset.jsonl"],
        )


def test_prepare_dataset_rejects_train_val_leakage_and_sha_collision(tmp_path: Path) -> None:
    # Train & Val overlap
    m1 = {
        "train_factories": ["ft06", "la03"],
        "val_factories": ["la03"],
        "test_factories": ["la01"],
        "train_tasks": [],
        "val_tasks": [],
        "test_tasks": [],
    }
    p1 = tmp_path / "m1.json"
    p1.write_text(json.dumps(m1), encoding="utf-8")
    with pytest.raises(ValueError, match="Factory leakage detected.*train&val"):
        prepare_dataset.prepare_dataset(manifest_path=p1, out_dir=tmp_path / "out1")

    # Different factory IDs sharing identical source_sha256 across train & test
    m2 = {
        "train_factories": ["ft06"],
        "heldout_factories": ["ft06_alias"],
        "train_tasks": [
            {"task_id": "t1", "factory_id": "ft06", "scenario": "machine_breakdown", "source_sha256": "same_sha"},
        ],
        "heldout_tasks": [
            {"task_id": "t2", "factory_id": "ft06_alias", "scenario": "material_delay", "source_sha256": "same_sha"},
        ],
    }
    p2 = tmp_path / "m2.json"
    p2.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="identical source_sha256"):
        prepare_dataset.prepare_dataset(manifest_path=p2, out_dir=tmp_path / "out2")


def test_prepare_dataset_routes_heldout_and_clean_control_strictly(tmp_path: Path) -> None:
    manifest = {
        "train_factories": ["ft06", "la03"],
        "heldout_factories": ["la01"],
        "train_tasks": [
            {"task_id": "ft06_clean", "factory_id": "ft06", "scenario": "clean_no_conflict", "source_sha256": "h_ft06"},
            {"task_id": "la03_rush", "factory_id": "la03", "scenario": "export_rush_order", "source_sha256": "h_la03"},
        ],
        "heldout_tasks": [
            {"task_id": "la01_break", "factory_id": "la01", "scenario": "machine_breakdown", "source_sha256": "h_la01"},
        ],
    }
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")

    sft_rows = [
        {"task_id": "ft06_clean", "verdict": "PASS", "score": 1.0, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]},
        {"task_id": "la03_rush", "verdict": "PASS", "score": 0.95, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a2"}]},
        {"task_id": "la01_break", "verdict": "PASS", "score": 0.90, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a3"}]},
        {"task_id": "ft06_clean", "verdict": "FAIL", "score": 0.0, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "bad"}]},
    ]
    sp = tmp_path / "sft.jsonl"
    sp.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    stats = prepare_dataset.prepare_dataset(
        manifest_path=mp,
        out_dir=tmp_path / "out",
        sft_paths=[sp],
        val_factories={"la03"},
        tool_role="user",
    )
    assert stats["train_factories"] == ["ft06"]
    assert stats["val_factories"] == ["la03"]
    assert stats["test_factories"] == ["la01"]
    assert stats["sft"]["filtered_non_pass"] == 1
    assert stats["sft"]["counts_by_split"] == {"train": 1, "val": 1, "test": 1}
    assert stats["sft"]["clean_control_count"] == 1
    assert stats["sft"]["clean_control_ratio"] == pytest.approx(1 / 3, abs=1e-3)


def test_prepare_dataset_cli_dryrun_rejects_unknown_task(tmp_path: Path) -> None:
    sft_bad = tmp_path / "unknown.jsonl"
    sft_bad.write_text(
        json.dumps({"task_id": "ghost_task_999", "verdict": "PASS", "score": 1.0, "messages": [{"role": "user", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown task_id"):
        prepare_dataset.prepare_dataset(
            manifest_path=DEMO_DIR / "bench_split_manifest.json",
            out_dir=tmp_path / "out",
            sft_paths=[sft_bad],
        )


# ---------------------------------------------------------------------------
# 3. YAML configs validation
# ---------------------------------------------------------------------------


EXPECTED_CONFIGS = [
    "sft_qwen25_7b_lora.yaml",
    "dpo_qwen25_7b_lora.yaml",
    "sft_qwen3_8b_lora.yaml",
    "dpo_qwen3_8b_lora.yaml",
]


@pytest.mark.parametrize("filename", EXPECTED_CONFIGS)
def test_yaml_configs_schema_and_portability(filename: str) -> None:
    cfg_path = TRAINING_DIR / "configs" / filename
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    for section in ("pipeline", "model", "data", "lora", "training", "ms_swift", "trl", "hardware"):
        assert section in cfg, f"Missing section {section!r} in {filename}"

    assert cfg["lora"]["r"] == 32
    assert cfg["lora"]["lora_alpha"] == 64
    assert cfg["lora"]["lora_dropout"] == pytest.approx(0.05)
    assert "q_proj" in cfg["lora"]["target_modules"]
    assert cfg["training"]["gradient_checkpointing"] is True
    assert cfg["training"]["lr_scheduler_type"] == "cosine"
    assert cfg["training"]["seed"] == 42
    assert cfg["training"]["data_seed"] == 42
    assert cfg["hardware"]["zero_torch_npu_lockin"] is True
    assert cfg["hardware"]["distributed_backend_cuda"] == "nccl"
    assert cfg["hardware"]["distributed_backend_npu"] == "hccl"

    if cfg["pipeline"] == "dpo":
        assert cfg["model"]["ref_model"] is None
        assert cfg["training"]["beta"] == pytest.approx(0.1)
        assert cfg["ms_swift"]["rlhf_type"] == "dpo"
        assert cfg["trl"]["trainer"] == "DPOTrainer"
    else:
        assert cfg["ms_swift"]["cli_command"] == "sft"
        assert cfg["trl"]["trainer"] == "SFTTrainer"


# ---------------------------------------------------------------------------
# 4. eval_gain_report.py — exact McNemar, bootstrap, and leaderboard matrix
# ---------------------------------------------------------------------------


def _make_synthetic_leaderboard(agent_id: str, rows: list[dict]) -> dict:
    n = len(rows)
    pass_c = sum(1 for r in rows if r["verdict"] == "PASS")
    part_c = sum(1 for r in rows if r["verdict"] == "PARTIAL")
    fail_c = sum(1 for r in rows if r["verdict"] == "FAIL")
    feas_c = pass_c + part_c
    froz_c = sum(1 for r in rows if r["frozen_prefix_violated"])
    clean = [r for r in rows if r["is_clean_control"]]
    clean_fa = sum(1 for r in clean if r["clean_control_false_alarm"])
    gaps = [r["optimality_gap_pct"] for r in rows if r["optimality_gap_pct"] is not None]
    return {
        "benchmark": "ReschedBench",
        "num_models": 1,
        "num_episodes": n,
        "rankings": [
            {
                "agent_id": agent_id,
                "backend_name": "openai",
                "model_name": agent_id,
                "num_tasks": n,
                "pass_count": pass_c,
                "partial_count": part_c,
                "fail_count": fail_c,
                "pass_rate": round(pass_c / n, 4),
                "partial_rate": round(part_c / n, 4),
                "fail_rate": round(fail_c / n, 4),
                "avg_score": round(sum(r["score"] for r in rows) / n, 4),
                "feasible_count": feas_c,
                "feasible_rate": round(feas_c / n, 4),
                "avg_optimality_gap_pct": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "avg_steps": 8.0,
                "avg_turns": 8.0,
                "avg_elapsed_ms": 100.0,
                "avg_tokens_est": 5000.0,
                "frozen_prefix_violation_count": froz_c,
                "frozen_prefix_violation_rate": round(froz_c / n, 4),
                "clean_control_count": len(clean),
                "clean_control_false_alarm_count": clean_fa,
                "clean_control_false_alarm_rate": round(clean_fa / len(clean), 4) if clean else 0.0,
                "format_error_total": 0,
                "loop_detected_count": 0,
                "sandbox_escape_attempt_total": 0,
                "rank": 1,
            }
        ],
        "per_task": rows,
    }


def _row(agent_id: str, tid: str, verdict: str, score: float, gap: float | None, *, frozen: bool = False, clean: bool = False, fa: bool = False) -> dict:
    return {
        "agent_id": agent_id,
        "task_id": tid,
        "verdict": verdict,
        "score": score,
        "objective_value": 100 if gap is not None else None,
        "optimal_objective": 80,
        "optimality_gap_pct": gap,
        "num_steps": 8,
        "total_elapsed_ms": 100.0,
        "total_tokens_est": 5000,
        "frozen_prefix_violated": frozen,
        "is_clean_control": clean,
        "clean_control_false_alarm": fa,
        "termination_reason": "finished",
        "failure_category": "none" if verdict == "PASS" else "agent_execution_error",
        "failure_subreason": "passed" if verdict == "PASS" else "test_failure",
    }


def test_mcnemar_exact_analytical_value() -> None:
    res = eval_gain_report.mcnemar_test(8, 0)
    assert res["exact_p_value"] == pytest.approx(2.0 * (0.5 ** 8), abs=1e-7)
    tie = eval_gain_report.mcnemar_test(3, 3)
    assert tie["exact_p_value"] == pytest.approx(1.0)
    zero = eval_gain_report.mcnemar_test(0, 0)
    assert zero["exact_p_value"] == pytest.approx(1.0)
    # Ensure large-n branch (lgamma) does not overflow
    large = eval_gain_report.mcnemar_test(600, 500)
    assert 0.0 < large["exact_p_value"] < 0.01


def test_eval_gain_report_synthetic_base_sft_dpo(tmp_path: Path) -> None:
    base_rows = [
        _row("base", f"t{i}", "FAIL", 0.0, None, frozen=(i < 4)) for i in range(6)
    ] + [
        _row("base", "t6", "PARTIAL", 0.5, 40.0),
        _row("base", "t7", "PARTIAL", 0.6, 30.0),
        _row("base", "c0", "FAIL", 0.0, None, clean=True, fa=True),
        _row("base", "c1", "FAIL", 0.0, None, clean=True, fa=True),
        _row("base", "c2", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("base", "p0", "PASS", 0.95, 4.0),
    ]
    sft_rows = [
        _row("sft", f"t{i}", "PASS" if i < 4 else "PARTIAL", 0.92 if i < 4 else 0.7, 5.0 if i < 4 else 20.0)
        for i in range(6)
    ] + [
        _row("sft", "t6", "PASS", 0.95, 5.0),
        _row("sft", "t7", "PARTIAL", 0.75, 15.0),
        _row("sft", "c0", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("sft", "c1", "FAIL", 0.0, None, clean=True, fa=True),
        _row("sft", "c2", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("sft", "p0", "PASS", 0.96, 3.0),
    ]
    dpo_rows = [
        _row("dpo", f"t{i}", "PASS", 0.97, 2.0) for i in range(6)
    ] + [
        _row("dpo", "t6", "PASS", 0.98, 1.5),
        _row("dpo", "t7", "PASS", 0.94, 4.5),
        _row("dpo", "c0", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("dpo", "c1", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("dpo", "c2", "PASS", 1.0, 0.0, clean=True, fa=False),
        _row("dpo", "p0", "PASS", 0.95, 4.0),
    ]

    base_p = tmp_path / "base_model.json"
    sft_p = tmp_path / "sft_model.json"
    dpo_p = tmp_path / "dpo_model.json"
    base_p.write_text(json.dumps(_make_synthetic_leaderboard("base", base_rows)), encoding="utf-8")
    sft_p.write_text(json.dumps(_make_synthetic_leaderboard("sft", sft_rows)), encoding="utf-8")
    dpo_p.write_text(json.dumps(_make_synthetic_leaderboard("dpo", dpo_rows)), encoding="utf-8")

    md_out = tmp_path / "gain_report.md"
    json_out = tmp_path / "gain_report.json"
    report = eval_gain_report.generate_gain_report(
        [("Base", base_p, None), ("SFT", sft_p, None), ("DPO", dpo_p, None)],
        out_md=md_out,
        out_json=json_out,
        n_bootstrap=2000,
        seed=42,
    )

    assert md_out.is_file() and json_out.is_file()
    comps = {c["comparison"]: c for c in report["comparisons"]}
    assert set(comps.keys()) == {"SFT vs Base", "DPO vs Base", "DPO vs SFT"}

    dpo_vs_base = comps["DPO vs Base"]
    assert dpo_vs_base["n_paired_tasks"] == 12
    assert dpo_vs_base["deltas"]["pass_rate_delta_pp"] == pytest.approx((10 / 12) * 100.0, abs=0.05)
    assert dpo_vs_base["deltas"]["frozen_violation_drop_pp"] == pytest.approx((4 / 12) * 100.0, abs=0.05)
    assert dpo_vs_base["deltas"]["clean_control_false_alarm_drop_pp"] == pytest.approx((2 / 3) * 100.0, abs=0.05)
    assert dpo_vs_base["deltas"]["optimality_gap_reduction_pp"] > 0
    assert dpo_vs_base["mcnemar_pass"]["b_0_to_1"] == 10
    assert dpo_vs_base["mcnemar_pass"]["c_1_to_0"] == 0
    assert dpo_vs_base["mcnemar_pass"]["exact_p_value"] == pytest.approx(2.0 * (0.5 ** 10), abs=1e-6)
    assert dpo_vs_base["bootstrap_score_delta"]["ci_95_low"] > 0
    assert dpo_vs_base["bootstrap_score_delta"]["p_value"] < 0.01

    md_text = md_out.read_text(encoding="utf-8")
    assert "Fine-Tuning Gain Matrix" in md_text
    assert "DPO vs Base" in md_text
    assert "McNemar p" in md_text

    # Reproducibility check
    report2 = eval_gain_report.generate_gain_report(
        [("Base", base_p, None), ("DPO", dpo_p, None)],
        n_bootstrap=2000,
        seed=42,
    )
    assert (
        report2["comparisons"][0]["bootstrap_score_delta"]["ci_95_low"]
        == dpo_vs_base["bootstrap_score_delta"]["ci_95_low"]
    )


def test_eval_gain_report_on_demo_heuristic_self_compare(tmp_path: Path) -> None:
    heur_path = DEMO_DIR / "benchmark_heuristic_leaderboard.json"
    report = eval_gain_report.generate_gain_report(
        [("Base", heur_path, None), ("SFT", heur_path, None)],
        out_md=tmp_path / "self.md",
        out_json=tmp_path / "self.json",
        n_bootstrap=500,
        seed=7,
    )
    c = report["comparisons"][0]
    assert c["n_paired_tasks"] == 7
    assert c["deltas"]["pass_rate_delta_pp"] == 0.0
    assert c["mcnemar_pass"]["exact_p_value"] == 1.0
    assert c["bootstrap_score_delta"]["p_value"] == 1.0


# ---------------------------------------------------------------------------
# 5. Shell scripts lint (LF endings, required flags, bash -n syntax)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script_name", ["run_hidevlab_train.sh", "run_cuda_eval.sh"])
def test_shell_scripts_portable_and_valid_syntax(script_name: str) -> None:
    path = TRAINING_DIR / script_name
    assert path.is_file()
    raw = path.read_bytes()
    assert b"\r\n" not in raw, f"Expected LF line endings in {script_name}"
    text = raw.decode("utf-8")
    assert "HF_ENDPOINT" in text
    assert "https://hf-mirror.com" in text
    assert "SEED" in text
    assert "sha256sum" in text
    assert "import torch_npu" not in text

    bash_bin = shutil.which("bash") or (
        r"C:\Program Files\Git\bin\bash.exe" if Path(r"C:\Program Files\Git\bin\bash.exe").is_file() else None
    )
    if bash_bin:
        proc = subprocess.run([bash_bin, "-n", str(path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {script_name}: {proc.stderr}"
