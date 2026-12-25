"""Smoke tests for ReschedBench Studio (offline static builder + Gradio-optional app)."""

from __future__ import annotations

import builtins
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.workspace import compute_dir_fingerprint
from studio import app as studio_app
from studio.build_static_studio import HELDOUT_SPLITS, REDACTED_PLACEHOLDER, build_static_studio

PAYLOAD_RE = re.compile(r"const STUDIO_DATA = (\{.*?\});\s*\n", re.DOTALL)
EXTERNAL_ATTR_RE = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.IGNORECASE)
EXTERNAL_CSS_RE = re.compile(r"""(?:@import\s+["']?https?://|url\(\s*["']?https?://)""", re.IGNORECASE)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]"
)


def _extract_payload(html_text: str) -> dict:
    m = PAYLOAD_RE.search(html_text)
    assert m is not None, "Could not locate embedded STUDIO_DATA JSON payload"
    return json.loads(m.group(1))


def _expected_task_dirs() -> list[Path]:
    return sorted(p.parent.parent for p in (REPO_ROOT / "tasks").glob("*/private_eval/task_spec.json"))


def test_build_static_studio_and_zero_cdn(tmp_path: Path) -> None:
    out_file = tmp_path / "static_studio.html"
    built_path, payload = build_static_studio(out_path=out_file)
    assert built_path.is_file()
    html_text = built_path.read_text(encoding="utf-8")
    assert len(html_text) > 20_000

    # Zero external CDN assets and zero emoji watermarks
    assert EXTERNAL_ATTR_RE.search(html_text) is None
    assert EXTERNAL_CSS_RE.search(html_text) is None
    assert EMOJI_RE.search(html_text) is None

    # Key interactive workbench elements exist
    for token in (
        "Reset Workspace",
        "swap-material",
        "ganttBaselineWrap",
        "ganttRevisedWrap",
        "timelineList",
        "calTable",
        "state_hash_before",
        "state_hash_after",
    ):
        assert token in html_text

    embedded = _extract_payload(html_text)
    assert embedded["num_tasks"] == payload["num_tasks"]


def test_committed_static_studio_matches_all_tasks() -> None:
    static_path = REPO_ROOT / "studio" / "static_studio.html"
    assert static_path.is_file(), "Run `python studio/build_static_studio.py` first"
    html_text = static_path.read_text(encoding="utf-8")
    assert EXTERNAL_ATTR_RE.search(html_text) is None
    assert EXTERNAL_CSS_RE.search(html_text) is None
    assert EMOJI_RE.search(html_text) is None

    embedded = _extract_payload(html_text)
    expected_dirs = _expected_task_dirs()
    embedded_names = [t["dir_name"] for t in embedded["tasks"]]
    assert sorted(embedded_names) == sorted(p.name for p in expected_dirs)
    assert "la02_swap_demo" in embedded_names
    assert any(n.startswith("ft06_") for n in embedded_names)
    assert any(n.startswith("la01_") for n in embedded_names)

    required_tiers = {"optimal", "alternative", "bad_changelog", "frozen_edit", "untouched_baseline"}
    for task in embedded["tasks"]:
        tdir = REPO_ROOT / "tasks" / task["dir_name"]
        assert task["workspace_init_hash"] == compute_dir_fingerprint(tdir / "public_workspace")
        spec = json.loads((tdir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        assert task["source_sha256"] == spec["instance"]["source_sha256"]
        assert len(task["public_files"]) >= 6

        cal = task["calibration"]
        assert cal["all_matched"] is True
        assert cal["total_count"] == 5
        assert {f["tier_key"] for f in cal["fixtures"]} == required_tiers

        tr_pass = task["trajectories"]["pass"]
        tr_fail = task["trajectories"]["fail"]
        assert tr_pass["trajectory"]["verdict"] == "PASS"
        assert tr_fail["trajectory"]["verdict"] == "FAIL"
        assert tr_pass["replay"]["replay_ok"] is True
        assert tr_fail["replay"]["replay_ok"] is True

        # Held-out (heldout/val/test) redaction check: zero oracle schedule/change_log leakage
        is_heldout = str(task.get("split", "")).lower() in HELDOUT_SPLITS
        assert task.get("heldout_redacted") is is_heldout
        if is_heldout:
            assert task["reference_schedule"] is None
            assert task["reference_change_log"] is None
            for fx in cal["fixtures"]:
                if fx["tier_key"] != "untouched_baseline":
                    assert fx.get("redacted") is True
                    assert fx["schedule_rows"] is None
                    assert fx["change_log"] is None
            assert tr_pass["trajectory"].get("redacted") is True
            for step in tr_pass["trajectory"]["steps"]:
                if step["action"]["tool"] == "write_file":
                    assert step["action"]["args"]["content"] == REDACTED_PLACEHOLDER
        else:
            assert isinstance(task["reference_schedule"], list) and len(task["reference_schedule"]) > 0
            assert isinstance(task["reference_change_log"], dict)


def test_app_safe_import_and_missing_gradio_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    real_import = builtins.__import__

    def _block_gradio(name: str, *args, **kwargs):
        if name == "gradio" or name.startswith("gradio."):
            raise ModuleNotFoundError("No module named 'gradio'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(studio_app, "is_gradio_available", lambda: False)
    monkeypatch.setattr(builtins, "__import__", _block_gradio)

    with pytest.raises(RuntimeError, match="pip install"):
        studio_app.build_demo()

    with pytest.raises(SystemExit) as exc:
        studio_app.main([])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "gradio" in captured.err.lower()
    assert "static_studio.html" in captured.err


def test_app_backend_helpers_and_swap_upload(tmp_path: Path) -> None:
    tasks = studio_app.discover_tasks()
    assert len(tasks) == len(_expected_task_dirs())

    sample_task = Path(tasks[0]["task_dir"])
    gantt_html = studio_app.build_gantt_pair_html(sample_task, tag="smoke")
    assert "<svg" in gantt_html
    assert EXTERNAL_ATTR_RE.search(gantt_html) is None

    all_ok, rows, _ = studio_app.calibrate_task_table(sample_task)
    assert all_ok is True
    assert len(rows) == 5

    ws_info = studio_app.inspect_public_workspace(sample_task)
    assert ws_info["fingerprint"] == compute_dir_fingerprint(sample_task / "public_workspace")

    la03 = REPO_ROOT / "data" / "orlib_raw" / "la03"
    assert la03.is_file()
    res = studio_app.run_swap_material_upload(
        la03,
        scenario="machine_breakdown",
        seed=7,
        out_root=tmp_path / "swap_out",
    )
    assert res["summary"]["calibration_all_matched"] is True
    assert len(res["calibration_rows"]) == 5
    assert "<svg" in res["gantt_html"]
    assert Path(res["zip_path"]).is_file()
    assert Path(res["zip_path"]).stat().st_size > 1000
    assert importlib.import_module("studio.app") is not None


def test_p0_3_gradio_app_redacts_heldout_val_and_test_splits(tmp_path: Path) -> None:
    """studio/app.py strictly redacts reference_schedule, J*, and oracle calibration notes for heldout/val/test."""
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    manifest = {
        "split_policy": "strict_source_factory_group_split",
        "train_factories": ["ft06"],
        "heldout_factories": [],
        "val_factories": ["la01"],
        "test_factories": ["la02"],
    }
    (demo_dir / "bench_split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    tasks = studio_app.discover_tasks(demo_outputs_dir=demo_dir)
    by_name = {t["dir_name"]: t for t in tasks}

    # Train tasks keep oracle metadata; val/test tasks redact J* and set heldout_redacted=True.
    assert by_name["ft06_breakdown"]["heldout_redacted"] is False
    assert isinstance(by_name["ft06_breakdown"]["optimal_objective"], int)

    for held_name, expected_split in (("la01_breakdown", "val"), ("la02_swap_demo", "test")):
        entry = by_name[held_name]
        assert entry["split"] == expected_split
        assert entry["heldout_redacted"] is True
        assert entry["optimal_objective"] is None

        td = Path(entry["task_dir"])
        ref = json.loads((td / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
        gantt_html = studio_app.build_gantt_pair_html(td, tag="p03", demo_outputs_dir=demo_dir)
        assert REDACTED_PLACEHOLDER in gantt_html
        assert "Optimal Reference Schedule" not in gantt_html
        assert f"J*={ref['optimal_objective']}" not in gantt_html
        assert f"moved={ref['optimal_num_moved_ops']}" not in gantt_html
        assert gantt_html.count("<svg") == 1  # Baseline SVG only

        all_ok, rows, raw_cal = studio_app.calibrate_task_table(td, demo_outputs_dir=demo_dir)
        assert all_ok is True
        assert raw_cal["heldout_redacted"] is True
        for row in rows:
            if row[0] != "untouched_baseline":
                assert row[5] == REDACTED_PLACEHOLDER

    # Default manifest (demo_outputs/bench_split_manifest.json) also redacts la01/la02 heldout + v03 test split.
    default_la01_html = studio_app.build_gantt_pair_html(REPO_ROOT / "tasks" / "la01_breakdown", tag="def")
    assert REDACTED_PLACEHOLDER in default_la01_html
    assert default_la01_html.count("<svg") == 1

    v03_test_task = REPO_ROOT / "tasks_v03" / "v03_mk01_machine_breakdown"
    if v03_test_task.is_dir():
        v03_html = studio_app.build_gantt_pair_html(v03_test_task, tag="v03t")
        assert REDACTED_PLACEHOLDER in v03_html
        assert v03_html.count("<svg") == 1
