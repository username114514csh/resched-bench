"""Regression checks for the anonymous OmniaBench export."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SLOT_TERM = " + sum_j(missed_cutoff_penalty_slot(j) if C_j > cutoff_time_slot(j) else 0)"


@pytest.fixture(scope="module")
def omnia():
    path = ROOT / "integrations" / "opendcai" / "export_to_omnia_v2.py"
    spec = importlib.util.spec_from_file_location("export_to_omnia_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("pack,count", [("tasks", 7), ("tasks_v03", 24), ("expert_pack/tasks_hard", 12)])
def test_public_export_is_blind(omnia, pack, count, tmp_path, capsys):
    source = ROOT / pack
    assert omnia.main(["--tasks-dir", str(source), "--out-dir", str(tmp_path), "--public-only"]) == 0
    payload = capsys.readouterr().out + "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
    for spec in source.glob("*/private_eval/task_spec.json"):
        data = json.loads(spec.read_text(encoding="utf-8"))
        assert data["task_id"] not in payload
        assert data["disruption"]["scenario"] not in payload
    for label in ("rubric", "clean", "no conflict", "expected_", "target_", "scenario", "private_", "planted_problem"):
        assert label not in payload.lower()

    tasks = (tmp_path / "omnia_v2_tasks.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in tasks]
    assert len(records) == len({r["task_id"] for r in records}) == count
    for record in records:
        assert SLOT_TERM in record["task"]
        assert "t_disrupt" in record["source_notice_md"]
        assert "freeze_rule" in record["policies_yaml_raw"]
        assert "baseline_schedule.csv" in record["task"]
        assert not record["taxonomy"].get("secondary")
        assert record["task"].count("rescheduled") == record["task"].count("no_change_needed") == 1


@pytest.mark.parametrize("leak", [
    "target_action: change", "expected_action_status: unchanged", "rubrics: []", "is_clean_control: true",
    "ft06_breakdown", "machine_breakdown", "material_delay", "status: rescheduled", "status: no_change_needed",
])
def test_public_export_rejects_embedded_labels_before_writing(omnia, tmp_path, leak):
    task = shutil.copytree(ROOT / "tasks" / "ft06_breakdown", tmp_path / "input")
    with (task / "public_workspace" / "disruption_notice.md").open("a", encoding="utf-8") as notice:
        notice.write(f"\n{leak}\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        omnia.export_omnia_v2(task, out, public_only=True)
    assert not (out / "omnia_v2_tasks.jsonl").exists()


def test_public_ids_shuffle_before_assignment(omnia, tmp_path, monkeypatch):
    source = ROOT / "tasks_v03"
    assigned = {}
    build = omnia._build_task_record

    def capture(path, gid, *args, **kwargs):
        assigned[path.name] = gid
        return build(path, gid, *args, **kwargs)

    monkeypatch.setattr(omnia, "_build_task_record", capture)
    omnia.export_omnia_v2(source, tmp_path / "first", public_only=True)
    first = assigned.copy()
    assigned.clear()
    omnia.export_omnia_v2(source, tmp_path / "second", public_only=True)
    assert assigned == first
    assert any(gid > min(v for k, v in assigned.items() if k.startswith(name.split("clean_")[0]))
               for name, gid in assigned.items() if "clean_" in name)

    assigned.clear()
    omnia.export_omnia_v2(source, tmp_path / "private")
    assert list(assigned) == sorted(assigned)


def test_public_export_rejects_evaluator_trajectories(omnia, tmp_path):
    trajectory = ROOT / "demo_outputs" / "trajectory_pass.json"
    with pytest.raises(ValueError, match="trajector"):
        omnia.export_omnia_v2(ROOT / "tasks", tmp_path, public_only=True, trajectory_paths=[trajectory])
    (tmp_path / "omnia_v2_trajectories.jsonl").touch()
    with pytest.raises(ValueError, match="trajector"):
        omnia.export_omnia_v2(ROOT / "tasks", tmp_path, public_only=True)


def test_evaluator_export_keeps_labels_and_corrected_brief(omnia):
    record, _ = omnia._build_task_record(ROOT / "tasks" / "ft06_clean_control", 1, omnia.DEFAULT_ROUTE)
    assert record["private_reference"]["is_clean_control"]
    assert record["rubrics"]
    assert SLOT_TERM in record["omnia_v2"]["proposal_fields"]["brief"]
