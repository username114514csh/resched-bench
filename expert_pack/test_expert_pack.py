"""Comprehensive pytest suite for ReschedBench-Hard (Expert-Tier Stress Pack v0.4).

Verifies:
  1. All 12 generated baseline schedules have zero machine overlaps, zero precedence violations,
     and exact machine/duration integrity.
  2. Zero private_eval / oracle leakage inside any public_workspace/ (Gate 1) and deterministic
     TaskWorkspace reset SHA-256 consistency (Gate 2).
  3. Zero raw instance, factory_id, or source_sha256 overlap with tasks_v03/ (and legacy tasks/),
     covering all 8 unused instances (la05, la07, la08, la09, la10, orb02, mk02, mk03).
  4. All 12 tasks pass 5/5 canonical calibrate_task fixtures and satisfy <=10s per-task solve cap.
  5. build_hard_pack.py deterministic repeatability (bit-for-bit public_workspace & exact optimal
     schedules across independent builds).
  6. Non-cheating guarantee (zero ortools imports in baseline solvers) and eval_hard_headroom.py
     clean execution proving meaningful headroom (Simple Dispatch < SA < OR-Tools Oracle).
"""

from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import pytest

EXPERT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.cleanroom_gate_audit import (
    ALLOWED_PUBLIC_FILES,
    check_task_reset_determinism,
    scan_task_leakage,
)
from expert_pack.build_hard_pack import (
    DEFAULT_OUT_DIR,
    DEFAULT_SEED,
    HARD_BLUEPRINTS,
    UNUSED_RAW_MAP,
    assert_zero_overlap_with_existing_suites,
    build_hard_pack,
    collect_existing_suite_factories,
    validate_schedule_integrity,
)
from expert_pack.eval_hard_headroom import evaluate_hard_headroom
from resched_bench.models import FactoryInstance, ScheduleEntry
from resched_bench.orlib_parser import sha256_file
from resched_bench.verifier import calibrate_task
from resched_bench.workspace import compute_dir_fingerprint

HARD_TASK_DIRS = sorted(p.parent.parent for p in DEFAULT_OUT_DIR.glob("*/private_eval/task_spec.json"))
EXPECTED_UNUSED_FACTORIES = {"la05", "la07", "la08", "la09", "la10", "orb02", "mk02", "mk03"}


# ---------------------------------------------------------------------------
# 1. Pack inventory & zero overlap with tasks_v03/ (and legacy tasks/)
# ---------------------------------------------------------------------------


def test_hard_pack_has_exact_12_tasks_and_all_8_unused_factories() -> None:
    assert len(HARD_BLUEPRINTS) == 12
    assert len(HARD_TASK_DIRS) == 12, f"Expected 12 generated tasks in {DEFAULT_OUT_DIR}, found {len(HARD_TASK_DIRS)}"

    found_ids = {d.name for d in HARD_TASK_DIRS}
    expected_ids = {bp.task_id for bp in HARD_BLUEPRINTS}
    assert found_ids == expected_ids

    used_factories = set()
    pillars = {}
    for tdir in HARD_TASK_DIRS:
        spec = json.loads((tdir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        used_factories.add(spec["factory_id"])
        p = spec["hard_pillar"]
        pillars[p] = pillars.get(p, 0) + 1

    assert used_factories == EXPECTED_UNUSED_FACTORIES
    assert pillars == {
        "cliff_cutoff": 3,
        "triple_cascade": 4,
        "fjsp_routing": 3,
        "hard_clean_decoy": 2,
    }


def test_zero_factory_and_sha256_overlap_with_tasks_v03_and_legacy() -> None:
    audit = assert_zero_overlap_with_existing_suites()
    assert audit["factory_overlap_v03"] == []
    assert audit["sha256_overlap_v03"] == []
    assert audit["factory_overlap_legacy"] == []
    assert audit["sha256_overlap_legacy"] == []

    v03_fids, v03_shas = collect_existing_suite_factories([REPO_ROOT / "tasks_v03"])
    leg_fids, leg_shas = collect_existing_suite_factories([REPO_ROOT / "tasks"])

    for tdir in HARD_TASK_DIRS:
        spec = json.loads((tdir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        ref = json.loads((tdir / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
        fid = spec["factory_id"]
        src_sha = spec["instance"]["source_sha256"]
        src_rel = spec["instance"]["source_path"]

        assert fid in EXPECTED_UNUSED_FACTORIES
        assert fid not in v03_fids, f"Factory {fid} overlaps with tasks_v03/"
        assert fid not in leg_fids, f"Factory {fid} overlaps with tasks/"
        assert src_sha not in v03_shas, f"SHA-256 for {fid} overlaps with tasks_v03/"
        assert src_sha not in leg_shas, f"SHA-256 for {fid} overlaps with tasks/"
        assert ref["provenance_sha256"] == src_sha

        raw_file = REPO_ROOT / src_rel
        assert raw_file.is_file(), f"Missing raw benchmark file: {raw_file}"
        assert sha256_file(raw_file) == src_sha


# ---------------------------------------------------------------------------
# 2. Baseline schedule conflict-free integrity (0 overlaps, 0 precedence viol)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_dir", HARD_TASK_DIRS, ids=lambda p: p.name)
def test_baseline_schedule_zero_overlaps_and_zero_precedence_violations(task_dir: Path) -> None:
    spec = json.loads((task_dir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
    instance = FactoryInstance.from_dict(spec["instance"])

    # Read directly from public_workspace/baseline_schedule.csv
    csv_path = task_dir / "public_workspace" / "baseline_schedule.csv"
    assert csv_path.is_file()
    baseline = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["job_id"].strip(), int(row["op_idx"]))
            assert key not in baseline, f"Duplicate op {key} in {csv_path}"
            baseline[key] = ScheduleEntry(
                job_id=key[0],
                op_idx=key[1],
                machine_id=row["machine_id"].strip(),
                start=int(row["start"]),
                end=int(row["end"]),
            )

    errors = validate_schedule_integrity(instance, baseline)
    assert errors == [], f"Baseline integrity failures in {task_dir.name}: {errors}"

    # Verify exact agreement with private spec baseline
    spec_rows = sorted(spec["baseline_schedule"], key=lambda r: (r["job_id"], int(r["op_idx"])))
    pub_rows = sorted((e.to_dict() for e in baseline.values()), key=lambda r: (r["job_id"], r["op_idx"]))
    assert pub_rows == spec_rows


# ---------------------------------------------------------------------------
# 3. Zero private_eval leakage & deterministic workspace reset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_dir", HARD_TASK_DIRS, ids=lambda p: p.name)
def test_zero_private_eval_leakage_in_public_workspace(task_dir: Path) -> None:
    pub = task_dir / "public_workspace"
    pub_files = {p.relative_to(pub).as_posix() for p in pub.rglob("*") if p.is_file()}
    assert pub_files.issubset(ALLOWED_PUBLIC_FILES), f"Unexpected files in {pub}: {pub_files - ALLOWED_PUBLIC_FILES}"
    assert {
        "orders.csv",
        "operations.csv",
        "machines.json",
        "baseline_schedule.csv",
        "disruption_notice.md",
        "policies.yaml",
        "shipping_slots.csv",
        "inventory_lots.csv",
        "maintenance_log.json",
    }.issubset(pub_files)

    gate1 = scan_task_leakage("tasks_hard", task_dir)
    assert gate1["passed"], f"Leakage detected in {task_dir.name}: {gate1['hard_leaks']}"
    assert gate1["hard_leaks"] == []

    gate2 = check_task_reset_determinism("tasks_hard", task_dir, cycles=2)
    assert gate2["passed"], f"Reset determinism failed in {task_dir.name}: {gate2['errors']}"


# ---------------------------------------------------------------------------
# 4. Canonical 5-fixture calibration & bounded OR-Tools solve time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_dir", HARD_TASK_DIRS, ids=lambda p: p.name)
def test_task_calibrates_5_of_5_and_bounded_solve_time(task_dir: Path) -> None:
    ref = json.loads((task_dir / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
    assert ref["solver_wall_s"] <= 10.0, f"{task_dir.name} solve wall time {ref['solver_wall_s']}s exceeded 10s cap"
    assert ref["solver_status"] in ("OPTIMAL", "FEASIBLE")
    assert ref["proven_gap_pct"] <= 15.0, f"{task_dir.name} proven gap {ref['proven_gap_pct']}% too loose"

    cal = calibrate_task(task_dir)
    assert len(cal.fixtures) == 5
    assert cal.all_matched, [
        (f.fixture_name, f.expected_verdict, f.actual_verdict, f.notes) for f in cal.fixtures if not f.matched
    ]


# ---------------------------------------------------------------------------
# 5. build_hard_pack.py deterministic repeatability
# ---------------------------------------------------------------------------


def test_build_hard_pack_deterministic_repeatability(tmp_path: Path) -> None:
    """Rebuild 3 representative tasks (JSP cliff, FJSP routing, clean decoy) twice and assert exact equality."""
    sample_ids = {
        "v04_la07_cliff_breakdown",
        "v04_mk02_fjsp_cliff_breakdown",
        "v04_la05_clean_decoy",
    }
    sample_bps = tuple(bp for bp in HARD_BLUEPRINTS if bp.task_id in sample_ids)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    build_hard_pack(out_dir=out_a, seed=DEFAULT_SEED, blueprints=sample_bps)
    build_hard_pack(out_dir=out_b, seed=DEFAULT_SEED, blueprints=sample_bps)

    for bp in sample_bps:
        ta = out_a / bp.task_id
        tb = out_b / bp.task_id
        # Bit-for-bit identical public_workspace/
        assert compute_dir_fingerprint(ta / "public_workspace") == compute_dir_fingerprint(tb / "public_workspace")
        # Also matches committed expert_pack/tasks_hard/ bit-for-bit!
        committed = DEFAULT_OUT_DIR / bp.task_id
        assert compute_dir_fingerprint(ta / "public_workspace") == compute_dir_fingerprint(committed / "public_workspace")

        # Identical reference solutions (excluding non-deterministic wall-clock timer)
        ra = json.loads((ta / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
        rb = json.loads((tb / "private_eval" / "reference_solution.json").read_text(encoding="utf-8"))
        ra.pop("solver_wall_s", None)
        rb.pop("solver_wall_s", None)
        assert ra == rb


# ---------------------------------------------------------------------------
# 6. Non-cheating baseline guarantee & eval_hard_headroom.py headroom proof
# ---------------------------------------------------------------------------


def test_classical_baselines_have_zero_ortools_imports() -> None:
    zoo_path = REPO_ROOT / "analysis" / "baseline_solvers_zoo.py"
    tree = ast.parse(zoo_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "ortools" not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "ortools" not in mod.lower()


def test_eval_hard_headroom_proves_meaningful_headroom(tmp_path: Path) -> None:
    # Run full evaluation with a fast deterministic SA budget in tmp_path to verify clean end-to-end execution
    rep = evaluate_hard_headroom(
        tasks_dir=DEFAULT_OUT_DIR,
        output_dir=tmp_path,
        seed=DEFAULT_SEED,
        sa_budget_s=0.6,
    )
    assert (tmp_path / "hard_headroom_report.json").is_file()
    assert (tmp_path / "hard_headroom_report.md").is_file()
    assert rep["num_tasks"] == 12
    assert rep["oracle_reference"]["pass_count"] == 12
    assert rep["headroom_checks"]["oracle_100pct_pass"] is True
    assert rep["headroom_checks"]["no_baseline_beats_oracle"] is True
    assert rep["headroom_checks"]["sa_beats_simple_dispatch_score"] is True
    assert rep["headroom_checks"]["sa_beats_simple_dispatch_gap"] is True
    assert rep["headroom_checks"]["meaningful_headroom_over_sa"] is True

    # Also verify canonical outputs generated by python expert_pack/eval_hard_headroom.py
    canon_json = EXPERT_DIR / "outputs" / "hard_headroom_report.json"
    canon_md = EXPERT_DIR / "outputs" / "hard_headroom_report.md"
    assert canon_json.is_file() and canon_md.is_file()
    canon = json.loads(canon_json.read_text(encoding="utf-8"))
    assert canon["headroom_checks"]["meaningful_headroom_over_sa"] is True
    assert canon["headroom_checks"]["no_baseline_beats_oracle"] is True
    sa_entry = next(r for r in canon["rankings"] if r["solver_id"] == "SimulatedAnnealingBaseline")
    assert sa_entry["pass_rate"] < 0.60
    assert sa_entry["clean_control_false_alarm_rate"] == 0.0
