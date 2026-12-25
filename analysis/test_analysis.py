"""Pytest suite validating difficulty_profiler, baseline_solvers_zoo, and cleanroom_gate_audit."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
OUTPUT_DIR = ANALYSIS_DIR / "outputs"

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import baseline_solvers_zoo as zoo
import cleanroom_gate_audit as audit
import difficulty_profiler as profiler


# ---------------------------------------------------------------------------
# 1. Static & subprocess anti-cheat verification
# ---------------------------------------------------------------------------


def test_heuristic_zoo_never_imports_ortools_ast() -> None:
    """AST static check: baseline_solvers_zoo.py must never import ortools anywhere."""
    src = (ANALYSIS_DIR / "baseline_solvers_zoo.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="baseline_solvers_zoo.py")
    bad_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ortools" or alias.name.startswith("ortools."):
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "ortools" or mod.startswith("ortools."):
                bad_imports.append(mod)
    assert bad_imports == [], f"Forbidden ortools imports found: {bad_imports}"


def test_no_solver_code_references_private_eval() -> None:
    """Every solver class & parser function must never reference private_eval in code or strings."""
    src = (ANALYSIS_DIR / "baseline_solvers_zoo.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="baseline_solvers_zoo.py")
    harness_names = {"evaluate_zoo", "main"}
    for idx, node in enumerate(tree.body):
        # Skip module docstring only
        if idx == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.FunctionDef) and node.name in harness_names:
            continue
        seg = ast.get_source_segment(src, node) or ""
        assert "private_eval" not in seg, f"Solver section references private_eval: {getattr(node, 'name', '')}"


def test_all_four_solvers_run_without_ortools_and_without_private_eval(tmp_path: Path) -> None:
    """Fresh subprocess with ortools hard-blocked and private_eval absent succeeds for all 4 solvers."""
    sample_tasks = [
        REPO_ROOT / "tasks" / "ft06_breakdown",
        REPO_ROOT / "tasks" / "ft06_export_rush",
        REPO_ROOT / "tasks_v03" / "v03_ft06_compound_cascade",
        REPO_ROOT / "tasks_v03" / "v03_la01_order_scope_change",
        REPO_ROOT / "tasks_v03" / "v03_mk01_machine_breakdown",
        REPO_ROOT / "tasks_v03" / "v03_ft06_clean_no_conflict",
    ]
    copied_ws = []
    for td in sample_tasks:
        dst = tmp_path / td.name / "public_workspace"
        shutil.copytree(td / "public_workspace", dst)
        copied_ws.append(str(dst))

    script = f"""
import sys, json
from pathlib import Path
# Hard-block ortools before importing zoo
sys.modules["ortools"] = None
sys.modules["ortools.sat"] = None
sys.modules["ortools.sat.python"] = None
sys.modules["ortools.sat.python.cp_model"] = None
sys.path.insert(0, {str(ANALYSIS_DIR)!r})
import baseline_solvers_zoo as zoo
solvers = zoo.build_zoo(seed=2027, sa_budget_s=0.15)
ws_list = {copied_ws!r}
for ws_str in ws_list:
    ws = Path(ws_str)
    for s in solvers:
        res = s.solve(ws)
        assert (ws / "revised_schedule.csv").is_file()
        assert (ws / "change_log.json").is_file()
        log = json.loads((ws / "change_log.json").read_text(encoding="utf-8"))
        assert log["status"] in ("rescheduled", "no_change_needed")
assert sys.modules.get("ortools") is None
print("OK_ISOLATED", len(ws_list) * len(solvers))
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "OK_ISOLATED 24" in proc.stdout


def test_sa_determinism_and_frozen_safety(tmp_path: Path) -> None:
    src_pub = REPO_ROOT / "tasks_v03" / "v03_ft06_compound_cascade" / "public_workspace"
    ws1 = tmp_path / "run1"
    ws2 = tmp_path / "run2"
    shutil.copytree(src_pub, ws1)
    shutil.copytree(src_pub, ws2)

    s1 = zoo.SimulatedAnnealingBaseline(seed=1234, time_budget_s=0.2)
    s2 = zoo.SimulatedAnnealingBaseline(seed=1234, time_budget_s=0.2)
    r1 = s1.solve(ws1)
    r2 = s2.solve(ws2)
    assert r1["public_objective"] == r2["public_objective"]
    assert r1["elapsed_ms"] < 1500.0
    assert (ws1 / "revised_schedule.csv").read_text(encoding="utf-8") == (ws2 / "revised_schedule.csv").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Difficulty profiler tests
# ---------------------------------------------------------------------------


def test_difficulty_profiler_metrics_and_reports(tmp_path: Path) -> None:
    rep = profiler.run_profiler(output_dir=tmp_path)
    assert rep["summary"]["total_tasks"] == 31
    assert rep["summary"]["suites"]["tasks"] == 7
    assert rep["summary"]["suites"]["tasks_v03"] == 24
    assert rep["summary"]["fjsp_count"] == 2
    assert rep["summary"]["clean_control_count"] == 6

    by_id = {r["task_id"]: r for r in rep["tasks"]}
    assert by_id["v03_mk01_machine_breakdown"]["is_fjsp"] is True
    assert by_id["ft06_breakdown"]["is_fjsp"] is False
    assert by_id["v03_ft06_clean_no_conflict"]["is_clean_control"] is True
    assert by_id["v03_orb01_compound_cascade"]["difficulty_score"] > by_id["ft06_clean_control"]["difficulty_score"]

    valid_tiers = {"Easy", "Medium", "Hard", "Extreme"}
    for r in rep["tasks"]:
        assert 0.0 <= r["frozen_prefix_ratio"] <= 1.0
        assert 0.0 <= r["slot_cliff_density"] <= 1.0
        assert r["difficulty_tier"] in valid_tiers

    assert (tmp_path / "task_difficulty_report.json").is_file()
    assert (tmp_path / "task_difficulty_report.md").stat().st_size > 500
    # Check committed output artifacts under analysis/outputs/
    assert (OUTPUT_DIR / "task_difficulty_report.json").is_file()
    assert (OUTPUT_DIR / "task_difficulty_report.md").stat().st_size > 500


# ---------------------------------------------------------------------------
# 3. Clean-room 3-gate audit tests (including positive-control failure catches)
# ---------------------------------------------------------------------------


def test_cleanroom_audit_passes_real_suites(tmp_path: Path) -> None:
    rep = audit.run_audit(output_dir=tmp_path, reset_cycles=3)
    assert rep["gate1"]["passed"] is True
    assert rep["gate1"]["total_hard_leaks"] == 0
    assert rep["gate1"]["tasks_checked"] == 31

    assert rep["gate2"]["passed"] is True
    assert rep["gate2"]["tasks_passed"] == 31

    assert rep["gate3"]["passed"] is True
    assert rep["gate3"]["v03_task_count"] == 24
    assert rep["gate3"]["unique_factory_count"] == 10
    assert rep["gate3"]["split_verification"]["passed"] is True
    assert (tmp_path / "cleanroom_audit_report.md").stat().st_size > 500
    assert (OUTPUT_DIR / "cleanroom_audit_report.md").stat().st_size > 500


def test_gate1_catches_injected_leak(tmp_path: Path) -> None:
    src = REPO_ROOT / "tasks" / "ft06_breakdown"
    dst = tmp_path / "ft06_leaked"
    shutil.copytree(src, dst)
    (dst / "public_workspace" / "disruption_notice.md").write_text(
        "# Leak\nSee private_eval/reference_solution.json optimal_objective = 29\n",
        encoding="utf-8",
    )
    res = audit.scan_task_leakage("tmp", dst)
    assert res["passed"] is False
    assert any("private_eval" in x for x in res["hard_leaks"])
    assert any("optimal_objective" in x for x in res["hard_leaks"])


def test_gate3_catches_factory_and_sha_leak() -> None:
    sha_map = {"f1": "aaa", "f2": "bbb", "f3": "aaa"}
    bad_fac = audit.verify_split_disjointness({"train": ["f1"], "test": ["f1", "f2"]}, sha_map)
    assert bad_fac["passed"] is False
    assert any("factory_leak" in e for e in bad_fac["errors"])

    bad_sha = audit.verify_split_disjointness({"train": ["f1"], "test": ["f3"]}, sha_map)
    assert bad_sha["passed"] is False
    assert any("sha256_leak" in e for e in bad_sha["errors"])


# ---------------------------------------------------------------------------
# 4. Pre-generated heuristic zoo leaderboard consistency check
# ---------------------------------------------------------------------------


def test_heuristic_zoo_leaderboard_outputs() -> None:
    lb_json = OUTPUT_DIR / "heuristic_zoo_leaderboard.json"
    lb_md = OUTPUT_DIR / "heuristic_zoo_leaderboard.md"
    assert lb_json.is_file() and lb_md.stat().st_size > 500

    lb = json.loads(lb_json.read_text(encoding="utf-8"))
    assert lb["num_tasks"] == 31
    assert lb["num_solvers"] == 4
    ids = {r["solver_id"] for r in lb["rankings"]}
    assert ids == {
        "RightShiftBaseline",
        "EDDDispatchBaseline",
        "SPTBottleneckBaseline",
        "SimulatedAnnealingBaseline",
    }
    for r in lb["rankings"]:
        assert r["num_tasks"] == 31
        assert r["frozen_violation_rate"] == 0.0
        assert r["clean_control_false_alarm_rate"] == 0.0
        assert r["feasible_rate"] == 1.0
        assert r["pass_count"] + r["partial_count"] + r["fail_count"] == 31
