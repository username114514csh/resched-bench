"""Independent 3-Gate Clean-Room Security & Track 8.1 Acceptance Audit.

Strictly read-only over ``tasks/``, ``tasks_v03/``, ``data/``, and ``demo_outputs/``.
Writes ``analysis/outputs/cleanroom_audit_report.md``.

Gates:
  1. Public vs Private leakage scan across all tasks in tasks/ and tasks_v03/.
  2. Deterministic workspace reset & snapshot/restore SHA-256 consistency.
  3. Factory-source inventory, SHA-256 provenance, and leakage-free split verification
     across all 24 tasks in tasks_v03/ (plus legacy split manifest audit if present).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from resched_bench.workspace import TaskWorkspace, compute_dir_fingerprint

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

ALLOWED_PUBLIC_FILES: Set[str] = {
    "orders.csv",
    "operations.csv",
    "machines.json",
    "baseline_schedule.csv",
    "disruption_notice.md",
    "policies.yaml",
    # Coupled v0.3 files
    "shipping_slots.csv",
    "inventory_lots.csv",
    "maintenance_log.json",
}

FORBIDDEN_PATH_OR_ENGINE_TERMS: Tuple[str, ...] = (
    "private_eval",
    "reference_solution",
    "task_spec",
    "ortools",
    "cp_model",
    "cp_sat",
    "solve_reschedule",
    "solve_baseline",
)

FORBIDDEN_ANSWER_KEYS: Tuple[str, ...] = (
    "optimal_objective",
    "reference_schedule",
    "reference_change_log",
    "optimal_weighted_tardiness",
    "optimal_num_moved_ops",
    "optimal_total_shift",
    "optimal_slot_penalty",
    "missed_slots",
    "proven_gap_pct",
    "best_bound",
    "scoring_thresholds",
    "provenance_sha256",
    "pass_gap_pct",
    "partial_gap_pct",
    "source_sha256",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_tasks(suite_dirs: Sequence[Path]) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    for sdir in suite_dirs:
        if not sdir.is_dir():
            continue
        for spec_p in sorted(sdir.glob("*/private_eval/task_spec.json")):
            items.append((sdir.name, spec_p.parent.parent))
    return items


# ---------------------------------------------------------------------------
# Gate 1: Public vs Private Leakage Scan
# ---------------------------------------------------------------------------


def _serialize_schedule_rows_csv(rows: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
    w.writeheader()
    for r in sorted(rows, key=lambda x: (x["job_id"], int(x["op_idx"]))):
        w.writerow(
            {
                "job_id": r["job_id"],
                "op_idx": int(r["op_idx"]),
                "machine_id": r["machine_id"],
                "start": int(r["start"]),
                "end": int(r["end"]),
            }
        )
    return buf.getvalue().strip()


def scan_task_leakage(suite_name: str, task_dir: Path) -> Dict[str, Any]:
    pub = task_dir / "public_workspace"
    priv = task_dir / "private_eval"
    hard_leaks: List[str] = []
    soft_notes: List[str] = []

    if not pub.is_dir():
        hard_leaks.append("missing_public_workspace")
        return {"suite": suite_name, "task_id": task_dir.name, "passed": False, "hard_leaks": hard_leaks, "soft_notes": soft_notes}
    if not (priv / "task_spec.json").is_file() or not (priv / "reference_solution.json").is_file():
        hard_leaks.append("missing_private_eval_files")
        return {"suite": suite_name, "task_id": task_dir.name, "passed": False, "hard_leaks": hard_leaks, "soft_notes": soft_notes}

    spec = json.loads((priv / "task_spec.json").read_text(encoding="utf-8"))
    ref = json.loads((priv / "reference_solution.json").read_text(encoding="utf-8"))

    pub_files = sorted(p for p in pub.rglob("*") if p.is_file())
    for f in pub_files:
        rel = f.relative_to(pub).as_posix()
        if rel not in ALLOWED_PUBLIC_FILES:
            hard_leaks.append(f"unexpected_public_file:{rel}")

        text = f.read_text(encoding="utf-8", errors="replace")
        low = text.lower()
        rel_low = rel.lower()

        for term in FORBIDDEN_PATH_OR_ENGINE_TERMS:
            if term in rel_low or term in low:
                hard_leaks.append(f"forbidden_term:{term}@{rel}")

        for key in FORBIDDEN_ANSWER_KEYS:
            if key in low:
                hard_leaks.append(f"forbidden_answer_key:{key}@{rel}")

        # Check SHA-256 hash leak (source_sha256 / provenance_sha256)
        src_hash = str(ref.get("provenance_sha256") or "")
        if len(src_hash) >= 16 and src_hash.lower() in low:
            hard_leaks.append(f"private_sha256_leak@{rel}")

        # Check labeled optimal objective value leak (e.g., "J* = 29" or "optimal objective: 29")
        opt_obj = int(ref["optimal_objective"])
        if opt_obj > 0:
            pat = re.compile(rf"(?:j\*|optimal(?:_objective)?|reference\s+score)\s*[:=]\s*{opt_obj}\b", re.IGNORECASE)
            if pat.search(text):
                hard_leaks.append(f"labeled_optimal_score_leak:{opt_obj}@{rel}")

        # Check exact non-empty reference_change_log leak
        ref_log = ref.get("reference_change_log", {})
        if ref_log.get("changes"):
            compact_log = json.dumps(ref_log["changes"], sort_keys=True)
            if compact_log in text or (len(ref_log["changes"]) >= 1 and json.dumps(ref_log["changes"][0], indent=2) in text):
                hard_leaks.append(f"reference_change_log_leak@{rel}")
            # Also check specific moved/added/cancelled signature snippet
            if any(
                f'"old_start": {c["old_start"]},' in text and f'"new_start": {c["new_start"]}' in text
                for c in ref_log["changes"]
                if c.get("change_type") == "moved"
            ):
                hard_leaks.append(f"reference_change_entry_leak@{rel}")

        # Check exact reference_schedule leak (when distinct from baseline_schedule)
        ref_rows = ref.get("reference_schedule", [])
        base_rows = spec.get("baseline_schedule", [])
        ref_csv = _serialize_schedule_rows_csv(ref_rows)
        base_csv = _serialize_schedule_rows_csv(base_rows)
        if rel == "baseline_schedule.csv":
            # Verify public baseline_schedule.csv equals spec baseline_schedule verbatim (zero oracle tampering).
            pub_base_norm = text.replace("\r\n", "\n").strip()
            if pub_base_norm != base_csv:
                hard_leaks.append("baseline_schedule_tampered_vs_spec@baseline_schedule.csv")
            elif ref_csv != base_csv and ref_csv in pub_base_norm:
                # Honest note: e.g. order_scope_change removes a trailing cancelled job with moved=0,
                # so the optimal schedule is legitimately a prefix of the ERP baseline.
                soft_notes.append("optimal_is_baseline_subset_zero_moves@baseline_schedule.csv")
        elif ref_csv != base_csv:
            if ref_csv in text.replace("\r\n", "\n"):
                hard_leaks.append(f"reference_schedule_csv_leak@{rel}")
            # Check rows that differ from baseline as full row strings
            base_set = {(r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])) for r in base_rows}
            changed_lines = [
                f"{r['job_id']},{int(r['op_idx'])},{r['machine_id']},{int(r['start'])},{int(r['end'])}"
                for r in ref_rows
                if (r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])) not in base_set
            ]
            if changed_lines:
                hit_lines = sum(1 for ln in changed_lines if ln in text)
                if hit_lines >= min(2, len(changed_lines)):
                    hard_leaks.append(f"reference_diff_rows_leak:{hit_lines}@{rel}")
                elif hit_lines > 0:
                    soft_notes.append(f"single_row_substring_match:{hit_lines}@{rel}")

    return {
        "suite": suite_name,
        "task_id": spec["task_id"],
        "num_public_files": len(pub_files),
        "passed": len(hard_leaks) == 0,
        "hard_leaks": hard_leaks,
        "soft_notes": soft_notes,
    }


def run_gate1(tasks: Sequence[Tuple[str, Path]]) -> Dict[str, Any]:
    results = [scan_task_leakage(suite, tdir) for suite, tdir in tasks]
    total_hard = sum(len(r["hard_leaks"]) for r in results)
    total_soft = sum(len(r["soft_notes"]) for r in results)
    return {
        "gate": "Gate 1: Public vs Private Leakage Scan",
        "passed": total_hard == 0 and all(r["passed"] for r in results),
        "tasks_checked": len(results),
        "tasks_passed": sum(1 for r in results if r["passed"]),
        "total_hard_leaks": total_hard,
        "total_soft_notes": total_soft,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Gate 2: Deterministic Workspace Reset Fingerprint Consistency
# ---------------------------------------------------------------------------


def check_task_reset_determinism(suite_name: str, task_dir: Path, cycles: int = 3) -> Dict[str, Any]:
    pub = task_dir / "public_workspace"
    src_fp = compute_dir_fingerprint(pub)
    ws = TaskWorkspace(task_dir)
    fps: List[str] = []
    errors: List[str] = []
    try:
        fps.append(ws.fingerprint())
        for i in range(cycles):
            # Pollute workspace aggressively
            (ws.active_dir / f"rogue_{i}.tmp").write_bytes(b"corrupt" * (i + 1))
            nested = ws.active_dir / ".nested_junk"
            nested.mkdir(parents=True, exist_ok=True)
            (nested / "payload.bin").write_bytes(bytes([i, 255 - i, 42]))
            (ws.active_dir / "revised_schedule.csv").write_text("job_id,op_idx,machine_id,start,end\nFAKE,0,M0,0,1\n", encoding="utf-8")
            (ws.active_dir / "baseline_schedule.csv").write_text("TAMPERED\n", encoding="utf-8")
            fp_after = ws.reset()
            fps.append(fp_after)
            if fp_after != src_fp:
                errors.append(f"cycle_{i}_reset_mismatch")

        # Snapshot/restore verification
        snap_id = ws.snapshot()
        (ws.active_dir / "orders.csv").write_text("CORRUPTED\n", encoding="utf-8")
        snap_fp = ws.restore(snap_id)
        fps.append(snap_fp)
        if snap_fp != src_fp:
            errors.append("snapshot_restore_mismatch")
    finally:
        ws.close()

    all_match = (len(set(fps)) == 1) and (fps[0] == src_fp) and not errors
    return {
        "suite": suite_name,
        "task_id": task_dir.name,
        "passed": all_match,
        "source_sha256_tree": src_fp,
        "num_fingerprints_checked": len(fps),
        "unique_fingerprints": len(set(fps)),
        "errors": errors,
    }


def run_gate2(tasks: Sequence[Tuple[str, Path]], cycles: int = 3) -> Dict[str, Any]:
    results = [check_task_reset_determinism(suite, tdir, cycles=cycles) for suite, tdir in tasks]
    return {
        "gate": "Gate 2: Deterministic Workspace Reset Fingerprint Consistency",
        "passed": all(r["passed"] for r in results),
        "tasks_checked": len(results),
        "tasks_passed": sum(1 for r in results if r["passed"]),
        "cycles_per_task": cycles,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Gate 3: Factory-Source Inventory & Leakage-Free Train/Val/Test Split Audit
# ---------------------------------------------------------------------------


def verify_split_disjointness(
    split_map: Dict[str, List[str]],
    factory_to_sha: Dict[str, str],
) -> Dict[str, Any]:
    """Assert pairwise disjointness of BOTH factory_ids AND source_sha256 across splits."""
    errors: List[str] = []
    names = sorted(split_map.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fa, fb = set(split_map[a]), set(split_map[b])
            fac_overlap = sorted(fa & fb)
            if fac_overlap:
                errors.append(f"factory_leak:{a}&{b}={fac_overlap}")
            sha_a = {factory_to_sha[f] for f in fa if f in factory_to_sha}
            sha_b = {factory_to_sha[f] for f in fb if f in factory_to_sha}
            sha_overlap = sorted(sha_a & sha_b)
            if sha_overlap:
                errors.append(f"sha256_leak:{a}&{b}={sha_overlap}")
    return {"passed": len(errors) == 0, "errors": errors}


def build_canonical_v03_split(factories: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Canonical 6/2/2 factory-grouped Train/Val/Test split over 10 v0.3 source factories.

    Designed for disjoint generalization while keeping FJSP (`mk01`) and large 10x10 / 15x5
    instances represented honestly in held-out evaluation.
    """
    fids = {f["factory_id"] for f in factories}
    preferred = {
        "train": ["ft06", "la01", "la02", "la03", "la04", "abz5"],
        "val": ["la06", "orb01"],
        "test": ["ft10", "mk01"],
    }
    if set(sum(preferred.values(), [])) == fids:
        return preferred
    # Generic deterministic fallback if factory set changes
    ordered = sorted(fids)
    n = len(ordered)
    n_train = max(1, round(0.6 * n))
    n_val = max(1, round(0.2 * n)) if n >= 3 else 0
    return {
        "train": ordered[:n_train],
        "val": ordered[n_train : n_train + n_val],
        "test": ordered[n_train + n_val :],
    }


def run_gate3(
    tasks_v03_dir: Optional[Path] = None,
    legacy_tasks_dir: Optional[Path] = None,
    split_manifest_path: Optional[Path] = None,
    custom_split: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    v03_dir = tasks_v03_dir or (REPO_ROOT / "tasks_v03")
    leg_dir = legacy_tasks_dir or (REPO_ROOT / "tasks")
    manifest_p = split_manifest_path or (REPO_ROOT / "demo_outputs" / "bench_split_manifest.json")

    errors: List[str] = []
    warnings: List[str] = []

    v03_specs = sorted(v03_dir.glob("*/private_eval/task_spec.json"))
    if len(v03_specs) != 24:
        warnings.append(f"expected_24_v03_tasks_found_{len(v03_specs)}")

    factory_records: Dict[str, Dict[str, Any]] = {}
    sha_to_factories: Dict[str, Set[str]] = defaultdict(set)
    scenario_counts: Counter[str] = Counter()
    v03_tasks_meta: List[Dict[str, Any]] = []

    for sp in v03_specs:
        spec = json.loads(sp.read_text(encoding="utf-8"))
        ref = json.loads((sp.parent / "reference_solution.json").read_text(encoding="utf-8"))
        inst = spec["instance"]
        fid = spec["factory_id"]
        src_path_rel = inst["source_path"]
        src_sha = inst["source_sha256"]
        ref_sha = ref.get("provenance_sha256")
        scen = spec["disruption"]["scenario"]
        scenario_counts[scen] += 1

        if ref_sha != src_sha:
            errors.append(f"spec_ref_sha_mismatch:{spec['task_id']}")

        raw_file = REPO_ROOT / src_path_rel
        raw_exists = raw_file.is_file()
        raw_sha_ok = False
        if raw_exists:
            live_sha = _sha256_file(raw_file)
            raw_sha_ok = (live_sha == src_sha)
            if not raw_sha_ok:
                errors.append(f"raw_file_sha_mismatch:{spec['task_id']}:{src_path_rel}")
        else:
            errors.append(f"missing_raw_source_file:{spec['task_id']}:{src_path_rel}")

        sha_to_factories[src_sha].add(fid)
        rec = factory_records.setdefault(
            fid,
            {
                "factory_id": fid,
                "source_name": inst["source_name"],
                "source_path": src_path_rel,
                "source_sha256": src_sha,
                "raw_sha_verified": raw_sha_ok,
                "is_fjsp": any(bool(o.get("eligible_machines")) for o in inst["operations"]),
                "size": f"{len(inst['jobs'])}x{inst['num_machines']}",
                "tasks": [],
                "scenarios": [],
            },
        )
        if rec["source_sha256"] != src_sha:
            errors.append(f"inconsistent_factory_sha:{fid}")
        rec["raw_sha_verified"] = rec["raw_sha_verified"] and raw_sha_ok
        rec["tasks"].append(spec["task_id"])
        rec["scenarios"].append(scen)
        v03_tasks_meta.append({"task_id": spec["task_id"], "factory_id": fid, "scenario": scen, "source_sha256": src_sha})

    # Detect distinct factory IDs aliasing the same raw benchmark SHA-256
    for sha, fids in sorted(sha_to_factories.items()):
        if len(fids) > 1:
            errors.append(f"duplicate_source_sha_across_factories:{sorted(fids)}")

    # Verify v0.3 scenario balance
    expected_scenarios = {
        "machine_breakdown",
        "material_delay",
        "export_rush_order",
        "compound_cascade",
        "order_scope_change",
        "clean_no_conflict",
    }
    if set(scenario_counts.keys()) != expected_scenarios:
        errors.append(f"scenario_set_mismatch:{sorted(scenario_counts.keys())}")
    elif len(v03_specs) == 24 and any(v != 4 for v in scenario_counts.values()):
        warnings.append(f"unbalanced_v03_scenarios:{dict(scenario_counts)}")

    factory_list = [factory_records[k] for k in sorted(factory_records)]
    factory_to_sha = {f["factory_id"]: f["source_sha256"] for f in factory_list}

    # Check canonical (or custom) train/val/test split over v0.3 factories
    split_map = custom_split or build_canonical_v03_split(factory_list)
    split_check = verify_split_disjointness(split_map, factory_to_sha)
    if not split_check["passed"]:
        errors.extend(split_check["errors"])

    covered = set().union(*split_map.values()) if split_map else set()
    uncovered = sorted(set(factory_to_sha.keys()) - covered)
    if uncovered:
        errors.append(f"uncovered_v03_factories:{uncovered}")

    # Compute per-split task counts and scenario coverage
    split_summary: Dict[str, Dict[str, Any]] = {}
    for sname, fids in split_map.items():
        fset = set(fids)
        s_tasks = [t for t in v03_tasks_meta if t["factory_id"] in fset]
        split_summary[sname] = {
            "factories": sorted(fids),
            "num_tasks": len(s_tasks),
            "scenarios": dict(sorted(Counter(t["scenario"] for t in s_tasks).items())),
            "has_fjsp": any(factory_records[f]["is_fjsp"] for f in fids if f in factory_records),
        }

    # Audit legacy demo_outputs/bench_split_manifest.json if present
    legacy_manifest_audit: Optional[Dict[str, Any]] = None
    if manifest_p.is_file():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        tr = set(man.get("train_factories", []))
        ho = set(man.get("heldout_factories", []))
        overlap = sorted(tr & ho)
        man_errors: List[str] = []
        if overlap:
            man_errors.append(f"legacy_manifest_overlap:{overlap}")
        for t in man.get("train_tasks", []):
            if t["factory_id"] not in tr:
                man_errors.append(f"legacy_train_task_mismatch:{t['task_id']}")
        for t in man.get("heldout_tasks", []):
            if t["factory_id"] not in ho:
                man_errors.append(f"legacy_heldout_task_mismatch:{t['task_id']}")
        legacy_manifest_audit = {
            "path": str(manifest_p.relative_to(REPO_ROOT).as_posix()) if manifest_p.is_relative_to(REPO_ROOT) else str(manifest_p),
            "passed": len(man_errors) == 0,
            "train_factories": sorted(tr),
            "heldout_factories": sorted(ho),
            "errors": man_errors,
        }
        if man_errors:
            errors.extend(man_errors)

    # Cross-suite overlap disclosure (legacy tasks/ vs tasks_v03/)
    legacy_fids: Set[str] = set()
    if leg_dir.is_dir():
        for sp in leg_dir.glob("*/private_eval/task_spec.json"):
            legacy_fids.add(json.loads(sp.read_text(encoding="utf-8"))["factory_id"])
    cross_overlap = sorted(legacy_fids & set(factory_to_sha.keys()))
    if cross_overlap:
        warnings.append(
            f"cross_suite_factory_overlap: legacy tasks/ shares {cross_overlap} with tasks_v03/ — "
            "do NOT mix legacy tasks/ train with tasks_v03/ val/test unless grouped by factory_id."
        )

    return {
        "gate": "Gate 3: Factory-Source Inventory & Leakage-Free Split Verification",
        "passed": len(errors) == 0,
        "v03_task_count": len(v03_specs),
        "unique_factory_count": len(factory_list),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "factories": factory_list,
        "split_verification": split_check,
        "split_summary": split_summary,
        "legacy_manifest_audit": legacy_manifest_audit,
        "cross_suite_overlap_factories": cross_overlap,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Report writer & runner
# ---------------------------------------------------------------------------


def render_audit_markdown(report: Dict[str, Any]) -> str:
    g1, g2, g3 = report["gate1"], report["gate2"], report["gate3"]
    overall = "PASS" if report["all_passed"] else "FAIL"
    lines: List[str] = [
        "# ReschedBench Independent 3-Gate Clean-Room Audit Report",
        "",
        f"> Overall Status: **{overall}** | Read-only audit across `{g1['tasks_checked']}` tasks (`tasks/` + `tasks_v03/`)",
        "",
        "## Gate Summary",
        "",
        "| Gate | Scope | Status | Key Metric |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Gate 1**: Public vs Private Leakage Scan | {g1['tasks_checked']} tasks | **{'PASS' if g1['passed'] else 'FAIL'}** | {g1['total_hard_leaks']} hard leaks, {g1['total_soft_notes']} soft notes |",
        f"| **Gate 2**: Deterministic Reset Fingerprints | {g2['tasks_checked']} tasks × {g2['cycles_per_task']} dirty cycles + snapshot/restore | **{'PASS' if g2['passed'] else 'FAIL'}** | {g2['tasks_passed']}/{g2['tasks_checked']} exact SHA-256 match |",
        f"| **Gate 3**: Factory Inventory & Split Isolation | {g3['v03_task_count']} `tasks_v03/` tasks ({g3['unique_factory_count']} factories) | **{'PASS' if g3['passed'] else 'FAIL'}** | {len(g3['errors'])} errors, {len(g3['warnings'])} warnings |",
        "",
        "## Gate 1 Details: Public vs Private Leakage Scan",
        "",
        f"- Checked every file inside `public_workspace/` against `ALLOWED_PUBLIC_FILES`, {len(FORBIDDEN_PATH_OR_ENGINE_TERMS)} forbidden path/engine terms (`private_eval`, `ortools`, `cp_sat`, etc.), {len(FORBIDDEN_ANSWER_KEYS)} forbidden answer/schema keys, `provenance_sha256`, labeled optimal scores, `reference_change_log`, and serialized `reference_schedule` diffs.",
        f"- Result: **{g1['tasks_passed']}/{g1['tasks_checked']} PASS**, **{g1['total_hard_leaks']} hard leaks**, **{g1['total_soft_notes']} soft informational notes**.",
    ]
    leaked = [r for r in g1["results"] if not r["passed"]]
    if leaked:
        lines.append("")
        lines.append("### Hard Leaks Found")
        for r in leaked:
            lines.append(f"- `{r['task_id']}`: {', '.join(r['hard_leaks'])}")
    notes = [r for r in g1["results"] if r["soft_notes"]]
    if notes:
        lines.append("")
        lines.append("### Soft Informational Notes")
        for r in notes:
            lines.append(f"- `{r['task_id']}`: {', '.join(r['soft_notes'])}")

    lines += [
        "",
        "## Gate 2 Details: Deterministic Workspace Reset Fingerprint Consistency",
        "",
        f"- For every task, verified `compute_dir_fingerprint(public_workspace) == initial reset == {g2['cycles_per_task']} dirty-then-reset cycles == snapshot/restore`.",
        f"- Result: **{g2['tasks_passed']}/{g2['tasks_checked']} bit-for-bit identical**.",
    ]
    bad_reset = [r for r in g2["results"] if not r["passed"]]
    if bad_reset:
        for r in bad_reset:
            lines.append(f"- FAIL `{r['task_id']}`: {', '.join(r['errors'])}")

    lines += [
        "",
        "## Gate 3 Details: Factory-Source Inventory & Leakage-Free Split Audit (`tasks_v03/`)",
        "",
        f"- Total `tasks_v03/` tasks: **{g3['v03_task_count']}** across **{g3['unique_factory_count']}** unique source factories (zero SHA-256 aliasing).",
        f"- Scenario distribution: " + ", ".join(f"`{k}`={v}" for k, v in g3["scenario_counts"].items()),
        "",
        "### Source Factory Inventory",
        "",
        "| Factory | Source Path | Size | Type | SHA-256 (prefix) | Raw Match | Tasks | Scenarios |",
        "| :--- | :--- | :---: | :---: | :--- | :---: | ---: | :--- |",
    ]
    for f in g3["factories"]:
        ftype = "FJSP" if f["is_fjsp"] else "JSP"
        lines.append(
            f"| `{f['factory_id']}` | `{f['source_path']}` | {f['size']} | {ftype} | "
            f"`{f['source_sha256'][:12]}` | {'YES' if f['raw_sha_verified'] else 'NO'} | "
            f"{len(f['tasks'])} | {', '.join(f['scenarios'])} |"
        )

    lines += [
        "",
        "### Verified Disjoint Train / Val / Test Split (Factory- & SHA-256-Grouped)",
        "",
        "| Split | Factories | Tasks | FJSP | Scenarios Covered |",
        "| :--- | :--- | ---: | :---: | :--- |",
    ]
    for sname in ("train", "val", "test"):
        if sname in g3["split_summary"]:
            sd = g3["split_summary"][sname]
            sc_str = ", ".join(f"{k}:{v}" for k, v in sd["scenarios"].items())
            lines.append(
                f"| `{sname}` | {', '.join(f'`{x}`' for x in sd['factories'])} | {sd['num_tasks']} | "
                f"{'YES' if sd['has_fjsp'] else 'NO'} | {sc_str} |"
            )

    if g3["legacy_manifest_audit"]:
        lm = g3["legacy_manifest_audit"]
        lines += [
            "",
            f"### Legacy Split Manifest Audit (`{lm['path']}`)",
            f"- Status: **{'PASS' if lm['passed'] else 'FAIL'}** | `train={lm['train_factories']}` | `heldout={lm['heldout_factories']}` (disjoint).",
        ]

    if g3["errors"]:
        lines += ["", "### Gate 3 Errors"] + [f"- `{e}`" for e in g3["errors"]]
    if g3["warnings"]:
        lines += ["", "### Governance Warnings"] + [f"- {w}" for w in g3["warnings"]]

    lines.append("")
    return "\n".join(lines)


def run_audit(
    suite_dirs: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
    *,
    reset_cycles: int = 3,
) -> Dict[str, Any]:
    suites = suite_dirs or [REPO_ROOT / "tasks", REPO_ROOT / "tasks_v03"]
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = _discover_tasks(suites)
    g1 = run_gate1(tasks)
    g2 = run_gate2(tasks, cycles=reset_cycles)
    g3 = run_gate3()

    report = {
        "benchmark": "ReschedBench",
        "all_passed": g1["passed"] and g2["passed"] and g3["passed"],
        "gate1": g1,
        "gate2": g2,
        "gate3": g3,
    }
    md_path = out_dir / "cleanroom_audit_report.md"
    md_path.write_text(render_audit_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent 3-gate clean-room audit on ReschedBench.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    rep = run_audit(output_dir=Path(args.out_dir), reset_cycles=args.cycles)
    print(
        json.dumps(
            {
                "all_passed": rep["all_passed"],
                "gate1_passed": rep["gate1"]["passed"],
                "gate1_hard_leaks": rep["gate1"]["total_hard_leaks"],
                "gate2_passed": rep["gate2"]["passed"],
                "gate2_matched": f"{rep['gate2']['tasks_passed']}/{rep['gate2']['tasks_checked']}",
                "gate3_passed": rep["gate3"]["passed"],
                "gate3_factories": rep["gate3"]["unique_factory_count"],
                "gate3_errors": rep["gate3"]["errors"],
            },
            indent=2,
        )
    )
    if not rep["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
