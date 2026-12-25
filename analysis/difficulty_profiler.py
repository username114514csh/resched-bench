"""Structural difficulty profiler for ReschedBench (tasks/ and tasks_v03/).

Strictly read-only over task suites; writes quantitative JSON and Markdown reports
to ``analysis/outputs/task_difficulty_report.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

DIFFICULTY_FORMULA_NOTE = (
    "difficulty_score = scale(0..25) + flexibility(0..12) + coupling(0..18) "
    "+ disruption_complexity(0..25) + tightness_and_churn(0..20); "
    "Tiers: Easy < 30, Medium [30, 48), Hard [48, 66), Extreme >= 66."
)


def _tier_for_score(score: float) -> str:
    if score < 30.0:
        return "Easy"
    if score < 48.0:
        return "Medium"
    if score < 66.0:
        return "Hard"
    return "Extreme"


def _discover_tasks(suite_dirs: List[Path]) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    for sdir in suite_dirs:
        if not sdir.is_dir():
            continue
        suite_name = sdir.name
        for spec_path in sorted(sdir.glob("*/private_eval/task_spec.json")):
            task_dir = spec_path.parent.parent
            found.append((suite_name, task_dir))
    return found


def profile_task(suite_name: str, task_dir: Path) -> Dict[str, Any]:
    priv = task_dir / "private_eval"
    spec = json.loads((priv / "task_spec.json").read_text(encoding="utf-8"))
    ref = json.loads((priv / "reference_solution.json").read_text(encoding="utf-8"))

    inst = spec["instance"]
    dis = spec["disruption"]
    base_rows = spec["baseline_schedule"]
    ref_rows = ref["reference_schedule"]

    base_map: Dict[Tuple[str, int], Dict[str, Any]] = {
        (r["job_id"], int(r["op_idx"])): r for r in base_rows
    }
    ref_map: Dict[Tuple[str, int], Dict[str, Any]] = {
        (r["job_id"], int(r["op_idx"])): r for r in ref_rows
    }

    jobs = inst["jobs"]
    ops = inst["operations"]
    num_machines = int(inst["num_machines"])
    num_jobs_base = len(jobs)
    num_ops_base = len(ops)

    cancelled_jobs = set(dis.get("cancelled_job_ids", []))
    cancelled_ops = {(str(j), int(i)) for j, i in dis.get("cancelled_operations", [])}
    added_job = dis.get("added_job")
    added_ops = dis.get("added_operations", [])

    num_jobs_eff = num_jobs_base - len(cancelled_jobs) + (1 if added_job else 0)
    num_ops_eff = num_ops_base - len(cancelled_ops) + len(added_ops)

    # FJSP flexibility metrics
    flex_counts = [
        len(o["eligible_machines"])
        for o in ops
        if o.get("eligible_machines") and len(o["eligible_machines"]) > 1
    ]
    is_fjsp = any(bool(o.get("eligible_machines")) for o in ops)
    flex_op_ratio = len(flex_counts) / max(1, num_ops_base)
    avg_eligible = (
        sum(len(o["eligible_machines"]) for o in ops if o.get("eligible_machines")) / max(1, sum(1 for o in ops if o.get("eligible_machines")))
        if is_fjsp
        else 1.0
    )

    # Frozen prefix metrics
    t_disrupt = int(dis["t_disrupt"])
    makespan = int(spec.get("baseline_makespan") or max((int(r["end"]) for r in base_rows), default=1))
    frozen_ops = sum(1 for r in base_rows if int(r["start"]) < t_disrupt)
    unfrozen_ops = len(base_rows) - frozen_ops
    frozen_prefix_ratio = frozen_ops / max(1, len(base_rows))
    frozen_time_ratio = t_disrupt / max(1, makespan)

    # Coupled v0.3 layer inventory
    slots = inst.get("shipping_slots", [])
    lots = inst.get("inventory_lots", [])
    maint_log = inst.get("maintenance_log", [])
    revised_cutoffs = {k: int(v) for k, v in dis.get("revised_slot_cutoffs", {}).items()}
    tightened_dues = {k: int(v) for k, v in dis.get("tightened_due_dates", {}).items()}
    coupled_v03 = bool(spec.get("schema_version") == "0.3" or slots or lots or maint_log)

    # Binding windows & material release conflicts against baseline
    binding_windows: List[Tuple[str, int, int]] = []
    if dis.get("machine_id") and dis.get("t_down_start") is not None and dis.get("t_down_end") is not None:
        binding_windows.append((dis["machine_id"], int(dis["t_down_start"]), int(dis["t_down_end"])))
    for m in maint_log:
        if m.get("status") == "CONFIRMED":
            w = (m["machine_id"], int(m["window_start"]), int(m["window_end"]))
            if w not in binding_windows:
                binding_windows.append(w)

    downtime_conflicts = 0
    for r in base_rows:
        s, e, mid = int(r["start"]), int(r["end"]), r["machine_id"]
        if any(wm == mid and s < we and e > ws for wm, ws, we in binding_windows):
            downtime_conflicts += 1

    decoy_maint_count = sum(1 for m in maint_log if m.get("status") != "CONFIRMED")
    delayed_lot_traps = 0
    mat_conflicts = 0
    eff_etas: Dict[Tuple[str, int], int] = {}
    for lot in lots:
        key = (lot["job_id"], int(lot["op_idx"]))
        eta = int(lot["eta_time"])
        eff_etas[key] = max(eff_etas.get(key, 0), eta)
        if lot.get("status") == "DELAYED" and key in base_map and int(base_map[key]["start"]) >= eta:
            delayed_lot_traps += 1
    if dis.get("affected_job_id") is not None and dis.get("new_release_time") is not None:
        eff_etas[(dis["affected_job_id"], int(dis.get("affected_op_idx") or 0))] = int(dis["new_release_time"])
    for key, eta in eff_etas.items():
        if key in base_map and int(base_map[key]["start"]) < eta:
            mat_conflicts += 1

    # Baseline completion per job
    base_comp: Dict[str, int] = {}
    for r in base_rows:
        jid = r["job_id"]
        base_comp[jid] = max(base_comp.get(jid, 0), int(r["end"]))

    # Shipping cut-off slack & cliff density
    cliff_thresh = max(2, int(round(0.05 * makespan)))
    slot_map = {
        s["slot_id"]: {
            "cutoff_time": revised_cutoffs.get(s["slot_id"], int(s["cutoff_time"])),
            "missed_cutoff_penalty": int(s["missed_cutoff_penalty"]),
        }
        for s in slots
    }
    slot_slacks: List[int] = []
    cliff_jobs = 0
    missed_base_slots = 0
    total_slot_penalty_exposure = 0
    slotted_active_jobs = 0
    for j in jobs:
        jid = j["job_id"]
        if jid in cancelled_jobs:
            continue
        sid = j.get("shipping_slot_id")
        if sid and sid in slot_map and jid in base_comp:
            slotted_active_jobs += 1
            slack = slot_map[sid]["cutoff_time"] - base_comp[jid]
            slot_slacks.append(slack)
            total_slot_penalty_exposure += slot_map[sid]["missed_cutoff_penalty"]
            if slack <= cliff_thresh:
                cliff_jobs += 1
            if slack < 0:
                missed_base_slots += 1
    if added_job and added_job.get("shipping_slot_id") in slot_map:
        sid = added_job["shipping_slot_id"]
        slotted_active_jobs += 1
        rush_min_end = int(added_job["release_time"]) + sum(int(o["duration"]) for o in added_ops)
        slack = slot_map[sid]["cutoff_time"] - rush_min_end
        slot_slacks.append(slack)
        total_slot_penalty_exposure += slot_map[sid]["missed_cutoff_penalty"]
        if slack <= cliff_thresh:
            cliff_jobs += 1

    cliff_density = cliff_jobs / max(1, slotted_active_jobs) if slotted_active_jobs > 0 else 0.0
    min_slot_slack: Optional[int] = min(slot_slacks) if slot_slacks else None
    median_slot_slack: Optional[float] = float(statistics.median(slot_slacks)) if slot_slacks else None

    # Due date slack (active non-cancelled jobs)
    due_slacks: List[int] = []
    tard_weight_sum = 0
    for j in jobs:
        jid = j["job_id"]
        if jid in cancelled_jobs:
            continue
        due = tightened_dues.get(jid, int(j["due_date"]))
        tard_weight_sum += int(j["tardiness_weight"])
        if jid in base_comp:
            due_slacks.append(due - base_comp[jid])
    min_due_slack = min(due_slacks) if due_slacks else 0
    median_due_slack = float(statistics.median(due_slacks)) if due_slacks else 0.0

    # Reference optimal vs baseline objective delta
    opt_obj = int(ref["optimal_objective"])
    base_obj = int(ref["baseline_objective"])
    opt_tard = int(ref["optimal_weighted_tardiness"])
    opt_moved = int(ref["optimal_num_moved_ops"])
    opt_shift = int(ref["optimal_total_shift"])
    opt_slot_penalty = int(ref.get("optimal_slot_penalty", 0))
    opt_missed_slots = len(ref.get("missed_slots", []))
    obj_delta_opt_minus_base = opt_obj - base_obj
    moved_ratio = opt_moved / max(1, unfrozen_ops)
    machine_reassigns = sum(
        1
        for k, br in base_map.items()
        if k in ref_map and ref_map[k]["machine_id"] != br["machine_id"]
    )
    baseline_feasible_for_disruption = (
        downtime_conflicts == 0 and mat_conflicts == 0 and len(added_ops) == 0 and len(cancelled_ops) == 0
    )

    scenario = dis["scenario"]
    variant = (spec.get("generation") or {}).get("variant") or None
    is_clean = scenario == "clean_no_conflict"

    # Composite structural difficulty score in [0, 100]
    # 1. Scale (0..25): log-scaled effective operations (ft06=36 -> ~6, la01=50 -> ~11, la06=75 -> ~18, ft10/abz5/orb01=100 -> ~25)
    scale_score = min(25.0, max(0.0, 25.0 * (math.log1p(num_ops_eff) - math.log1p(25)) / (math.log1p(105) - math.log1p(25))))
    # 2. Routing flexibility (0..12)
    flex_score = min(12.0, 12.0 * flex_op_ratio + (2.0 if is_fjsp else 0.0))
    # 3. Coupled multi-table & decoy density (0..18)
    coupling_score = 0.0
    if coupled_v03:
        coupling_score += 5.0
        coupling_score += min(4.0, 0.8 * decoy_maint_count + 1.5 * delayed_lot_traps)
        coupling_score += min(5.0, 5.0 * cliff_density)
        coupling_score += min(4.0, 0.25 * len(lots))
    coupling_score = min(18.0, coupling_score)
    # 4. Disruption complexity (0..25)
    scen_base = {
        "clean_no_conflict": 4.0,
        "machine_breakdown": 13.0,
        "material_delay": 14.0,
        "export_rush_order": 16.0,
        "order_scope_change": 17.0,
        "compound_cascade": 22.0,
    }.get(scenario, 12.0)
    conflict_boost = min(3.0, 1.0 * (downtime_conflicts + mat_conflicts) + (1.5 if added_ops else 0.0) + (1.0 if cancelled_ops else 0.0))
    disruption_score = min(25.0, scen_base + (0.0 if is_clean else conflict_boost))
    # 5. Tightness, cliff impact & optimal churn (0..20)
    churn_score = 0.0
    if not is_clean:
        churn_score += min(7.0, 10.0 * moved_ratio)
        churn_score += min(5.0, 2.5 * (opt_shift / max(1, makespan)))
        if opt_obj > 0:
            churn_score += min(4.0, 4.0 * (opt_slot_penalty / opt_obj))
        wall_s = float(ref.get("solver_wall_s", 0.0))
        churn_score += min(4.0, 4.0 * (math.log1p(wall_s * 10.0) / math.log1p(50.0)))
    elif decoy_maint_count > 0 or delayed_lot_traps > 0:
        # Clean controls with decoy traps are meaningfully harder than legacy clean controls
        churn_score += min(5.0, 1.0 * decoy_maint_count + 1.5 * delayed_lot_traps)
    tightness_score = min(20.0, churn_score)

    difficulty_score = round(scale_score + flex_score + coupling_score + disruption_score + tightness_score, 2)
    tier = _tier_for_score(difficulty_score)

    return {
        "task_id": spec["task_id"],
        "suite": suite_name,
        "factory_id": spec["factory_id"],
        "source_name": inst["source_name"],
        "schema_version": spec.get("schema_version", "0.2"),
        "coupled_v03": coupled_v03,
        "scenario": scenario,
        "compound_variant": variant,
        "is_clean_control": is_clean,
        "is_fjsp": is_fjsp,
        "flex_op_ratio": round(flex_op_ratio, 4),
        "avg_eligible_machines": round(avg_eligible, 3),
        "num_jobs_base": num_jobs_base,
        "num_machines": num_machines,
        "num_ops_base": num_ops_base,
        "num_jobs_effective": num_jobs_eff,
        "num_ops_effective": num_ops_eff,
        "baseline_makespan": makespan,
        "t_disrupt": t_disrupt,
        "frozen_ops": frozen_ops,
        "unfrozen_ops": unfrozen_ops,
        "frozen_prefix_ratio": round(frozen_prefix_ratio, 4),
        "frozen_time_ratio": round(frozen_time_ratio, 4),
        "downtime_conflict_count": downtime_conflicts,
        "material_conflict_count": mat_conflicts,
        "num_cancelled_ops": len(cancelled_ops),
        "num_added_ops": len(added_ops),
        "num_inventory_lots": len(lots),
        "num_maint_entries": len(maint_log),
        "decoy_maint_count": decoy_maint_count,
        "delayed_lot_traps": delayed_lot_traps,
        "num_shipping_slots": len(slots),
        "slotted_active_jobs": slotted_active_jobs,
        "slot_cliff_threshold": cliff_thresh,
        "slot_cliff_jobs": cliff_jobs,
        "slot_cliff_density": round(cliff_density, 4),
        "min_slot_slack": min_slot_slack,
        "median_slot_slack": round(median_slot_slack, 2) if median_slot_slack is not None else None,
        "missed_base_slots": missed_base_slots,
        "total_slot_penalty_exposure": total_slot_penalty_exposure,
        "min_due_slack": min_due_slack,
        "median_due_slack": round(median_due_slack, 2),
        "tardiness_weight_sum": tard_weight_sum,
        "baseline_feasible_for_disruption": baseline_feasible_for_disruption,
        "baseline_objective": base_obj,
        "optimal_objective": opt_obj,
        "obj_delta_opt_minus_base": obj_delta_opt_minus_base,
        "optimal_weighted_tardiness": opt_tard,
        "optimal_slot_penalty": opt_slot_penalty,
        "optimal_missed_slots_count": opt_missed_slots,
        "optimal_num_moved_ops": opt_moved,
        "optimal_moved_ratio": round(moved_ratio, 4),
        "optimal_total_shift": opt_shift,
        "optimal_machine_reassignments": machine_reassigns,
        "solver_status": ref["solver_status"],
        "solver_wall_s": float(ref.get("solver_wall_s", 0.0)),
        "proven_gap_pct": float(ref.get("proven_gap_pct", 0.0)),
        "score_breakdown": {
            "scale": round(scale_score, 2),
            "flexibility": round(flex_score, 2),
            "coupling": round(coupling_score, 2),
            "disruption": round(disruption_score, 2),
            "tightness_churn": round(tightness_score, 2),
        },
        "difficulty_score": difficulty_score,
        "difficulty_tier": tier,
    }


def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    tier_counts = Counter(r["difficulty_tier"] for r in records)
    suite_counts = Counter(r["suite"] for r in records)
    scen_stats: Dict[str, Dict[str, Any]] = {}
    by_scen: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_scen[r["scenario"]].append(r)
    for scen, items in sorted(by_scen.items()):
        scen_stats[scen] = {
            "count": len(items),
            "avg_score": round(statistics.mean(x["difficulty_score"] for x in items), 2),
            "avg_ops": round(statistics.mean(x["num_ops_effective"] for x in items), 1),
            "avg_frozen_ratio": round(statistics.mean(x["frozen_prefix_ratio"] for x in items), 3),
            "avg_cliff_density": round(statistics.mean(x["slot_cliff_density"] for x in items), 3),
            "avg_opt_obj": round(statistics.mean(x["optimal_objective"] for x in items), 1),
            "tiers": dict(Counter(x["difficulty_tier"] for x in items)),
        }

    return {
        "total_tasks": len(records),
        "suites": dict(suite_counts),
        "num_unique_factories": len({r["factory_id"] for r in records}),
        "fjsp_count": sum(1 for r in records if r["is_fjsp"]),
        "jsp_count": sum(1 for r in records if not r["is_fjsp"]),
        "clean_control_count": sum(1 for r in records if r["is_clean_control"]),
        "proven_optimal_count": sum(1 for r in records if r["solver_status"] == "OPTIMAL"),
        "tier_distribution": {t: tier_counts.get(t, 0) for t in ("Easy", "Medium", "Hard", "Extreme")},
        "score_stats": {
            "min": round(min(r["difficulty_score"] for r in records), 2) if records else 0.0,
            "median": round(statistics.median(r["difficulty_score"] for r in records), 2) if records else 0.0,
            "mean": round(statistics.mean(r["difficulty_score"] for r in records), 2) if records else 0.0,
            "max": round(max(r["difficulty_score"] for r in records), 2) if records else 0.0,
        },
        "by_scenario": scen_stats,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    s = report["summary"]
    lines: List[str] = [
        "# ReschedBench Task Difficulty Report",
        "",
        f"> Formula: `{report['formula']}`",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total tasks profiled | {s['total_tasks']} |",
        f"| Legacy (`tasks/`) / Coupled (`tasks_v03/`) | {s['suites'].get('tasks', 0)} / {s['suites'].get('tasks_v03', 0)} |",
        f"| Unique source factories | {s['num_unique_factories']} |",
        f"| JSP / FJSP tasks | {s['jsp_count']} / {s['fjsp_count']} |",
        f"| Clean-control tasks | {s['clean_control_count']} |",
        f"| Proven optimal (`OPTIMAL`) | {s['proven_optimal_count']} / {s['total_tasks']} |",
        f"| Score (min / med / mean / max) | {s['score_stats']['min']:.1f} / {s['score_stats']['median']:.1f} / {s['score_stats']['mean']:.1f} / {s['score_stats']['max']:.1f} |",
        "",
        "## Tier Distribution",
        "",
        "| Tier | Count | Share |",
        "| :--- | ---: | ---: |",
    ]
    for tier in ("Easy", "Medium", "Hard", "Extreme"):
        cnt = s["tier_distribution"][tier]
        pct = 100.0 * cnt / max(1, s["total_tasks"])
        lines.append(f"| {tier} | {cnt} | {pct:.1f}% |")

    lines += [
        "",
        "## By Scenario",
        "",
        "| Scenario | Tasks | Avg Score | Avg Ops | Avg Frozen | Avg Cliff Density | Avg J* | Tiers |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for scen, st in s["by_scenario"].items():
        tiers_str = ", ".join(f"{k}:{v}" for k, v in st["tiers"].items())
        lines.append(
            f"| `{scen}` | {st['count']} | {st['avg_score']:.1f} | {st['avg_ops']:.1f} | "
            f"{st['avg_frozen_ratio']:.2f} | {st['avg_cliff_density']:.2f} | {st['avg_opt_obj']:.1f} | {tiers_str} |"
        )

    lines += [
        "",
        "## Per-Task Profile (Sorted by Difficulty Score Descending)",
        "",
        "| Task ID | Suite | Fac | Type | Scenario | J×M (Ops) | Frozen | Base J | J* | Δ(J*-Base) | Cliff Dens | Min Slot Slack | Moved/Unfrz | Score | Tier |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in report["tasks"]:
        ftype = "FJSP" if r["is_fjsp"] else "JSP"
        if r["is_clean_control"]:
            ftype += "/CC"
        mss = "-" if r["min_slot_slack"] is None else str(r["min_slot_slack"])
        delta_s = f"{r['obj_delta_opt_minus_base']:+d}"
        lines.append(
            f"| `{r['task_id']}` | `{r['suite']}` | `{r['factory_id']}` | {ftype} | `{r['scenario']}` | "
            f"{r['num_jobs_base']}×{r['num_machines']} ({r['num_ops_effective']}) | "
            f"{r['frozen_prefix_ratio']:.2f} | {r['baseline_objective']} | {r['optimal_objective']} | {delta_s} | "
            f"{r['slot_cliff_density']:.2f} | {mss} | {r['optimal_num_moved_ops']}/{r['unfrozen_ops']} | "
            f"**{r['difficulty_score']:.1f}** | **{r['difficulty_tier']}** |"
        )

    lines += [
        "",
        "## Notes on Objective Delta & Clean Controls",
        "",
        "- On conflict tasks (`machine_breakdown`, `material_delay`, `compound_cascade`) where the ERP baseline violates hard constraints, `baseline_objective` recorded in `reference_solution.json` reflects pre-conflict penalty (`0` if baseline had zero tardiness/nervousness); `Δ(J*-Base) > 0` captures disruption cost above baseline.",
        "- On feasible scope-change/rush tasks (`v03_orb01_order_scope_change`), `baseline_objective=674` vs `optimal_objective=588` yields `Δ=-86`, showing optimization headroom over keeping baseline untouched.",
        "- Shipping cut-off cliff density measures the fraction of active slotted jobs whose baseline slack `cutoff_time - completion` is `<= max(2, round(0.05 * makespan))`.",
        "",
    ]
    return "\n".join(lines)


def run_profiler(
    suite_dirs: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    suites = suite_dirs or [REPO_ROOT / "tasks", REPO_ROOT / "tasks_v03"]
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = _discover_tasks(suites)
    records = [profile_task(suite_name, tdir) for suite_name, tdir in discovered]
    records.sort(key=lambda r: (-r["difficulty_score"], r["task_id"]))

    report = {
        "benchmark": "ReschedBench",
        "formula": DIFFICULTY_FORMULA_NOTE,
        "summary": _summarize(records),
        "tasks": records,
    }
    json_path = out_dir / "task_difficulty_report.json"
    md_path = out_dir / "task_difficulty_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile structural difficulty across tasks/ and tasks_v03/.")
    parser.add_argument("--suites", nargs="*", default=None, help="Task suite directories (default: tasks tasks_v03)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    suites = [Path(s) for s in args.suites] if args.suites else None
    rep = run_profiler(suite_dirs=suites, output_dir=Path(args.out_dir))
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
