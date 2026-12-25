"""Standalone Fine-Tuning Gain Matrix & statistical significance reporter.

Compares ReschedBench leaderboard JSON artifacts matching the schema of
``demo_outputs/benchmark_heuristic_leaderboard.json`` (e.g. ``base_model.json``,
``sft_model.json``, ``dpo_model.json``).

Statistical tests implemented in 100% Python stdlib (zero scipy/numpy required):
  - Exact two-sided McNemar binomial test + mid-p + Edwards continuity-corrected chi2
    for paired binary outcomes (PASS, frozen-prefix violation, clean-control false alarm).
  - Deterministic paired bootstrap (95% percentile CI + sign-centered two-sided p-value
    with Davison-Hinkley +1 smoothing) for avg_score, PASS rate, and optimality gap.

Outputs:
  - ``gain_report.md``
  - ``gain_report.json``
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _binom_pmf(n: int, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    if n <= 1000:
        return math.ldexp(float(math.comb(n, k)), -n)
    log_p = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        - n * math.log(2.0)
    )
    return math.exp(log_p)


def mcnemar_test(b_gain: int, c_loss: int) -> Dict[str, Any]:
    """Compute exact two-sided McNemar test for discordant pairs (b: 0->1, c: 1->0)."""
    if b_gain < 0 or c_loss < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b_gain}, c={c_loss}")
    n = b_gain + c_loss
    if n == 0:
        return {
            "b_0_to_1": 0,
            "c_1_to_0": 0,
            "n_discordant": 0,
            "exact_p_value": 1.0,
            "mid_p_value": 1.0,
            "chi2_corrected": 0.0,
            "asymptotic_p_value": 1.0,
        }

    k_max = min(b_gain, c_loss)
    lower_tail = sum(_binom_pmf(n, k) for k in range(k_max + 1))
    p_obs = _binom_pmf(n, k_max)
    exact_p = min(1.0, 2.0 * lower_tail)
    if b_gain == c_loss:
        mid_p = 1.0
    else:
        mid_p = min(1.0, 2.0 * max(0.0, lower_tail - 0.5 * p_obs))

    num = max(0, abs(b_gain - c_loss) - 1)
    chi2_corr = (num * num) / n
    asym_p = math.erfc(math.sqrt(chi2_corr / 2.0))
    return {
        "b_0_to_1": b_gain,
        "c_1_to_0": c_loss,
        "n_discordant": n,
        "exact_p_value": round(exact_p, 8),
        "mid_p_value": round(mid_p, 8),
        "chi2_corrected": round(chi2_corr, 6),
        "asymptotic_p_value": round(asym_p, 8),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_bootstrap(
    diffs: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Deterministic paired bootstrap CI and sign-centered two-sided p-value."""
    n = len(diffs)
    if n == 0:
        return {
            "n_paired": 0,
            "mean_diff": None,
            "se": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "p_value": None,
            "n_bootstrap": n_bootstrap,
        }
    vals = [float(x) for x in diffs]
    obs_mean = math.fsum(vals) / n
    if n_bootstrap <= 0:
        return {
            "n_paired": n,
            "mean_diff": round(obs_mean, 6),
            "se": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "p_value": None,
            "n_bootstrap": 0,
        }

    rng = random.Random(seed)
    boot_means: List[float] = []
    centered = [v - obs_mean for v in vals]
    extreme_count = 0
    abs_obs = abs(obs_mean)
    eps = 1e-12

    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_sum = 0.0
        centered_sum = 0.0
        for idx in indices:
            sample_sum += vals[idx]
            centered_sum += centered[idx]
        boot_means.append(sample_sum / n)
        if abs(centered_sum / n) + eps >= abs_obs:
            extreme_count += 1

    boot_means.sort()
    se = statistics.pstdev(boot_means) if len(boot_means) > 1 else 0.0
    p_val = 1.0 if abs_obs <= eps else (extreme_count + 1) / (n_bootstrap + 1)

    return {
        "n_paired": n,
        "mean_diff": round(obs_mean, 6),
        "se": round(se, 6),
        "ci_95_low": round(_percentile(boot_means, alpha / 2.0), 6),
        "ci_95_high": round(_percentile(boot_means, 1.0 - alpha / 2.0), 6),
        "p_value": round(min(1.0, p_val), 8),
        "n_bootstrap": n_bootstrap,
    }


def _summarize_from_tasks(agent_id: str, tasks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(tasks)
    pass_c = sum(1 for t in tasks if t.get("verdict") == "PASS")
    part_c = sum(1 for t in tasks if t.get("verdict") == "PARTIAL")
    fail_c = sum(1 for t in tasks if t.get("verdict") == "FAIL")
    feas_c = sum(1 for t in tasks if t.get("verdict") in ("PASS", "PARTIAL"))
    froz_c = sum(1 for t in tasks if bool(t.get("frozen_prefix_violated", False)))
    clean_tasks = [t for t in tasks if bool(t.get("is_clean_control", False))]
    clean_fa = sum(1 for t in clean_tasks if bool(t.get("clean_control_false_alarm", False)))
    gaps = [float(t["optimality_gap_pct"]) for t in tasks if _is_finite_number(t.get("optimality_gap_pct"))]
    scores = [float(t.get("score", 0.0)) for t in tasks]
    steps = [float(t.get("num_steps", 0.0)) for t in tasks]
    toks = [float(t.get("total_tokens_est", 0.0)) for t in tasks]
    elapsed = [float(t.get("total_elapsed_ms", 0.0)) for t in tasks]
    attr = Counter(str(t.get("failure_category", "none")) for t in tasks)
    subr = Counter(str(t.get("failure_subreason", "unknown")) for t in tasks)

    return {
        "agent_id": agent_id,
        "num_tasks": n,
        "pass_count": pass_c,
        "partial_count": part_c,
        "fail_count": fail_c,
        "pass_rate": round(pass_c / n, 6) if n else 0.0,
        "partial_rate": round(part_c / n, 6) if n else 0.0,
        "fail_rate": round(fail_c / n, 6) if n else 0.0,
        "avg_score": round(statistics.fmean(scores), 6) if scores else 0.0,
        "feasible_count": feas_c,
        "feasible_rate": round(feas_c / n, 6) if n else 0.0,
        "avg_optimality_gap_pct": round(statistics.fmean(gaps), 4) if gaps else None,
        "finite_gap_count": len(gaps),
        "avg_steps": round(statistics.fmean(steps), 3) if steps else 0.0,
        "avg_elapsed_ms": round(statistics.fmean(elapsed), 3) if elapsed else 0.0,
        "avg_tokens_est": round(statistics.fmean(toks), 1) if toks else 0.0,
        "frozen_prefix_violation_count": froz_c,
        "frozen_prefix_violation_rate": round(froz_c / n, 6) if n else 0.0,
        "clean_control_count": len(clean_tasks),
        "clean_control_false_alarm_count": clean_fa,
        "clean_control_false_alarm_rate": round(clean_fa / len(clean_tasks), 6) if clean_tasks else 0.0,
        "format_error_total": 0,
        "loop_detected_count": 0,
        "sandbox_escape_attempt_total": 0,
        "failure_attribution": dict(sorted(attr.items())),
        "failure_subreasons": dict(sorted(subr.items())),
    }


def load_leaderboard_run(
    label: str,
    path: Path | str,
    *,
    agent_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one model's ranking summary and per-task rows from a ReschedBench leaderboard JSON."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Leaderboard JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    rankings: List[Dict[str, Any]] = list(data.get("rankings", []))
    per_task_all: List[Dict[str, Any]] = list(data.get("per_task", []))

    chosen_rank: Optional[Dict[str, Any]] = None
    if agent_id:
        for r in rankings:
            if r.get("agent_id") == agent_id:
                chosen_rank = r
                break
        if chosen_rank is None:
            raise ValueError(f"agent_id {agent_id!r} not found in rankings of {p}")
        selected_aid = agent_id
    elif rankings:
        chosen_rank = rankings[0]
        selected_aid = str(chosen_rank.get("agent_id", label))
    else:
        aids = sorted({str(t.get("agent_id", label)) for t in per_task_all})
        selected_aid = aids[0] if aids else label

    rows = [t for t in per_task_all if str(t.get("agent_id", selected_aid)) == selected_aid]
    if not rows and per_task_all and not rankings:
        rows = per_task_all

    by_task: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        tid = str(row["task_id"])
        if tid in by_task:
            raise ValueError(f"Duplicate task_id {tid!r} for agent {selected_aid!r} in {p}")
        by_task[tid] = row

    derived = _summarize_from_tasks(selected_aid, list(by_task.values()))
    summary = dict(derived)
    if chosen_rank is not None:
        # Preserve leaderboard top-level counters when present, while keeping computed precision.
        for key in (
            "format_error_total",
            "loop_detected_count",
            "sandbox_escape_attempt_total",
            "backend_name",
            "model_name",
        ):
            if key in chosen_rank:
                summary[key] = chosen_rank[key]
        if not by_task:
            summary.update(chosen_rank)

    return {
        "label": label,
        "path": str(p.resolve()),
        "agent_id": selected_aid,
        "summary": summary,
        "by_task": by_task,
    }


def compare_pair(
    before: Dict[str, Any],
    after: Dict[str, Any],
    *,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired gain deltas, McNemar tests, and bootstrap CIs for ``after - before``."""
    b_tasks = before["by_task"]
    a_tasks = after["by_task"]
    common_ids = sorted(set(b_tasks.keys()) & set(a_tasks.keys()))

    pass_b_to_a = 0
    pass_a_to_b = 0
    froz_improved = 0  # violated before (1) -> clean after (0)
    froz_regressed = 0  # clean before (0) -> violated after (1)
    clean_fa_improved = 0  # false alarm before (1) -> clean after (0)
    clean_fa_regressed = 0  # clean before (0) -> false alarm after (1)
    transitions: Counter[str] = Counter()

    score_diffs: List[float] = []
    pass_diffs: List[float] = []
    gap_diffs: List[float] = []  # after - before (negative = gap reduced)
    improved_tasks: List[Dict[str, Any]] = []
    regressed_tasks: List[Dict[str, Any]] = []

    for tid in common_ids:
        tb = b_tasks[tid]
        ta = a_tasks[tid]
        vb = str(tb.get("verdict", "FAIL"))
        va = str(ta.get("verdict", "FAIL"))
        transitions[f"{vb}->{va}"] += 1

        pb = 1 if vb == "PASS" else 0
        pa = 1 if va == "PASS" else 0
        pass_diffs.append(float(pa - pb))
        if pb == 0 and pa == 1:
            pass_b_to_a += 1
        elif pb == 1 and pa == 0:
            pass_a_to_b += 1

        sb = float(tb.get("score", 0.0))
        sa = float(ta.get("score", 0.0))
        sd = sa - sb
        score_diffs.append(sd)

        fb = 1 if bool(tb.get("frozen_prefix_violated", False)) else 0
        fa = 1 if bool(ta.get("frozen_prefix_violated", False)) else 0
        if fb == 1 and fa == 0:
            froz_improved += 1
        elif fb == 0 and fa == 1:
            froz_regressed += 1

        if bool(tb.get("is_clean_control", False)) or bool(ta.get("is_clean_control", False)):
            cb = 1 if bool(tb.get("clean_control_false_alarm", False)) else 0
            ca = 1 if bool(ta.get("clean_control_false_alarm", False)) else 0
            if cb == 1 and ca == 0:
                clean_fa_improved += 1
            elif cb == 0 and ca == 1:
                clean_fa_regressed += 1

        gb = tb.get("optimality_gap_pct")
        ga = ta.get("optimality_gap_pct")
        if _is_finite_number(gb) and _is_finite_number(ga):
            gap_diffs.append(float(ga) - float(gb))

        if pa > pb or (pa == pb and sd > 1e-6):
            improved_tasks.append({"task_id": tid, "transition": f"{vb}->{va}", "score_delta": round(sd, 4)})
        elif pa < pb or (pa == pb and sd < -1e-6):
            regressed_tasks.append({"task_id": tid, "transition": f"{vb}->{va}", "score_delta": round(sd, 4)})

    sb_sum = before["summary"]
    sa_sum = after["summary"]
    gap_before = sb_sum.get("avg_optimality_gap_pct")
    gap_after = sa_sum.get("avg_optimality_gap_pct")
    gap_reduction_pp = (
        round(float(gap_before) - float(gap_after), 4)
        if _is_finite_number(gap_before) and _is_finite_number(gap_after)
        else None
    )
    gap_rel_reduction_pct = (
        round((float(gap_before) - float(gap_after)) / float(gap_before) * 100.0, 2)
        if _is_finite_number(gap_before) and _is_finite_number(gap_after) and float(gap_before) > 0
        else None
    )

    paired_gap_b = [
        float(b_tasks[tid]["optimality_gap_pct"])
        for tid in common_ids
        if _is_finite_number(b_tasks[tid].get("optimality_gap_pct"))
        and _is_finite_number(a_tasks[tid].get("optimality_gap_pct"))
    ]
    paired_gap_a = [
        float(a_tasks[tid]["optimality_gap_pct"])
        for tid in common_ids
        if _is_finite_number(b_tasks[tid].get("optimality_gap_pct"))
        and _is_finite_number(a_tasks[tid].get("optimality_gap_pct"))
    ]
    paired_gap_reduction = (
        round(statistics.fmean(paired_gap_b) - statistics.fmean(paired_gap_a), 4)
        if paired_gap_b
        else None
    )

    return {
        "comparison": f"{after['label']} vs {before['label']}",
        "before_label": before["label"],
        "after_label": after["label"],
        "before_agent_id": before["agent_id"],
        "after_agent_id": after["agent_id"],
        "n_paired_tasks": len(common_ids),
        "deltas": {
            "pass_rate_delta_pp": round((sa_sum["pass_rate"] - sb_sum["pass_rate"]) * 100.0, 2),
            "feasible_rate_delta_pp": round((sa_sum["feasible_rate"] - sb_sum["feasible_rate"]) * 100.0, 2),
            "avg_score_delta": round(sa_sum["avg_score"] - sb_sum["avg_score"], 4),
            "frozen_violation_drop_pp": round(
                (sb_sum["frozen_prefix_violation_rate"] - sa_sum["frozen_prefix_violation_rate"]) * 100.0, 2
            ),
            "clean_control_false_alarm_drop_pp": round(
                (sb_sum["clean_control_false_alarm_rate"] - sa_sum["clean_control_false_alarm_rate"]) * 100.0, 2
            ),
            "optimality_gap_reduction_pp": gap_reduction_pp,
            "optimality_gap_relative_reduction_pct": gap_rel_reduction_pct,
            "paired_optimality_gap_reduction_pp": paired_gap_reduction,
            "avg_steps_delta": round(sa_sum["avg_steps"] - sb_sum["avg_steps"], 3),
            "avg_tokens_est_delta": round(sa_sum["avg_tokens_est"] - sb_sum["avg_tokens_est"], 1),
        },
        "mcnemar_pass": mcnemar_test(pass_b_to_a, pass_a_to_b),
        "mcnemar_frozen_violation_drop": mcnemar_test(froz_improved, froz_regressed),
        "mcnemar_clean_control_false_alarm_drop": mcnemar_test(clean_fa_improved, clean_fa_regressed),
        "bootstrap_pass_rate_delta": paired_bootstrap(pass_diffs, n_bootstrap=n_bootstrap, seed=seed),
        "bootstrap_score_delta": paired_bootstrap(score_diffs, n_bootstrap=n_bootstrap, seed=seed + 1),
        "bootstrap_gap_delta_pp": paired_bootstrap(gap_diffs, n_bootstrap=n_bootstrap, seed=seed + 2),
        "transitions": dict(sorted(transitions.items())),
        "improved_tasks": sorted(improved_tasks, key=lambda x: x["score_delta"], reverse=True),
        "regressed_tasks": sorted(regressed_tasks, key=lambda x: x["score_delta"]),
    }


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.2f}%"


def _fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


def _fmt_signed(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{digits}f}{suffix}"


def _fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    if val < 0.0001:
        return "<0.0001"
    return f"{val:.4f}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# ReschedBench Fine-Tuning Gain Matrix",
        "",
        f"> Paired bootstrap draws: `{report['stats_config']['n_bootstrap']}` (seed=`{report['stats_config']['seed']}`). "
        "All p-values computed with exact stdlib math (no scipy/numpy).",
        "",
        "## 1. Model Summary",
        "",
        "| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for run in report["runs"]:
        s = run["summary"]
        lines.append(
            f"| **{run['label']}** | `{run['agent_id']}` | {s['num_tasks']} "
            f"| {_fmt_pct(s['pass_rate'])} ({s['pass_count']}/{s['num_tasks']}) "
            f"| {_fmt_pct(s['feasible_rate'])} "
            f"| {_fmt_num(s['avg_score'], 4)} "
            f"| {_fmt_pct(s['frozen_prefix_violation_rate'])} ({s['frozen_prefix_violation_count']}/{s['num_tasks']}) "
            f"| {_fmt_pct(s['clean_control_false_alarm_rate'])} ({s['clean_control_false_alarm_count']}/{s['clean_control_count']}) "
            f"| {_fmt_num(s['avg_optimality_gap_pct'], 2, '%')} "
            f"| {_fmt_num(s['avg_steps'], 2)} "
            f"| {_fmt_num(s['avg_tokens_est'], 0)} |"
        )

    lines.extend([
        "",
        "## 2. Pairwise Gain & Significance Matrix",
        "",
        "| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for comp in report["comparisons"]:
        d = comp["deltas"]
        bs = comp["bootstrap_score_delta"]
        ci_str = (
            f"[{bs['ci_95_low']:+.4f}, {bs['ci_95_high']:+.4f}]"
            if bs["ci_95_low"] is not None
            else "N/A"
        )
        lines.append(
            f"| **{comp['comparison']}** | {comp['n_paired_tasks']} "
            f"| {_fmt_signed(d['pass_rate_delta_pp'], 2)} "
            f"| {_fmt_signed(d['avg_score_delta'], 4)} {ci_str} "
            f"| {_fmt_signed(d['frozen_violation_drop_pp'], 2)} "
            f"| {_fmt_signed(d['clean_control_false_alarm_drop_pp'], 2)} "
            f"| {_fmt_signed(d['optimality_gap_reduction_pp'], 2)} "
            f"| {_fmt_p(comp['mcnemar_pass']['exact_p_value'])} "
            f"| {_fmt_p(bs['p_value'])} |"
        )

    lines.append("")
    lines.append("## 3. Transitions & Error Breakdown")
    lines.append("")
    for comp in report["comparisons"]:
        mp = comp["mcnemar_pass"]
        mf = comp["mcnemar_frozen_violation_drop"]
        mc = comp["mcnemar_clean_control_false_alarm_drop"]
        lines.extend([
            f"### {comp['comparison']}",
            "",
            f"- **PASS discordant pairs**: `0->1 = {mp['b_0_to_1']}`, `1->0 = {mp['c_1_to_0']}` "
            f"(exact p=`{_fmt_p(mp['exact_p_value'])}`, mid-p=`{_fmt_p(mp['mid_p_value'])}`, "
            f"chi2_cc=`{mp['chi2_corrected']:.4f}`)",
            f"- **Frozen-violation drop discordant pairs**: `viol->clean = {mf['b_0_to_1']}`, `clean->viol = {mf['c_1_to_0']}` "
            f"(exact p=`{_fmt_p(mf['exact_p_value'])}`)",
            f"- **Clean-control false-alarm drop pairs**: `FA->clean = {mc['b_0_to_1']}`, `clean->FA = {mc['c_1_to_0']}` "
            f"(exact p=`{_fmt_p(mc['exact_p_value'])}`)",
            f"- **Verdict transitions**: `{json.dumps(comp['transitions'], ensure_ascii=False)}`",
            f"- **Improved tasks**: {len(comp['improved_tasks'])} | **Regressed tasks**: {len(comp['regressed_tasks'])}",
        ])
        if comp["regressed_tasks"]:
            reg_str = ", ".join(
                f"`{t['task_id']}` ({t['transition']}, {t['score_delta']:+.4f})" for t in comp["regressed_tasks"]
            )
            lines.append(f"- **Regressions to inspect**: {reg_str}")
        if comp["n_paired_tasks"] < 20:
            lines.append(
                f"- **Note**: Small paired sample (`n={comp['n_paired_tasks']} < 20`); "
                "interpret p-values conservatively until full held-out suite runs."
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_gain_report(
    run_specs: Sequence[Tuple[str, Path | str, Optional[str]]],
    *,
    out_md: Optional[Path | str] = None,
    out_json: Optional[Path | str] = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load leaderboard JSON runs, compute pairwise comparisons, and write MD/JSON reports."""
    if len(run_specs) < 2:
        raise ValueError("Need at least two leaderboard JSONs to generate a gain comparison report.")
    runs = [load_leaderboard_run(label, path, agent_id=aid) for label, path, aid in run_specs]

    # Compare every run against the first (base), plus consecutive chain comparisons (e.g. DPO vs SFT)
    pairs_to_run: List[Tuple[int, int]] = []
    for idx in range(1, len(runs)):
        pairs_to_run.append((0, idx))
    for idx in range(1, len(runs) - 1):
        pairs_to_run.append((idx, idx + 1))

    comparisons = [
        compare_pair(runs[i], runs[j], n_bootstrap=n_bootstrap, seed=seed)
        for i, j in pairs_to_run
    ]

    report = {
        "benchmark": "ReschedBench",
        "stats_config": {
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "mcnemar_test": "exact_two_sided_binomial_plus_mid_p_and_edwards_chi2",
            "bootstrap_test": "percentile_95_ci_and_sign_centered_two_sided_p",
        },
        "runs": [
            {
                "label": r["label"],
                "agent_id": r["agent_id"],
                "path": r["path"],
                "summary": r["summary"],
            }
            for r in runs
        ],
        "comparisons": comparisons,
    }

    md = render_markdown_report(report)
    if out_json is not None:
        jp = Path(out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if out_md is not None:
        mp = Path(out_md)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8", newline="\n")
    return report


def _parse_extra_run(spec: str) -> Tuple[str, str, Optional[str]]:
    if "=" not in spec:
        raise ValueError(f"Expected --run LABEL=PATH[:AGENT_ID], got {spec!r}")
    label, rest = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty run label in {spec!r}")
    return label, rest.strip(), None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate ReschedBench Fine-Tuning Gain Matrix from leaderboard JSON files."
    )
    parser.add_argument("--base", default=None, help="Path to base_model.json leaderboard.")
    parser.add_argument("--sft", default=None, help="Path to sft_model.json leaderboard.")
    parser.add_argument("--dpo", default=None, help="Path to dpo_model.json leaderboard.")
    parser.add_argument("--base-agent", default=None, help="Optional agent_id selector for --base.")
    parser.add_argument("--sft-agent", default=None, help="Optional agent_id selector for --sft.")
    parser.add_argument("--dpo-agent", default=None, help="Optional agent_id selector for --dpo.")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Additional labeled run in LABEL=PATH format (repeatable).",
    )
    parser.add_argument("--out-md", default="gain_report.md", help="Output Markdown report path.")
    parser.add_argument("--out-json", default="gain_report.json", help="Output JSON report path.")
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Paired bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    run_specs: List[Tuple[str, Path | str, Optional[str]]] = []
    if args.base:
        run_specs.append(("Base", args.base, args.base_agent))
    if args.sft:
        run_specs.append(("SFT", args.sft, args.sft_agent))
    if args.dpo:
        run_specs.append(("DPO", args.dpo, args.dpo_agent))
    for extra in args.run:
        run_specs.append(_parse_extra_run(extra))

    report = generate_gain_report(
        run_specs,
        out_md=args.out_md,
        out_json=args.out_json,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(f"Wrote Markdown report: {Path(args.out_md).resolve()}")
    print(f"Wrote JSON report: {Path(args.out_json).resolve()}")
    print(f"Runs compared: {[r['label'] for r in report['runs']]} ({len(report['comparisons'])} pairwise comparisons)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
