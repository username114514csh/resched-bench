from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List

from .verifier import load_task_private, verify_workspace

_JOB_COLORS = [
    "#2563eb", "#0891b2", "#059669", "#d97706", "#7c3aed",
    "#db2777", "#4f46e5", "#0d9488", "#ea580c", "#65a30d",
    "#dc2626",
]


def _build_gantt_svg(
    title: str,
    machines: List[str],
    rows: List[Dict],
    t_disrupt: int,
    moved_keys: set,
    down_machine: str | None,
    down_start: int | None,
    down_end: int | None,
    max_t: int,
) -> str:
    left_pad = 66
    right_pad = 24
    top_pad = 36
    row_h = 34
    width = 960
    plot_w = width - left_pad - right_pad
    height = top_pad + len(machines) * row_h + 36
    scale = plot_w / max(1, max_t)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="gantt" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="16" y="23" font-size="14" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
    ]

    # Grid ticks
    step = max(5, int(round(max_t / 10 / 5) * 5) or 5)
    for t in range(0, max_t + 1, step):
        x = left_pad + t * scale
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad}" x2="{x:.1f}" y2="{top_pad + len(machines) * row_h}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" font-size="10" fill="#64748b">{t}</text>')

    # Machine lanes
    m_idx = {m: i for i, m in enumerate(machines)}
    for m, i in m_idx.items():
        y = top_pad + i * row_h
        if i % 2 == 1:
            parts.append(f'<rect x="{left_pad}" y="{y}" width="{plot_w}" height="{row_h}" fill="#f8fafc"/>')
        parts.append(f'<text x="{left_pad - 10}" y="{y + 21}" text-anchor="end" font-size="12" font-weight="600" fill="#334155">{html.escape(m)}</text>')

    # Downtime hatched band
    if down_machine in m_idx and down_start is not None and down_end is not None and down_end > down_start:
        y = top_pad + m_idx[down_machine] * row_h + 2
        x = left_pad + down_start * scale
        w = (down_end - down_start) * scale
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 4}" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,2"/>')
        parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 19}" text-anchor="middle" font-size="9" font-weight="700" fill="#991b1b">DOWN</text>')

    # Bars
    for r in rows:
        mid = r["machine_id"]
        if mid not in m_idx:
            continue
        jid = r["job_id"]
        op_idx = int(r["op_idx"])
        s, e = int(r["start"]), int(r["end"])
        y = top_pad + m_idx[mid] * row_h + 5
        x = left_pad + s * scale
        w = max(2.0, (e - s) * scale)
        is_rush = jid == "J_RUSH"
        is_moved = (jid, op_idx) in moved_keys
        is_frozen = s < t_disrupt and not is_rush

        if is_rush:
            fill, stroke, sw = "#dc2626", "#7f1d1d", 2
        else:
            jnum = int(jid[1:]) if jid[1:].isdigit() else hash(jid)
            fill = _JOB_COLORS[jnum % len(_JOB_COLORS)]
            stroke = "#f59e0b" if is_moved else ("#0f172a" if is_frozen else "#ffffff")
            sw = 2.4 if is_moved else 1.0
        opacity = "0.62" if is_frozen else "0.95"
        label = f"{jid}.{op_idx}"
        parts.append(
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 10}" rx="4" '
            f'fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{sw}">'
            f'<title>{html.escape(label)} [{s}, {e}) on {mid}</title></rect>'
        )
        if w >= 28:
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{y + 16}" text-anchor="middle" font-size="10" font-weight="600" fill="#ffffff">{html.escape(label)}</text>'
            )

    # Freeze line
    fx = left_pad + t_disrupt * scale
    parts.append(f'<line x1="{fx:.1f}" y1="{top_pad - 6}" x2="{fx:.1f}" y2="{top_pad + len(machines) * row_h + 2}" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{fx + 4:.1f}" y="{top_pad - 9}" font-size="10" font-weight="700" fill="#b91c1c">t_disrupt={t_disrupt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_gantt_html(
    task_dir: Path | str,
    revised_workspace_dir: Path | str | None,
    out_path: Path | str,
) -> Path:
    """Generate a standalone zero-CDN HTML Gantt comparison report."""
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)
    base_rows = spec["baseline_schedule"]

    if revised_workspace_dir is not None:
        ws = Path(revised_workspace_dir)
        report = verify_workspace(task_dir, ws).to_dict()
        import csv
        rev_rows = []
        with (ws / "revised_schedule.csv").open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                rev_rows.append({"job_id": r["job_id"], "op_idx": int(r["op_idx"]), "machine_id": r["machine_id"], "start": int(r["start"]), "end": int(r["end"])})
    else:
        rev_rows = ref["reference_schedule"]
        report = {
            "verdict": "PASS",
            "score": 1.0,
            "objective_value": ref["optimal_objective"],
            "optimal_objective": ref["optimal_objective"],
            "optimality_gap_pct": 0.0,
            "num_moved_ops": ref["optimal_num_moved_ops"],
            "total_shift": ref["optimal_total_shift"],
            "checks": [{"name": "reference_solution", "passed": True, "is_hard": True, "message": f"Hidden CP-SAT reference ({ref['solver_status']})"}],
        }

    moved_keys = set()
    for r in rev_rows:
        k = (r["job_id"], int(r["op_idx"]))
        if k not in baseline or int(r["start"]) != baseline[k].start:
            moved_keys.add(k)

    max_t = max(
        [int(r["end"]) for r in base_rows]
        + [int(r["end"]) for r in rev_rows]
        + ([disruption.t_down_end] if disruption.t_down_end is not None else [])
    ) + 4

    svg_base = _build_gantt_svg(
        "Baseline Schedule (Before Disruption)",
        instance.machines,
        base_rows,
        disruption.t_disrupt,
        set(),
        disruption.machine_id,
        disruption.t_down_start,
        disruption.t_down_end,
        max_t,
    )
    svg_rev = _build_gantt_svg(
        "Revised Schedule (Amber Outline = Moved / Added Ops)",
        instance.machines,
        rev_rows,
        disruption.t_disrupt,
        moved_keys,
        disruption.machine_id,
        disruption.t_down_start,
        disruption.t_down_end,
        max_t,
    )

    badge_cls = {"PASS": "pass", "PARTIAL": "partial", "FAIL": "fail"}.get(report["verdict"], "fail")
    checks_html = "\n".join(
        f"<tr><td><code>{html.escape(c['name'])}</code></td>"
        f"<td class='{'ok' if c['passed'] else 'bad'}'>{'PASS' if c['passed'] else 'FAIL'}</td>"
        f"<td>{'Hard' if c['is_hard'] else 'Soft'}</td>"
        f"<td>{html.escape(c['message'])}</td></tr>"
        for c in report["checks"]
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ReschedBench — {html.escape(spec['task_id'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1000px; margin: 0 auto; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }}
  .title {{ font-size: 22px; font-weight: 700; }}
  .sub {{ font-size: 13px; color: #475569; margin-top: 4px; }}
  .badge {{ padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 14px; }}
  .pass {{ background: #dcfce7; color: #166534; }}
  .partial {{ background: #fef3c7; color: #92400e; }}
  .fail {{ background: #fee2e2; color: #991b1b; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .k {{ font-size: 12px; color: #64748b; }}
  .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .gantt {{ width: 100%; height: auto; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid #f1f5f9; font-size: 13px; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  .ok {{ color: #166534; font-weight: 700; }}
  .bad {{ color: #991b1b; font-weight: 700; }}
  .note {{ font-size: 12px; color: #64748b; margin-top: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <div class="title">ReschedBench · {html.escape(spec['task_id'])}</div>
      <div class="sub">{html.escape(disruption.title)} · Source: OR-Library <code>{html.escape(instance.source_name)}</code></div>
    </div>
    <div class="badge {badge_cls}">{html.escape(report['verdict'])} · {report['score']:.3f}</div>
  </div>
  <div class="kpis">
    <div class="card"><div class="k">Objective J / J*</div><div class="v">{report['objective_value']} / {report['optimal_objective']}</div></div>
    <div class="card"><div class="k">Optimality Gap</div><div class="v">{report['optimality_gap_pct'] if report['optimality_gap_pct'] is not None else 'N/A'}%</div></div>
    <div class="card"><div class="k">Moved / Added Ops</div><div class="v">{report['num_moved_ops']}</div></div>
    <div class="card"><div class="k">Total Time Shift</div><div class="v">{report['total_shift']}</div></div>
  </div>
  {svg_base}
  {svg_rev}
  <table>
    <thead><tr><th>Check</th><th>Status</th><th>Tier</th><th>Evidence</th></tr></thead>
    <tbody>{checks_html}</tbody>
  </table>
  <div class="note">Legend: Semi-transparent dark-bordered bars = frozen prefix (start &lt; t_disrupt). Dashed red band = machine unavailable window. Amber outline = moved/added operation. Zero external CDN assets.</div>
</div>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
