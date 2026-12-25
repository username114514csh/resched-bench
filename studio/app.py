"""ModelScope Studio / Gradio interactive demo for ReschedBench (Track 8.1).

Works both online (when ``gradio`` is installed) and safely offline:
- Without ``gradio`` installed, this module still imports cleanly and all backend
  helper functions (task discovery, Gantt SVG rendering, calibration, and custom
  OR-Library ``swap_material`` execution) remain usable.
- With ``gradio`` installed, run ``python studio/app.py`` or deploy directly as a
  ModelScope Studio Space.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from resched_bench.generator import swap_material
from resched_bench.verifier import calibrate_task, load_task_private
from resched_bench.workspace import TaskWorkspace, compute_dir_fingerprint
from studio.build_static_studio import (
    HELDOUT_SPLITS,
    REDACTED_PLACEHOLDER,
    _is_heldout_split,
    _load_demo_summary,
)

DEFAULT_TASKS_ROOT = REPO_ROOT / "tasks"
DEFAULT_DEMO_OUTPUTS = REPO_ROOT / "demo_outputs"
DEFAULT_STATIC_HTML = REPO_ROOT / "studio" / "static_studio.html"
_CANONICAL_V03_HELDOUT_SPLITS: Dict[str, str] = {
    "la06": "val",
    "orb01": "val",
    "ft10": "test",
    "mk01": "test",
}
SUPPORTED_SCENARIOS = [
    "machine_breakdown",
    "material_delay",
    "export_rush_order",
    "clean_no_conflict",
]

_JOB_COLORS = [
    "#2563eb",
    "#0891b2",
    "#059669",
    "#4f46e5",
    "#0d9488",
    "#7c3aed",
    "#b45309",
    "#be185d",
    "#475569",
    "#65a30d",
]

STUDIO_CSS = """
.rs-wrap { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.rs-hero {
  background: #0b1220;
  color: #f8fafc;
  padding: 16px 20px;
  border-radius: 10px;
  margin-bottom: 14px;
  border: 1px solid #22304b;
}
.rs-hero h1 { margin: 0 0 4px 0; font-size: 20px; font-weight: 700; color: #ffffff; }
.rs-hero p { margin: 0; font-size: 13px; color: #94a3b8; }
.rs-card {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 12px 14px;
  margin-bottom: 12px;
}
.rs-meta { font-size: 12px; color: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.rs-badge-ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }
.rs-badge-fail { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }
"""


def is_gradio_available() -> bool:
    """Return True if the optional ``gradio`` package can be imported."""
    return importlib.util.find_spec("gradio") is not None


def _sanitize_name(raw_name: str) -> str:
    stem = Path(raw_name).stem or "custom_instance"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()
    return cleaned[:40] or "custom_instance"


def _resolve_task_split(
    spec: Dict[str, Any],
    factory_id: str,
    demo_outputs_dir: Path | str | None = None,
) -> Tuple[str, bool]:
    """Resolve split label (train/heldout/val/test/unassigned) and whether oracle must be redacted."""
    demo_path = Path(demo_outputs_dir).resolve() if demo_outputs_dir else DEFAULT_DEMO_OUTPUTS
    demo_summary = _load_demo_summary(demo_path)
    split_map = demo_summary.get("split_map", {})
    task_split_map = demo_summary.get("task_split_map", {})
    tid = str(spec.get("task_id", ""))
    split = (
        task_split_map.get(tid)
        or split_map.get(factory_id)
        or spec.get("split")
        or (_CANONICAL_V03_HELDOUT_SPLITS.get(factory_id) if tid.startswith("v03_") else None)
        or "unassigned"
    )
    return str(split), _is_heldout_split(split)


def discover_tasks(
    tasks_root: Path | str = DEFAULT_TASKS_ROOT,
    *,
    demo_outputs_dir: Path | str | None = None,
    allow_heldout_oracle: bool = False,
) -> List[Dict[str, Any]]:
    """Discover all valid task packs under ``tasks_root`` (redacting held-out ``J*`` by default)."""
    root = Path(tasks_root).resolve()
    out: List[Dict[str, Any]] = []
    for spec_path in sorted(root.glob("*/private_eval/task_spec.json")):
        td = spec_path.parent.parent
        spec, ref, instance, disruption, _ = load_task_private(td)
        split, is_heldout = _resolve_task_split(spec, instance.factory_id, demo_outputs_dir=demo_outputs_dir)
        redacted = is_heldout and not allow_heldout_oracle
        out.append(
            {
                "dir_name": td.name,
                "task_dir": str(td),
                "task_id": spec["task_id"],
                "factory_id": instance.factory_id,
                "split": split,
                "heldout_redacted": redacted,
                "scenario": disruption.scenario,
                "title": disruption.title,
                "source_name": instance.source_name,
                "source_sha256": instance.source_sha256,
                "t_disrupt": disruption.t_disrupt,
                "optimal_objective": None if redacted else ref["optimal_objective"],
                "num_machines": instance.num_machines,
                "num_jobs": len(instance.jobs),
                "workspace_init_hash": compute_dir_fingerprint(td / "public_workspace"),
            }
        )
    return out


def _render_single_gantt_svg(
    title: str,
    machines: List[str],
    rows: List[Dict[str, Any]],
    t_disrupt: int,
    max_t: int,
    moved_keys: Optional[set] = None,
    down_machine: Optional[str] = None,
    down_start: Optional[int] = None,
    down_end: Optional[int] = None,
    eta_line: Optional[int] = None,
    uid: str = "g",
) -> str:
    left_pad = 58
    right_pad = 22
    top_pad = 38
    row_h = 32
    width = 860
    plot_w = width - left_pad - right_pad
    height = top_pad + len(machines) * row_h + 30
    scale = plot_w / max(1, max_t)
    moved = moved_keys or set()

    parts = [
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;border:1px solid #e2e8f0;border-radius:8px;background:#ffffff;" xmlns="http://www.w3.org/2000/svg">',
        f'<defs><pattern id="rs_hatch_{html.escape(uid)}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="8" height="8" fill="#fee2e2" fill-opacity="0.78"/>'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="#fca5a5" stroke-width="2.5"/></pattern></defs>',
        f'<text x="14" y="21" font-size="13" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<rect x="{left_pad}" y="{top_pad}" width="{max(0, t_disrupt * scale):.1f}" height="{len(machines) * row_h}" fill="#f1f5f9"/>',
    ]

    step = 5 if max_t <= 60 else (10 if max_t <= 120 else (50 if max_t <= 500 else 100))
    for t in range(0, max_t + 1, step):
        x = left_pad + t * scale
        parts.append(f'<line x1="{x:.1f}" y1="{top_pad}" x2="{x:.1f}" y2="{top_pad + len(machines) * row_h}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - 10}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace,monospace">{t}</text>')

    m_idx = {m: i for i, m in enumerate(machines)}
    for m, i in m_idx.items():
        y = top_pad + i * row_h
        if i % 2 == 1:
            parts.append(f'<rect x="{left_pad}" y="{y}" width="{plot_w}" height="{row_h}" fill="#0f172a" fill-opacity="0.018"/>')
        parts.append(f'<text x="{left_pad - 9}" y="{y + 20}" text-anchor="end" font-size="11" font-weight="700" fill="#334155" font-family="ui-monospace,monospace">{html.escape(m)}</text>')

    if down_machine in m_idx and down_start is not None and down_end is not None and down_end > down_start:
        y = top_pad + m_idx[down_machine] * row_h + 2
        x = left_pad + down_start * scale
        w = max(4.0, (down_end - down_start) * scale)
        parts.append(
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 4}" rx="3" '
            f'fill="url(#rs_hatch_{html.escape(uid)})" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,2"/>'
        )
        if w >= 32:
            parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 18}" text-anchor="middle" font-size="9" font-weight="700" fill="#991b1b">DOWN</text>')

    if eta_line is not None:
        ex = left_pad + eta_line * scale
        parts.append(f'<line x1="{ex:.1f}" y1="{top_pad - 2}" x2="{ex:.1f}" y2="{top_pad + len(machines) * row_h + 2}" stroke="#d97706" stroke-width="1.8" stroke-dasharray="3,2"/>')
        parts.append(f'<text x="{ex + 3:.1f}" y="{top_pad - 8}" font-size="9" font-weight="700" fill="#b45309">ETA={eta_line}</text>')

    for r in rows:
        mid = r["machine_id"]
        if mid not in m_idx:
            continue
        jid = r["job_id"]
        op_idx = int(r["op_idx"])
        s, e = int(r["start"]), int(r["end"])
        y = top_pad + m_idx[mid] * row_h + 5
        x = left_pad + s * scale
        w = max(3.0, (e - s) * scale)
        is_rush = jid == "J_RUSH"
        is_moved = (jid, op_idx) in moved
        is_frozen = s < t_disrupt and not is_rush

        if is_rush:
            fill, stroke, sw, op = "#b91c1c", "#7f1d1d", 1.8, "0.98"
        else:
            digits = "".join(ch for ch in jid if ch.isdigit())
            jnum = int(digits) if digits else 0
            fill = _JOB_COLORS[jnum % len(_JOB_COLORS)]
            stroke = "#d97706" if is_moved else ("#334155" if is_frozen else "#ffffff")
            sw = 2.4 if is_moved else 1.0
            op = "0.62" if is_frozen else "0.94"

        lbl = f"RUSH.{op_idx}" if is_rush else f"{jid}.{op_idx}"
        parts.append(
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 10}" rx="4" '
            f'fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}">'
            f'<title>{html.escape(lbl)} [{s}, {e}) on {html.escape(mid)}</title></rect>'
        )
        if w >= 32:
            parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 15}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff" font-family="ui-monospace,monospace">{html.escape(lbl)}</text>')

    fx = left_pad + t_disrupt * scale
    parts.append(f'<line x1="{fx:.1f}" y1="{top_pad - 4}" x2="{fx:.1f}" y2="{top_pad + len(machines) * row_h + 2}" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{fx + 4:.1f}" y="{top_pad - 8}" font-size="9.5" font-weight="700" fill="#b91c1c">t_disrupt={t_disrupt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_gantt_pair_html(
    task_dir: Path | str,
    tag: str = "main",
    *,
    demo_outputs_dir: Path | str | None = None,
    allow_heldout_oracle: bool = False,
) -> str:
    """Render an inline zero-CDN Baseline vs Optimal Reference SVG Gantt pair HTML block.

    For held-out evaluation splits (``heldout`` / ``val`` / ``test``), the optimal reference
    schedule, ``J*``, and oracle move/shift counts are strictly redacted unless
    ``allow_heldout_oracle=True`` is explicitly passed in local dev mode.
    """
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)
    split, is_heldout = _resolve_task_split(spec, instance.factory_id, demo_outputs_dir=demo_outputs_dir)
    redacted = is_heldout and not allow_heldout_oracle
    base_rows = spec["baseline_schedule"]

    ends = [int(r["end"]) for r in base_rows]
    if not redacted:
        ends.extend(int(r["end"]) for r in ref["reference_schedule"])
    if disruption.t_down_end is not None:
        ends.append(disruption.t_down_end)
    if disruption.new_release_time is not None:
        ends.append(disruption.new_release_time + 6)
    max_t = max(ends or [10]) + max(4, int(max(ends or [10]) * 0.05))
    eta = disruption.new_release_time if disruption.scenario == "material_delay" else None

    svg_b = _render_single_gantt_svg(
        f"Baseline Schedule — {spec['task_id']}",
        instance.machines,
        base_rows,
        disruption.t_disrupt,
        max_t,
        down_machine=disruption.machine_id,
        down_start=disruption.t_down_start,
        down_end=disruption.t_down_end,
        eta_line=eta,
        uid=f"{tag}_base",
    )

    if redacted:
        return (
            '<div class="rs-wrap">'
            '<div class="rs-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
            f'<div><strong>{html.escape(disruption.title)}</strong>'
            f'<div class="rs-meta">source={html.escape(instance.source_name)} | sha256={html.escape(instance.source_sha256[:16])}... | '
            f't_disrupt={disruption.t_disrupt} | split={html.escape(split)}</div></div>'
            f'<span class="rs-badge-ok">HELDOUT · {html.escape(REDACTED_PLACEHOLDER)}</span>'
            "</div>"
            f'<div style="margin-bottom:10px;">{svg_b}</div>'
            '<div class="rs-card" style="background:#f8fafc;border-style:dashed;">'
            f'<strong>{html.escape(REDACTED_PLACEHOLDER)}</strong>'
            f'<div class="rs-meta" style="margin-top:4px;">Optimal reference schedule, hidden objective J*, and oracle trace statistics are withheld for split={html.escape(split)}.</div>'
            "</div>"
            '<div style="font-size:11px;color:#64748b;margin-top:6px;">Legend: shaded left zone = frozen prefix (start &lt; t_disrupt); hatched band = unavailable downtime window. Zero external CDN assets.</div>'
            "</div>"
        )

    rev_rows = ref["reference_schedule"]
    moved_keys = {
        (r["job_id"], int(r["op_idx"]))
        for r in rev_rows
        if (r["job_id"], int(r["op_idx"])) not in baseline
        or int(r["start"]) != baseline[(r["job_id"], int(r["op_idx"]))].start
    }
    svg_r = _render_single_gantt_svg(
        f"Optimal Reference Schedule (Amber = Moved/Added, J*={ref['optimal_objective']})",
        instance.machines,
        rev_rows,
        disruption.t_disrupt,
        max_t,
        moved_keys=moved_keys,
        down_machine=disruption.machine_id,
        down_start=disruption.t_down_start,
        down_end=disruption.t_down_end,
        eta_line=eta,
        uid=f"{tag}_rev",
    )
    status_cls = "rs-badge-ok" if ref.get("solver_status") in ("OPTIMAL", "FEASIBLE") else "rs-badge-fail"
    return (
        '<div class="rs-wrap">'
        '<div class="rs-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
        f'<div><strong>{html.escape(disruption.title)}</strong>'
        f'<div class="rs-meta">source={html.escape(instance.source_name)} | sha256={html.escape(instance.source_sha256[:16])}... | '
        f't_disrupt={disruption.t_disrupt} | moved={ref["optimal_num_moved_ops"]} | shift={ref["optimal_total_shift"]}</div></div>'
        f'<span class="{status_cls}">{html.escape(str(ref.get("solver_status", "OK")))} · J*={ref["optimal_objective"]}</span>'
        "</div>"
        f'<div style="margin-bottom:10px;">{svg_b}</div>'
        f"<div>{svg_r}</div>"
        '<div style="font-size:11px;color:#64748b;margin-top:6px;">Legend: shaded left zone = frozen prefix (start &lt; t_disrupt); hatched band = unavailable downtime window; amber outline = moved/added operation. Zero external CDN assets.</div>'
        "</div>"
    )


def calibrate_task_table(
    task_dir: Path | str,
    *,
    demo_outputs_dir: Path | str | None = None,
    allow_heldout_oracle: bool = False,
) -> Tuple[bool, List[List[Any]], Dict[str, Any]]:
    """Run 5-fixture calibration and return ``(all_matched, table_rows, raw_dict)``.

    Redacts oracle-derived fixture notes on held-out splits unless ``allow_heldout_oracle=True``.
    """
    spec, _, instance, _, _ = load_task_private(task_dir)
    split, is_heldout = _resolve_task_split(spec, instance.factory_id, demo_outputs_dir=demo_outputs_dir)
    redacted = is_heldout and not allow_heldout_oracle
    cal = calibrate_task(task_dir)
    raw_dict = cal.to_dict()
    raw_dict["split"] = split
    raw_dict["heldout_redacted"] = redacted
    rows: List[List[Any]] = []
    for fx_obj, fx_dict in zip(cal.fixtures, raw_dict["fixtures"]):
        is_oracle_fx = fx_obj.fixture_name != "untouched_baseline"
        note = REDACTED_PLACEHOLDER if (redacted and is_oracle_fx) else fx_obj.notes
        if redacted and is_oracle_fx:
            fx_dict["notes"] = REDACTED_PLACEHOLDER
            fx_dict["redacted"] = True
        else:
            fx_dict["redacted"] = False
        rows.append(
            [
                fx_obj.fixture_name,
                fx_obj.expected_verdict,
                fx_obj.actual_verdict,
                round(fx_obj.score, 4),
                "MATCH" if fx_obj.matched else "MISMATCH",
                note,
            ]
        )
    return cal.all_matched, rows, raw_dict


def inspect_public_workspace(task_dir: Path | str) -> Dict[str, Any]:
    """Reset a temporary workspace copy and return deterministic fingerprint + file manifest."""
    ws = TaskWorkspace(task_dir)
    try:
        fp = ws.reset()
        files = []
        for p in sorted((x for x in ws.active_dir.rglob("*") if x.is_file()), key=lambda x: x.relative_to(ws.active_dir).as_posix()):
            files.append({"path": p.relative_to(ws.active_dir).as_posix(), "size_bytes": p.stat().st_size})
        notice = (ws.active_dir / "disruption_notice.md").read_text(encoding="utf-8") if (ws.active_dir / "disruption_notice.md").is_file() else ""
        return {"fingerprint": fp, "files": files, "disruption_notice": notice}
    finally:
        ws.close()


def _zip_directory(src_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(src_dir).as_posix())
    return zip_path


def run_swap_material_upload(
    uploaded_path: Path | str,
    scenario: str = "machine_breakdown",
    seed: int = 42,
    out_root: Path | str | None = None,
) -> Dict[str, Any]:
    """Execute ``swap_material`` on an uploaded OR-Library JSP file and return Studio artifacts."""
    src = Path(uploaded_path)
    if not src.is_file() or src.stat().st_size == 0:
        raise ValueError(f"Uploaded OR-Library file is missing or empty: {src}")
    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(f"Unsupported scenario {scenario!r}; choose from {SUPPORTED_SCENARIOS}")

    work_base = Path(out_root).resolve() if out_root else Path(tempfile.mkdtemp(prefix="resched_studio_upload_"))
    work_base.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_name(src.name)
    staged_orlib = work_base / safe_name
    shutil.copyfile(src, staged_orlib)
    task_out = work_base / f"{safe_name}_{scenario}"
    if task_out.exists():
        shutil.rmtree(task_out)

    tdir, cal_dict = swap_material(staged_orlib, task_out, scenario=scenario, seed=int(seed))
    spec, ref, instance, disruption, _ = load_task_private(tdir)
    gantt_html = build_gantt_pair_html(tdir, tag=f"up_{safe_name}", allow_heldout_oracle=True)
    cal_rows = [
        [
            f["fixture_name"],
            f["expected_verdict"],
            f["actual_verdict"],
            round(float(f["score"]), 4),
            "MATCH" if f["matched"] else "MISMATCH",
            f["notes"],
        ]
        for f in cal_dict["fixtures"]
    ]
    zip_path = _zip_directory(tdir, work_base / f"{safe_name}_{scenario}.zip")
    return {
        "task_dir": str(tdir),
        "zip_path": str(zip_path),
        "summary": {
            "task_id": spec["task_id"],
            "factory_id": instance.factory_id,
            "scenario": disruption.scenario,
            "source_sha256": instance.source_sha256,
            "workspace_init_hash": compute_dir_fingerprint(tdir / "public_workspace"),
            "t_disrupt": disruption.t_disrupt,
            "optimal_objective": ref["optimal_objective"],
            "solver_status": ref["solver_status"],
            "calibration_all_matched": bool(cal_dict["all_matched"]),
        },
        "calibration_rows": cal_rows,
        "calibration": cal_dict,
        "gantt_html": gantt_html,
    }


def build_demo(
    tasks_root: Path | str = DEFAULT_TASKS_ROOT,
    *,
    demo_outputs_dir: Path | str | None = None,
    allow_heldout_oracle: bool = False,
) -> Any:
    """Build the Gradio ``Blocks`` application (requires optional ``gradio`` package)."""
    if not is_gradio_available():
        raise RuntimeError(
            "Gradio is not installed. Install it with `pip install 'gradio>=4.0'` "
            f"or open the offline zero-CDN studio at {DEFAULT_STATIC_HTML}."
        )
    import gradio as gr  # type: ignore[import-not-found]

    tasks = discover_tasks(
        tasks_root,
        demo_outputs_dir=demo_outputs_dir,
        allow_heldout_oracle=allow_heldout_oracle,
    )
    task_map = {t["dir_name"]: t["task_dir"] for t in tasks}
    task_choices = list(task_map.keys())
    default_choice = task_choices[0] if task_choices else None

    def _on_select_task(dir_name: str) -> Tuple[str, str, List[List[Any]], str]:
        td = task_map[dir_name]
        ws_info = inspect_public_workspace(td)
        gantt = build_gantt_pair_html(
            td,
            tag=f"sel_{_sanitize_name(dir_name)}",
            demo_outputs_dir=demo_outputs_dir,
            allow_heldout_oracle=allow_heldout_oracle,
        )
        all_ok, cal_rows, _ = calibrate_task_table(
            td,
            demo_outputs_dir=demo_outputs_dir,
            allow_heldout_oracle=allow_heldout_oracle,
        )
        meta = (
            f"task={dir_name} | all_matched={all_ok} | "
            f"workspace_sha256={ws_info['fingerprint']}"
        )
        return meta, gantt, cal_rows, ws_info["disruption_notice"]

    def _on_reset_ws(dir_name: str) -> str:
        td = task_map[dir_name]
        ws_info = inspect_public_workspace(td)
        file_list = ", ".join(f"{f['path']} ({f['size_bytes']}B)" for f in ws_info["files"])
        return f"Reset OK | SHA-256: {ws_info['fingerprint']} | Files: {file_list}"

    def _on_upload_swap(file_obj: Any, scenario: str, seed: int) -> Tuple[str, str, List[List[Any]], Optional[str]]:
        if file_obj is None:
            return "Please upload an OR-Library JSP instance file (e.g. la03).", "", [], None
        src_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        try:
            res = run_swap_material_upload(src_path, scenario=scenario, seed=int(seed))
        except Exception as exc:
            return f"Error running swap_material: {exc}", "", [], None
        return (
            json.dumps(res["summary"], indent=2, ensure_ascii=False),
            res["gantt_html"],
            res["calibration_rows"],
            res["zip_path"],
        )

    with gr.Blocks(title="ReschedBench Studio", css=STUDIO_CSS) as demo:
        gr.HTML(
            '<div class="rs-hero">'
            "<h1>ReschedBench Studio — ModelScope AI Open 2027 (Track 8.1)</h1>"
            "<p>Deterministic production-disruption rescheduling workspaces, 5-tier CP-SAT calibration, and 1-command OR-Library factory swapping.</p>"
            "</div>"
        )

        with gr.Tabs():
            with gr.Tab("Task Workbench"):
                with gr.Row():
                    task_dd = gr.Dropdown(
                        choices=task_choices,
                        value=default_choice,
                        label="Task Pack (tasks/)",
                        scale=3,
                    )
                    reset_btn = gr.Button("Reset Workspace (SHA-256)", variant="primary", scale=1)
                ws_status = gr.Textbox(label="Workspace Fingerprint Status", interactive=False)
                gantt_view = gr.HTML(label="Baseline vs Optimal Reference Gantt")
                cal_tbl = gr.Dataframe(
                    headers=["Fixture", "Expected", "Actual", "Score", "Match", "Notes"],
                    interactive=False,
                    label="5-Tier Automatic Calibration Matrix",
                )
                notice_box = gr.Markdown(label="Disruption Notice (public_workspace/disruption_notice.md)")

                task_dd.change(
                    fn=_on_select_task,
                    inputs=[task_dd],
                    outputs=[ws_status, gantt_view, cal_tbl, notice_box],
                )
                reset_btn.click(fn=_on_reset_ws, inputs=[task_dd], outputs=[ws_status])
                if default_choice:
                    demo.load(
                        fn=_on_select_task,
                        inputs=[task_dd],
                        outputs=[ws_status, gantt_view, cal_tbl, notice_box],
                    )

            with gr.Tab("Upload OR-Library Instance (swap-material)"):
                gr.Markdown(
                    "Upload any standard OR-Library Job-Shop Scheduling instance file (for example `la03`, "
                    "no extension or `.txt`) to synthesize a disruption task, solve hidden `S* / J*` via CP-SAT, "
                    "run 5-fixture auto-calibration, and download the generated task pack ZIP."
                )
                with gr.Row():
                    up_file = gr.File(label="OR-Library JSP Instance File", file_count="single")
                    up_scen = gr.Dropdown(
                        choices=SUPPORTED_SCENARIOS,
                        value="machine_breakdown",
                        label="Disruption Scenario",
                    )
                    up_seed = gr.Number(value=42, precision=0, label="Seed")
                run_btn = gr.Button("Run swap_material & Auto-Calibrate", variant="primary")
                up_summary = gr.Code(label="Task Summary & Provenance SHA-256", language="json")
                up_gantt = gr.HTML(label="Generated Baseline vs Optimal Reference Gantt")
                up_cal = gr.Dataframe(
                    headers=["Fixture", "Expected", "Actual", "Score", "Match", "Notes"],
                    interactive=False,
                    label="Auto-Calibration Result",
                )
                up_zip = gr.File(label="Download Generated Task Pack (.zip)")
                run_btn.click(
                    fn=_on_upload_swap,
                    inputs=[up_file, up_scen, up_seed],
                    outputs=[up_summary, up_gantt, up_cal, up_zip],
                )

            with gr.Tab("Offline Studio & CLI"):
                gr.Markdown(
                    f"""### Zero-CDN Offline Workbench
Build and open the standalone interactive HTML workbench without installing Gradio:

```bash
python studio/build_static_studio.py
```

Output path: `{DEFAULT_STATIC_HTML}`

### 1-Command Factory Swap CLI
```bash
resched-bench swap-material --orlib data/orlib_raw/la03 --out tasks/la03_breakdown --scenario machine_breakdown --seed 42
```"""
                )

    return demo


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch ReschedBench ModelScope Studio (Gradio).")
    parser.add_argument("--tasks-root", default=str(DEFAULT_TASKS_ROOT))
    parser.add_argument("--demo-outputs-dir", default=str(DEFAULT_DEMO_OUTPUTS))
    parser.add_argument(
        "--allow-heldout-oracle",
        action="store_true",
        help="Local dev only: unlock held-out reference schedules and J* in the UI.",
    )
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    if not is_gradio_available():
        msg = (
            "Optional dependency 'gradio' is not installed in this environment.\n"
            "To run the online ModelScope Studio server:\n"
            "    pip install \"gradio>=4.0\"\n"
            "    python studio/app.py\n\n"
            "To use the zero-dependency offline interactive workbench instead:\n"
            "    python studio/build_static_studio.py\n"
            f"    open {DEFAULT_STATIC_HTML}\n"
        )
        print(msg, file=sys.stderr)
        sys.exit(1)

    app = build_demo(
        tasks_root=args.tasks_root,
        demo_outputs_dir=args.demo_outputs_dir,
        allow_heldout_oracle=args.allow_heldout_oracle,
    )
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


# ModelScope Studio auto-loader hook: only constructed when Gradio is available.
demo = build_demo() if is_gradio_available() else None


if __name__ == "__main__":
    main()
