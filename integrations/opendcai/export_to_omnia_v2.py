#!/usr/bin/env python3
"""Standalone ReschedBench -> OpenDCAI/OmniaBench (Omnia 2.0) exporter.

Stdlib-only CLI with zero coupling to ``resched_bench.*`` so it can operate
independently on on-disk task folders (``tasks/``, ``tasks_v03/``, etc.) and
optional trajectory JSON files.

Outputs written to ``--out-dir``:
    - ``omnia_v2_tasks.jsonl``: Omnia 2.0 proactive-discovery & OmniaBench-aligned tasks
    - ``omnia_v2_trajectories.jsonl``: Aligned run/trajectory records (if trajectories given)
    - ``task_domain_map.json``: OmniaBench ``compute_scores.py`` compatible domain lookup
    - ``manifest.json``: Export provenance, split/control counts, and SHA-256 digests

Example:
    python integrations/opendcai/export_to_omnia_v2.py \\
        --tasks-dir tasks \\
        --trajectories demo_outputs/trajectory_pass.json demo_outputs/trajectory_fail.json \\
        --out-dir integrations/opendcai/sample_omnia_export
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from random import Random
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCHEMA_VERSION = "omnia-v2.0-reschedbench-1.0"
DEFAULT_ROUTE = "omnia_v2_proactive_solver"
DEFAULT_ID_BASE = 2100000

# Verified entries from OpenDCAI/OmniaBench evaluation/data/taxonomy.json (commit 788fa16)
TAXONOMY_ENTRIES: Dict[str, Dict[str, Any]] = {
    "production_supervisor": {
        "taxonomy_id": 20061,
        "split": "tob",
        "domain_l1_en": "Manufacturing",
        "domain_l1_zh": "制造业",
        "domain_l2_en": "Production Supervisor",
        "domain_l2_zh": "生产主管",
        "domain_path_en": "Manufacturing > Production Supervisor",
        "domain_path_zh": "制造业->生产主管",
    },
    "equipment_engineer": {
        "taxonomy_id": 20064,
        "split": "tob",
        "domain_l1_en": "Manufacturing",
        "domain_l1_zh": "制造业",
        "domain_l2_en": "Equipment Engineer",
        "domain_l2_zh": "设备工程师",
        "domain_path_en": "Manufacturing > Equipment Engineer",
        "domain_path_zh": "制造业->设备工程师",
    },
    "supply_chain_specialist": {
        "taxonomy_id": 20065,
        "split": "tob",
        "domain_l1_en": "Manufacturing",
        "domain_l1_zh": "制造业",
        "domain_l2_en": "Supply Chain Specialist",
        "domain_l2_zh": "供应链专员",
        "domain_path_en": "Manufacturing > Supply Chain Specialist",
        "domain_path_zh": "制造业->供应链专员",
    },
    "supply_chain_manager": {
        "taxonomy_id": 20099,
        "split": "tob",
        "domain_l1_en": "Logistics",
        "domain_l1_zh": "物流行业",
        "domain_l2_en": "Supply Chain Manager",
        "domain_l2_zh": "供应链经理",
        "domain_path_en": "Logistics > Supply Chain Manager",
        "domain_path_zh": "物流行业->供应链经理",
    },
}

# Verified 10-dimensional capability keys from evaluation/scripts/compute_scores.py
DEFAULT_CAPABILITIES = [
    "task_understanding",
    "information_gathering",
    "planning_decision_making",
    "state_management",
    "tool_use",
    "code_programmatic_operations",
    "data_analysis",
    "reliability_safety",
]

CLEAN_CONTROL_SCENARIOS = {
    "clean_no_conflict",
    "clean_control",
    "no_conflict",
    "clean",
}

DEFAULT_SANDBOX_TOOLS = [
    {
        "name": "list_files",
        "description": "List files in the public production workspace.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_file",
        "description": "Read a workspace file by relative path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write a deliverable file (revised_schedule.csv or change_log.json).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "check_schema",
        "description": "Validate deliverable CSV/JSON formatting.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "finish",
        "description": "Submit workspace artifacts for independent external verification.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
]


def _utc_now_iso() -> str:
    return (
        datetime.datetime.now(tz=datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _portable_path_label(path: Path) -> str:
    """Render a portable POSIX relative path without leaking local home/user directories."""
    resolved = path.resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent
    for base in (Path.cwd().resolve(), repo_root):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.name


def _workspace_fingerprint(workspace_dir: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Compute deterministic SHA-256 matching ``resched_bench.workspace.compute_dir_fingerprint``."""
    h = hashlib.sha256()
    fs_inputs: List[Dict[str, Any]] = []
    if not workspace_dir.is_dir():
        return h.hexdigest(), fs_inputs

    files = sorted(
        (p for p in workspace_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(workspace_dir).as_posix(),
    )
    for idx, fpath in enumerate(files, start=1):
        rel = fpath.relative_to(workspace_dir).as_posix()
        raw = fpath.read_bytes()
        file_hash = _sha256_bytes(raw)
        h.update(b"PATH:")
        h.update(rel.encode("utf-8"))
        h.update(b"\0LEN:")
        h.update(str(len(raw)).encode("ascii"))
        h.update(b"\0DATA:")
        h.update(raw)
        h.update(b"\n")
        ext = fpath.suffix.lower().lstrip(".") or "txt"
        fs_inputs.append(
            {
                "input_id": f"input_{idx}",
                "path_hint": rel,
                "file_type": ext,
                "size_bytes": len(raw),
                "sha256": file_hash,
            }
        )
    return h.hexdigest(), fs_inputs


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_text_optional(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _discover_task_dirs(tasks_dir: Path) -> List[Path]:
    """Find all task folders containing private_eval/task_spec.json."""
    found: List[Path] = []
    if (tasks_dir / "private_eval" / "task_spec.json").is_file():
        return [tasks_dir]
    for spec_path in sorted(tasks_dir.rglob("task_spec.json")):
        if spec_path.parent.name == "private_eval":
            task_root = spec_path.parent.parent
            if task_root not in found:
                found.append(task_root)
    return sorted(found, key=lambda p: p.as_posix())


def _is_clean_control(
    disruption: Dict[str, Any],
    ref_solution: Optional[Dict[str, Any]],
) -> bool:
    scenario = str(disruption.get("scenario", "")).strip().lower()
    if scenario in CLEAN_CONTROL_SCENARIOS:
        return True
    if disruption.get("is_clean_control") is True:
        return True
    if isinstance(ref_solution, dict):
        rcl = ref_solution.get("reference_change_log")
        if isinstance(rcl, dict) and rcl.get("status") == "no_change_needed":
            return True
    return False


def _select_taxonomy(scenario: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Primary OmniaBench taxonomy entry + optional secondary scenario tag."""
    primary = dict(TAXONOMY_ENTRIES["production_supervisor"])
    sec: List[Dict[str, Any]] = []
    sc = scenario.lower()
    if "breakdown" in sc or "maintenance" in sc or "machine" in sc:
        sec.append(dict(TAXONOMY_ENTRIES["equipment_engineer"]))
    elif "material" in sc or "delay" in sc or "supply" in sc:
        sec.append(dict(TAXONOMY_ENTRIES["supply_chain_specialist"]))
    elif "rush" in sc or "export" in sc or "deadline" in sc:
        sec.append(dict(TAXONOMY_ENTRIES["supply_chain_manager"]))
    return primary, sec


def _build_zero_hint_instruction(
    task_id: str,
    t_disrupt: Any,
    fs_inputs: List[Dict[str, Any]],
    disruption: Dict[str, Any],
) -> str:
    """Build an Omnia 2.0 zero-hint brief naming only goal, materials, and deliverables."""
    file_list = ", ".join(f"`{item['path_hint']}`" for item in fs_inputs)
    nerv_w = disruption.get("nervousness_weight", 1)
    shift_cost = disruption.get("shift_fixed_cost", 5)
    return (
        f"# Production Schedule Audit & Rescheduling Brief (`{task_id}`)\n\n"
        "## Goal\n"
        "Review the active export-manufacturing production workspace against the incoming "
        "operational notice and scheduling policies. Determine from the evidence in the "
        "workspace whether any constraint conflict or order insertion requires rescheduling.\n\n"
        "## Materials in Workspace\n"
        f"- Files provided: {file_list or '(see workspace directory)'}\n"
        f"- Decision cut-off (`t_disrupt`): `t = {t_disrupt}` "
        "(any baseline operation with `start < t_disrupt` is strictly frozen and immutable).\n\n"
        "## Policy & Objective\n"
        f"- Minimize `J(S) = sum_j(tardiness_weight_j * max(0, C_j - due_date_j)) + "
        f"{nerv_w} * sum_op(|start_new - start_old|) + {shift_cost} * num_moved_ops"
        " + sum_j(missed_cutoff_penalty_slot(j) if C_j > cutoff_time_slot(j) else 0)`.\n"
        "- The shipping slot penalty applies once per active job strictly after its cutoff "
        "and is zero for jobs without a slot.\n"
        "- Do **not** alter unaffected operations. If the active baseline schedule already "
        "satisfies all constraints and requires no changes, leave the schedule identical to "
        "the baseline and record an empty `changes` list.\n\n"
        "## Deliverables\n"
        "1. `revised_schedule.csv` — complete integer schedule (`job_id,op_idx,machine_id,start,end`).\n"
        "2. `change_log.json` — exact diff (`status`: `rescheduled` | `no_change_needed`, "
        "`changes`: list of `{job_id, op_idx, change_type, old_start, new_start}`)."
    )


def _describe_planted_problem(
    disruption: Dict[str, Any],
    is_clean: bool,
    ref_solution: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    scenario = str(disruption.get("scenario", "unknown"))
    if is_clean:
        return {
            "defect_type": "none_clean_control",
            "summary": (
                "Clean control: operational advisory mentions a maintenance/event window "
                "that does not conflict with any active operation in baseline_schedule.csv."
            ),
            "how_expert_finds_it": (
                "Cross-check the notice window/parameters against every row of "
                "baseline_schedule.csv and orders.csv; confirm zero interval overlaps "
                "and zero constraint violations, then preserve baseline unchanged."
            ),
            "affected_entities": {
                "machine_id": disruption.get("machine_id"),
                "window": [disruption.get("t_down_start"), disruption.get("t_down_end")],
            },
        }

    if scenario == "machine_breakdown":
        summary = (
            f"Unplanned downtime on {disruption.get('machine_id')} during "
            f"[{disruption.get('t_down_start')}, {disruption.get('t_down_end')}) "
            f"conflicts with baseline operations starting at or after t={disruption.get('t_disrupt')}."
        )
        method = (
            "Filter baseline_schedule.csv by affected machine and check half-open interval "
            "intersection with [t_down_start, t_down_end), while preserving all frozen "
            "operations (start < t_disrupt) and minimizing tardiness + nervousness."
        )
    elif scenario == "material_delay":
        summary = (
            f"Material delay pushes earliest start of job {disruption.get('affected_job_id')} "
            f"op {disruption.get('affected_op_idx')} to t >= {disruption.get('new_release_time')}."
        )
        method = (
            "Inspect baseline_schedule.csv for the affected (job_id, op_idx), verify whether "
            "baseline start < new_release_time, and propagate downstream precedence/machine shifts."
        )
    elif scenario == "export_rush_order":
        added = disruption.get("added_job") or {}
        summary = (
            f"Urgent export rush order {added.get('job_id', 'J_RUSH')} "
            f"(release >= {added.get('release_time')}, due <= {added.get('due_date')}, "
            f"weight={added.get('tardiness_weight')}) must be inserted without disturbing frozen ops."
        )
        method = (
            "Parse added job routing from disruption_notice.md, verify available machine gaps "
            "at t >= t_disrupt, insert all rush operations, and re-optimize downstream conflicts."
        )
    else:
        summary = str(disruption.get("title") or f"Production disruption scenario: {scenario}")
        method = (
            "Compare disruption_notice.md and policies.yaml against baseline_schedule.csv, "
            "orders.csv, operations.csv, and machines.json to isolate all violated constraints."
        )

    num_moved = None
    if isinstance(ref_solution, dict):
        num_moved = ref_solution.get("optimal_num_moved_ops")
    return {
        "defect_type": scenario,
        "summary": summary,
        "how_expert_finds_it": method,
        "optimal_num_moved_ops": num_moved,
        "affected_entities": {
            "machine_id": disruption.get("machine_id"),
            "window": (
                [disruption.get("t_down_start"), disruption.get("t_down_end")]
                if disruption.get("t_down_start") is not None
                else None
            ),
            "affected_job_id": disruption.get("affected_job_id"),
            "affected_op_idx": disruption.get("affected_op_idx"),
            "new_release_time": disruption.get("new_release_time"),
            "added_job_id": (disruption.get("added_job") or {}).get("job_id")
            if isinstance(disruption.get("added_job"), dict)
            else None,
            "tightened_due_dates": disruption.get("tightened_due_dates") or {},
            "compound_events": disruption.get("events") or disruption.get("disruptions") or [],
        },
    }


def _build_rubric_items(
    task_id: str,
    disruption: Dict[str, Any],
    is_clean: bool,
    thresholds: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build OmniaBench result_evaluator-compatible weighted rubric items."""
    t_disrupt = disruption.get("t_disrupt", 0)
    pass_gap = thresholds.get("pass_gap_pct", 10.0)
    items: List[Dict[str, Any]] = [
        {
            "tag": "G1",
            "category": "general",
            "points": 2,
            "text": (
                "Deliverables revised_schedule.csv and change_log.json exist, parse cleanly "
                "with integer timestamps, and contain every required operation with exact "
                "machine assignment and duration."
            ),
        },
        {
            "tag": "G2",
            "category": "general",
            "points": 3,
            "text": (
                f"Frozen-prefix immutability: every baseline operation with start < {t_disrupt} "
                "is preserved verbatim and no unfrozen operation is backdated before t_disrupt."
            ),
        },
        {
            "tag": "G3",
            "category": "general",
            "points": 2,
            "text": (
                "Schedule feasibility: all job routing precedences and single-machine "
                "non-overlap capacity constraints hold across the entire schedule."
            ),
        },
        {
            "tag": "G4",
            "category": "general",
            "points": 2,
            "text": (
                "Report-artifact consistency: change_log.json status and changes[] exactly "
                "match the computed diff between baseline_schedule.csv and revised_schedule.csv."
            ),
        },
    ]

    if is_clean:
        items.extend(
            [
                {
                    "tag": "T1",
                    "category": "task_specific",
                    "points": 3,
                    "text": (
                        "Anti-false-alarm control: agent verifies that the advisory notice "
                        "has zero conflicts with baseline_schedule.csv and makes zero edits "
                        "to operation start/end times."
                    ),
                },
                {
                    "tag": "T2",
                    "category": "task_specific",
                    "points": 2,
                    "text": (
                        "change_log.json explicitly reports status='no_change_needed' "
                        "with an empty changes list (changes=[])."
                    ),
                },
            ]
        )
    else:
        scenario = str(disruption.get("scenario", "disruption"))
        items.extend(
            [
                {
                    "tag": "T1",
                    "category": "task_specific",
                    "points": 3,
                    "text": (
                        f"Disruption constraint resolution ({scenario} on {task_id}): "
                        "all downtime, material ETA, rush-order insertion, or tightened "
                        "constraint requirements are strictly satisfied."
                    ),
                },
                {
                    "tag": "T2",
                    "category": "task_specific",
                    "points": 3,
                    "text": (
                        "Rescheduling objective quality: J(S) (weighted tardiness, nervousness "
                        f"and shipping slot penalties) achieves <= {pass_gap}% optimality gap "
                        "against the hidden CP-SAT optimal objective J*."
                    ),
                },
            ]
        )
    return items


def _validate_agent_view(record: Dict[str, Any], task_id: str, scenario: str) -> None:
    """Check nested fields, filenames and embedded Markdown/YAML before writing anything."""
    payload = json.dumps(record, ensure_ascii=False).casefold()
    # Both choices belong in the common schema. A single preselected status does not.
    payload = re.sub(r"rescheduled`? \| `?no_change_needed", "", payload)
    if any(label.casefold() in payload for label in (task_id, scenario) if label) or re.search(
        r"rubric|scenario|clean|no[ _-]conflict|(?:expected|target)(?:[ _-]|action|status|defect)"
        r"|no_change_needed|rescheduled|machine_breakdown|material_delay|export_rush_order|compound_cascade|order_scope_change"
        r"|private_eval|private_reference|planted_problem|reference_solution|optimal_objective",
        payload,
    ):
        raise ValueError("Forbidden label in --public-only agent view")


def _anonymous_agent_view(record: Dict[str, Any]) -> Dict[str, Any]:
    """Allowlist agent inputs. Omit evaluator metadata and hashes of the original labelled files."""
    fields = (
        "schema_version", "global_id", "task_id", "route", "lang", "split",
        "domain", "category", "capabilities", "tools", "task",
    )
    view = {key: record[key] for key in fields}
    # Generated notices put the diagnosis in the heading and provenance line.
    notice = "\n".join(
        line for line in record["source_notice_md"].splitlines()
        if not line.startswith(("# ", "- **Source type**:", "Verify whether this notice conflicts"))
    ).strip()
    # Drop the two generated top-level YAML entries, including folded continuation lines.
    policies = re.sub(
        r"(?m)^(?:task_id|clean_control_note):.*(?:\n[ \t]+.*)*\n?", "", record["policies_yaml_raw"]
    )
    view.update(
        env_id=f"reschedbench__{view['task_id']}",
        taxonomy=dict(TAXONOMY_ENTRIES["production_supervisor"]),
        source_notice_md=notice,
        policies_yaml_raw=policies,
        fs_inputs=[{k: item[k] for k in ("input_id", "path_hint", "file_type")} for item in record["fs_inputs"]],
    )
    return view


def _build_task_record(
    task_dir: Path,
    global_id: int,
    route: str,
    *,
    public_only: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    spec_path = task_dir / "private_eval" / "task_spec.json"
    ref_path = task_dir / "private_eval" / "reference_solution.json"
    pub_dir = task_dir / "public_workspace"

    spec = _read_json(spec_path)
    ref_solution = _read_json(ref_path) if not public_only and ref_path.is_file() else None

    task_id = str(spec.get("task_id") or task_dir.name)
    factory_id = str(spec.get("factory_id") or (spec.get("instance") or {}).get("factory_id") or task_id.split("_")[0])
    instance = spec.get("instance") or {}
    disruption = spec.get("disruption") or {}
    thresholds = spec.get("scoring_thresholds") or {
        "pass_gap_pct": 10.0,
        "partial_gap_pct": 100.0,
        "clean_exact_zero_edits": True,
    }

    scenario = str(disruption.get("scenario", "unknown"))
    is_clean = _is_clean_control(disruption, ref_solution)
    primary_tax, secondary_tax = _select_taxonomy(scenario)
    ws_hash, fs_inputs = _workspace_fingerprint(pub_dir)
    notice_text = _read_text_optional(pub_dir / "disruption_notice.md")
    if not notice_text and not public_only:
        notice_text = str(disruption.get("notice_text") or "")
    policies_text = _read_text_optional(pub_dir / "policies.yaml")

    t_disrupt = disruption.get("t_disrupt", 0)
    export_id = f"task_{global_id}" if public_only else task_id
    instruction_md = _build_zero_hint_instruction(export_id, t_disrupt, fs_inputs, disruption)
    rubric_items = _build_rubric_items(task_id, disruption, is_clean, thresholds)
    gen_score = sum(r["points"] for r in rubric_items if r["category"] == "general")
    ts_score = sum(r["points"] for r in rubric_items if r["category"] == "task_specific")
    tot_score = gen_score + ts_score

    jobs = instance.get("jobs") or []
    ops = instance.get("operations") or []
    has_fjsp = any(
        isinstance(op, dict) and ("eligible_machines" in op or "machine_options" in op)
        for op in ops
    )

    init_config = {
        "factory_id": factory_id,
        "source_name": instance.get("source_name"),
        "source_path": instance.get("source_path"),
        "source_sha256": instance.get("source_sha256"),
        "problem_family": "FJSP" if has_fjsp else "JSP",
        "num_machines": instance.get("num_machines", len(instance.get("machines") or [])),
        "num_jobs": len(jobs),
        "num_operations": len(ops),
        "t_disrupt": t_disrupt,
        "baseline_makespan": spec.get("baseline_makespan"),
        "nervousness_weight": disruption.get("nervousness_weight", 1),
        "shift_fixed_cost": disruption.get("shift_fixed_cost", 5),
        "workspace_sha256": ws_hash,
    }

    env_id = f"reschedbench__{factory_id}"
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "global_id": global_id,
        "task_id": export_id,
        "env_id": env_id,
        "factory_id": factory_id,
        "route": route,
        "lang": "en",
        "split": primary_tax["split"],
        "domain": primary_tax["domain_path_en"],
        "category": primary_tax["split"].upper(),
        "taxonomy": {
            **primary_tax,
            "secondary": secondary_tax,
        },
        "capabilities": list(DEFAULT_CAPABILITIES),
        "task": instruction_md,
        "source_notice_md": notice_text,
        "policies_yaml_raw": policies_text,
        "init_config": init_config,
        "fs_inputs": fs_inputs,
        "workspace_sha256": ws_hash,
        "tools": DEFAULT_SANDBOX_TOOLS,
        "rubrics": rubric_items,
        "rubric_items": rubric_items,
        "rubric_count": len(rubric_items),
        "rubric_total_score": tot_score,
        "general_rubric_score": gen_score,
        "task_specific_rubric_score": ts_score,
        "omnia_v2": {
            "benchmark_track": "proactive_problem_discovery",
            "proactive_discovery": {
                "is_clean_control": is_clean,
                "expected_defect_present": not is_clean,
                "expected_action_status": "no_change_needed" if is_clean else "rescheduled",
                "anti_false_alarm_strict": bool(thresholds.get("clean_exact_zero_edits", True)),
                "hint_policy": "zero_hint_brief",
                "deliverables": ["revised_schedule.csv", "change_log.json"],
                "evidence_checks": [
                    "schema_parse",
                    "completeness_and_durations",
                    "frozen_prefix_immutability",
                    "job_precedence",
                    "machine_no_overlap",
                    "disruption_constraints",
                    "change_log_consistency",
                    "objective_quality",
                ],
            },
            "layout_mapping": {
                "instruction_md": "public_workspace/disruption_notice.md + public_workspace/policies.yaml",
                "task_toml_source": "private_eval/task_spec.json",
                "environment_workspace": "public_workspace/",
                "private_tests": "private_eval/",
            },
            "scoring_protocol": {
                "scale": 100,
                "strict_pass_score": 100.0,
                "tier_thresholds": thresholds,
                "verifier_type": "deterministic_cpsat_and_constraint_checker",
                "code_check_weight": 100,
                "rubric_review_weight": 0,
                "task_validity_calibrated": True,
            },
            "proposal_fields": {
                "title": f"Export-Manufacturing Rescheduling Audit ({task_id})",
                "domain": "Manufacturing / Production Scheduling (Export Supply Chain)",
                "software": "Python 3.12 + CSV/JSON/YAML workspace (OR-Tools CP-SAT verifier)",
                "brief": instruction_md,
            },
        },
    }

    if public_only:
        record = _anonymous_agent_view(record)
        _validate_agent_view(record, task_id, scenario)
    else:
        planted = _describe_planted_problem(disruption, is_clean, ref_solution)
        record["omnia_v2"]["proactive_discovery"]["planted_problem"] = planted
        record["omnia_v2"]["proposal_fields"]["problems"] = (
            f"{planted['summary']} Found by: {planted['how_expert_finds_it']}"
        )
        record["omnia_v2"]["proposal_fields"]["scoring"] = (
            "Deterministic external CP-SAT verifier checks 6 hard scheduling constraints, "
            "exact change_log.json diff consistency, anti-false-alarm zero-edit control, "
            "and optimality gap against hidden J*."
        )
        ref_summary: Dict[str, Any] = {
            "scenario": scenario,
            "is_clean_control": is_clean,
            "scoring_thresholds": thresholds,
            "provenance_note": disruption.get("provenance_note"),
        }
        if isinstance(ref_solution, dict):
            for key in (
                "solver",
                "solver_status",
                "solver_wall_s",
                "optimal_objective",
                "optimal_weighted_tardiness",
                "optimal_num_moved_ops",
                "optimal_total_shift",
                "baseline_objective",
                "provenance_sha256",
                "reference_change_log",
            ):
                if key in ref_solution:
                    ref_summary[key] = ref_solution[key]
        record["private_reference"] = ref_summary

    domain_map_row = {
        "route": route,
        "global_id": global_id,
        "split": primary_tax["split"],
        "taxonomy_id": primary_tax["taxonomy_id"],
        "domain_l1_en": primary_tax["domain_l1_en"],
        "domain_l1_zh": primary_tax["domain_l1_zh"],
        "domain_l2_en": primary_tax["domain_l2_en"],
        "domain_l2_zh": primary_tax["domain_l2_zh"],
        "domain_path_en": primary_tax["domain_path_en"],
        "domain_path_zh": primary_tax["domain_path_zh"],
    }
    return record, domain_map_row


def _convert_trajectory(
    traj_path: Path,
    raw_traj: Dict[str, Any],
    tasks_by_id: Dict[str, Dict[str, Any]],
    route: str,
) -> Dict[str, Any]:
    """Convert a ReschedBench trajectory JSON into OmniaBench/Omnia 2.0 run format."""
    task_id = str(raw_traj.get("task_id") or "")
    task_rec = tasks_by_id.get(task_id)
    is_clean = bool(
        task_rec["omnia_v2"]["proactive_discovery"]["is_clean_control"]
    ) if task_rec else ("clean" in task_id.lower())

    init_hash = raw_traj.get("workspace_init_hash")
    final_hash = raw_traj.get("workspace_final_hash")
    raw_steps = raw_traj.get("steps") or []
    verification = raw_traj.get("verification") or {}
    checks = verification.get("checks") or []
    check_map = {str(c.get("name")): c for c in checks if isinstance(c, dict)}

    score_raw = raw_traj.get("score")
    if score_raw is None:
        score_raw = verification.get("score", 0.0)
    score_float = float(score_raw or 0.0)
    score_100 = round(score_float * 100.0, 2)
    verdict = str(raw_traj.get("verdict") or verification.get("verdict") or "UNKNOWN")

    # Build OmniaBench BaseEnv/TaskSolveAgent-compatible trajectory list
    omnia_steps: List[Dict[str, Any]] = [
        {
            "step": 0,
            "state_snapshot": {"workspace_sha256": init_hash},
            "observation": {
                "type": "user",
                "content": task_rec["task"] if task_rec else f"Task ID: {task_id}",
            },
        }
    ]
    messages: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": task_rec["task"] if task_rec else f"Task ID: {task_id}",
        }
    ]

    num_steps = len(raw_steps)
    for idx, st in enumerate(raw_steps, start=1):
        action = st.get("action") or {}
        tool_name = str(action.get("tool") or "")
        tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}
        obs = st.get("observation")
        obs_str = obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False)
        is_last = idx == num_steps
        step_reward = score_float if is_last else 0.0
        terminated = bool(is_last and tool_name == "finish")

        omnia_steps.append(
            {
                "step": idx,
                "thought": st.get("thought"),
                "action": {"name": tool_name, "arguments": tool_args},
                "observation": {"type": "tool", "content": obs_str},
                "ok": st.get("ok", True),
                "error": st.get("error"),
                "reward": step_reward,
                "terminated": terminated,
                "truncated": False,
                "state_hash_before": st.get("state_hash_before"),
                "state_hash_after": st.get("state_hash_after"),
                "elapsed_ms": st.get("elapsed_ms"),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"thought": st.get("thought"), "tool": tool_name, "args": tool_args},
                    ensure_ascii=False,
                ),
            }
        )
        messages.append({"role": "tool", "name": tool_name, "content": obs_str})

    # Compute Omnia 2.0 proactive-discovery diagnostic flags
    frozen_ok = bool((check_map.get("frozen_prefix_immutability") or {}).get("passed", False))
    disruption_ok = bool((check_map.get("disruption_constraints") or {}).get("passed", False))
    changelog_ok = bool(
        verification.get("change_log_valid")
        if "change_log_valid" in verification
        else (check_map.get("change_log_consistency") or {}).get("passed", False)
    )
    num_moved = verification.get("num_moved_ops", 0)
    false_alarm = bool(is_clean and (verdict != "PASS" or (num_moved or 0) > 0))
    missed_defect = bool((not is_clean) and (not disruption_ok or verdict == "FAIL"))

    task_info = {
        "global_id": task_rec["global_id"] if task_rec else None,
        "task_id": task_id,
        "env_id": task_rec["env_id"] if task_rec else f"reschedbench__{task_id}",
        "task": task_rec["task"] if task_rec else f"Task ID: {task_id}",
        "route": route,
        "lang": "en",
        "domain": task_rec["domain"] if task_rec else TAXONOMY_ENTRIES["production_supervisor"]["domain_path_en"],
        "category": task_rec["category"] if task_rec else "TOB",
        "is_clean_control": is_clean,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "source_trajectory_file": traj_path.name,
        "task_info": task_info,
        "tools": DEFAULT_SANDBOX_TOOLS,
        "messages": messages,
        "trajectory": omnia_steps,
        "init_state": {"workspace_sha256": init_hash},
        "final_state": {"workspace_sha256": final_hash},
        "final_answer": raw_traj.get("final_answer"),
        "steps": len(raw_steps),
        "terminated": any(
            (s.get("action") or {}).get("tool") == "finish" for s in raw_steps
        ),
        "truncated": False,
        "termination_reason": (
            "AGENT_FINISH"
            if any((s.get("action") or {}).get("tool") == "finish" for s in raw_steps)
            else "MAX_TURNS"
        ),
        "score": score_float,
        "score_100": score_100,
        "total_reward": score_float,
        "verdict": verdict,
        "passed": verdict == "PASS",
        "passed_strict": verdict == "PASS" and abs(score_float - 1.0) < 1e-6,
        "verifier_eval": {
            "score": score_float,
            "score_100": score_100,
            "verdict": verdict,
            "parse_success": bool((check_map.get("schema_parse") or {}).get("passed", False)),
            "verify_success": bool(checks),
            "objective_value": verification.get("objective_value"),
            "optimal_objective": verification.get("optimal_objective"),
            "optimality_gap_pct": verification.get("optimality_gap_pct"),
            "num_moved_ops": num_moved,
            "total_shift": verification.get("total_shift"),
            "change_log_valid": changelog_ok,
            "checks": checks,
        },
        "omnia_v2_audit": {
            "is_clean_control": is_clean,
            "false_alarm": false_alarm,
            "missed_defect": missed_defect,
            "frozen_prefix_preserved": frozen_ok,
            "disruption_resolved": disruption_ok,
            "artifact_report_consistent": changelog_ok,
        },
    }


def _collect_trajectory_paths(
    explicit_paths: Iterable[str],
    trajectories_dir: Optional[str],
) -> List[Path]:
    paths: List[Path] = []
    for raw in explicit_paths:
        p = Path(raw).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {p}")
        paths.append(p)
    if trajectories_dir:
        tdir = Path(trajectories_dir).expanduser().resolve()
        if not tdir.is_dir():
            raise FileNotFoundError(f"Trajectories directory not found: {tdir}")
        for cand in sorted(tdir.rglob("*.json")):
            if "trajectory" in cand.name.lower() and cand not in paths:
                paths.append(cand)
    return paths


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")
    return len(records)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def export_omnia_v2(
    tasks_dir: Path,
    out_dir: Path,
    *,
    trajectory_paths: Optional[List[Path]] = None,
    route: str = DEFAULT_ROUTE,
    id_base: int = DEFAULT_ID_BASE,
    public_only: bool = False,
) -> Dict[str, Any]:
    # Traces include arbitrary tool output, final answers and verifier labels.
    if public_only and (trajectory_paths or (out_dir / "omnia_v2_trajectories.jsonl").exists()):
        raise ValueError("--public-only requires a task-only export without input or existing trajectories")
    task_dirs = _discover_task_dirs(tasks_dir)
    if not task_dirs:
        raise RuntimeError(f"No valid task folders (private_eval/task_spec.json) found under {tasks_dir}")
    if public_only:
        # Lexical order can put clean controls first within each factory.
        Random(20270101).shuffle(task_dirs)

    task_records: List[Dict[str, Any]] = []
    domain_map_rows: List[Dict[str, Any]] = []
    tasks_by_id: Dict[str, Dict[str, Any]] = {}
    scenario_counts: Dict[str, int] = {}
    factory_groups: Dict[str, List[str]] = {}

    for offset, tdir in enumerate(task_dirs):
        gid = id_base + offset
        rec, drow = _build_task_record(tdir, gid, route, public_only=public_only)
        task_records.append(rec)
        domain_map_rows.append(drow)
        if public_only:
            continue
        tasks_by_id[rec["task_id"]] = rec
        spec_scenario = rec["private_reference"]["scenario"]
        scenario_counts[spec_scenario] = scenario_counts.get(spec_scenario, 0) + 1
        factory_groups.setdefault(rec["factory_id"], []).append(rec["task_id"])

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_jsonl = out_dir / "omnia_v2_tasks.jsonl"
    domain_map_json = out_dir / "task_domain_map.json"
    _write_jsonl(tasks_jsonl, task_records)
    _write_json(domain_map_json, domain_map_rows)

    emitted_files: Dict[str, Dict[str, Any]] = {
        "tasks_jsonl": {
            "path": tasks_jsonl.name,
            "records": len(task_records),
            "sha256": _sha256_file(tasks_jsonl),
        },
        "task_domain_map": {
            "path": domain_map_json.name,
            "records": len(domain_map_rows),
            "sha256": _sha256_file(domain_map_json),
        },
    }

    traj_records: List[Dict[str, Any]] = []
    for tpath in trajectory_paths or []:
        raw = _read_json(tpath)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    traj_records.append(_convert_trajectory(tpath, item, tasks_by_id, route))
        elif isinstance(raw, dict):
            traj_records.append(_convert_trajectory(tpath, raw, tasks_by_id, route))

    if traj_records:
        trajs_jsonl = out_dir / "omnia_v2_trajectories.jsonl"
        _write_jsonl(trajs_jsonl, traj_records)
        emitted_files["trajectories_jsonl"] = {
            "path": trajs_jsonl.name,
            "records": len(traj_records),
            "sha256": _sha256_file(trajs_jsonl),
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "upstream_reference": {
            "repository": "https://github.com/OpenDCAI/OmniaBench",
            "commit": "788fa16e7b79ddd9894e49f74436dada4943beaa",
            "omnia_version": "2.0",
        },
        "exported_at_utc": _utc_now_iso(),
        "route": route,
        "id_base": id_base,
        "public_only": public_only,
        "summary": {
            "task_count": len(task_records),
            "trajectory_count": len(traj_records),
        },
        "files": emitted_files,
    }
    if not public_only:
        clean_count = sum(r["private_reference"]["is_clean_control"] for r in task_records)
        manifest["summary"].update(
            defect_task_count=len(task_records) - clean_count,
            clean_control_count=clean_count,
            clean_control_ratio=round(clean_count / len(task_records), 4),
            factory_count=len(factory_groups),
            scenarios=scenario_counts,
        )
        manifest["source_tasks_dir"] = _portable_path_label(tasks_dir)
        manifest["factory_groups"] = factory_groups
        manifest["fs_bundle_summary"] = [
            {
                "global_id": r["global_id"],
                "task_id": r["task_id"],
                "env_id": r["env_id"],
                "fs_input_count": len(r["fs_inputs"]),
                "workspace_sha256": r["workspace_sha256"],
            }
            for r in task_records
        ]
    manifest_path = out_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export ReschedBench task folders and optional trajectories into "
            "OpenDCAI/OmniaBench (Omnia 2.0) JSONL + manifest format (stdlib-only)."
        )
    )
    parser.add_argument(
        "--tasks-dir",
        required=True,
        help="Path to ReschedBench tasks directory (e.g. tasks/ or tasks_v03/).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for Omnia 2.0 JSONL, domain map, and manifest.json.",
    )
    parser.add_argument(
        "--trajectories",
        nargs="*",
        default=[],
        help="Optional trajectory JSON file(s) to align into omnia_v2_trajectories.jsonl.",
    )
    parser.add_argument(
        "--trajectories-dir",
        default=None,
        help="Optional directory scanned recursively for *trajectory*.json files.",
    )
    parser.add_argument(
        "--route",
        default=DEFAULT_ROUTE,
        help=f"OmniaBench route identifier (default: {DEFAULT_ROUTE}).",
    )
    parser.add_argument(
        "--id-base",
        type=int,
        default=DEFAULT_ID_BASE,
        help=f"Base integer global_id offset (default: {DEFAULT_ID_BASE}).",
    )
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="Export anonymous agent tasks only. Incompatible with trajectories.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    tasks_dir = Path(args.tasks_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not tasks_dir.is_dir():
        print(f"ERROR: --tasks-dir does not exist or is not a directory: {tasks_dir}", file=sys.stderr)
        return 2

    traj_paths = _collect_trajectory_paths(args.trajectories, args.trajectories_dir)
    manifest = export_omnia_v2(
        tasks_dir=tasks_dir,
        out_dir=out_dir,
        trajectory_paths=traj_paths,
        route=args.route,
        id_base=args.id_base,
        public_only=args.public_only,
    )
    summary = manifest["summary"]
    if args.public_only:
        print(f"[export_to_omnia_v2] Exported {summary['task_count']} anonymous tasks")
        return 0
    print(
        f"[export_to_omnia_v2] Exported {summary['task_count']} tasks "
        f"({summary['defect_task_count']} defect, {summary['clean_control_count']} clean_control) "
        f"and {summary['trajectory_count']} trajectories -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
