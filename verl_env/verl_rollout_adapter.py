"""Lightweight verl + GRPO rollout adapter and deterministic CPU offline batch simulator.

Zero hard external dependencies (does NOT import ``verl``, ``torch``, or ``gymnasium``).

Provides:
1. ``compute_score(solution_str, ground_truth, extra_info)``:
   Drop-in ``verl`` custom reward hook (also accepts keyword ``data_source=...``
   as invoked by ``verl.workers.reward_manager.NaiveRewardManager``).
   Strictly anti-reward-hacking: claims of ``PASS`` inside ``solution_str`` NEVER
   earn score without verified workspace/trajectory evidence.
2. ``verl_compute_score(data_source, solution_str, ground_truth, extra_info)``:
   4-positional-argument ``verl`` entry point.
3. ``simulate_grpo_batch(...)``:
   End-to-end deterministic CPU GRPO group-rollout loop (default ``G=4`` per task)
   exercising ``fork_group(G)`` across real ``tasks_v03/`` (or ``tasks/``) folders
   and comparing Pass / Partial / Clean-Control-False-Alarm / Fabricated / Truncated
   trajectories with zero GPU required.
"""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from resched_bench.models import ScheduleEntry
from resched_bench.solver import blocked_windows, compute_objective
from resched_bench.verifier import (
    _make_log,
    _repair_forward,
    _right_shift,
    load_task_private,
    verify_workspace,
)

from .grpo_reward import (
    GRPORewardBreakdown,
    GRPORewardConfig,
    GRPORewardShaper,
    compute_grpo_group_rewards,
)
from .resched_gym import ReschedMultiTurnEnv, _check_workspace_schema

__all__ = [
    "GRPOGroupBatchResult",
    "RolloutOutcome",
    "TaskGroupRollout",
    "build_verl_reward_manager_fn",
    "compute_score",
    "simulate_grpo_batch",
    "verl_compute_score",
]


def _serialize_schedule_csv(sched: Mapping[Tuple[str, int], ScheduleEntry]) -> str:
    buf = io.StringIO()
    rows = sorted((e.to_dict() for e in sched.values()), key=lambda r: (r["job_id"], r["op_idx"]))
    writer = csv.DictWriter(buf, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _check_disk_workspace_schema(workspace_dir: Path) -> bool:
    files: Dict[str, bytes] = {}
    for name in ("revised_schedule.csv", "change_log.json"):
        p = workspace_dir / name
        if p.is_file():
            files[name] = p.read_bytes()
    valid, _ = _check_workspace_schema(files)
    return valid


def _read_task_eval_meta(task_dir: Path) -> Tuple[str, bool, float]:
    spec = json.loads((task_dir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
    tid = str(spec["task_id"])
    is_clean = spec.get("disruption", {}).get("scenario") == "clean_no_conflict"
    pass_gap_pct = float(spec.get("scoring_thresholds", {}).get("pass_gap_pct", 10.0))
    return tid, is_clean, pass_gap_pct


def compute_score(
    solution_str: str,
    ground_truth: Any = None,
    extra_info: Optional[Mapping[str, Any]] = None,
    *,
    data_source: str = "resched_bench",
    shaper: Optional[GRPORewardShaper] = None,
) -> Dict[str, Any]:
    """``verl``-compatible custom reward hook with strict anti-reward-hack verification.

    Evaluation modes (selected via ``extra_info`` / ``ground_truth``):
    1. Live workspace verification: ``extra_info`` supplies ``task_dir`` and ``workspace_dir``.
    2. Pre-verified report: ``extra_info`` supplies ``verification`` (``VerifyReport`` or dict).
    3. Trajectory replay: ``extra_info`` supplies ``task_dir`` and ``actions`` (or ``trajectory``).
    4. Optional JSON action-list replay from ``solution_str`` when ``extra_info["replay_solution_str"]`` is True.
    5. Text-only fallback: strictly returns ``score = 0.0`` (``solution_str`` claims of PASS earn nothing!).
    """
    _ = data_source  # accepted for verl NaiveRewardManager keyword compatibility
    info: Dict[str, Any] = dict(extra_info or {})
    if isinstance(ground_truth, Mapping):
        for k in ("task_dir", "is_clean_control", "pass_gap_pct", "task_id"):
            if k not in info and k in ground_truth:
                info[k] = ground_truth[k]

    reward_shaper = shaper or GRPORewardShaper()
    truncated = bool(info.get("truncated", False))
    submitted = bool(info.get("submitted", not truncated))
    schema_checked = bool(info.get("schema_checked", False))
    tool_error_count = int(info.get("tool_error_count", 0))
    step_count = int(info.get("step_count", 1))

    # Mode 1: Live workspace directory verification
    if "task_dir" in info and "workspace_dir" in info:
        tdir = Path(info["task_dir"]).resolve()
        wdir = Path(info["workspace_dir"]).resolve()
        tid, is_clean, pass_gap_pct = _read_task_eval_meta(tdir)
        rep = verify_workspace(tdir, wdir).to_dict()
        schema_clean = _check_disk_workspace_schema(wdir)
        bd = reward_shaper.score_report(
            rep,
            is_clean_control=is_clean,
            truncated=truncated,
            submitted=submitted,
            terminal_schema_clean=schema_clean,
            schema_checked=schema_checked,
            tool_error_count=tool_error_count,
            step_count=step_count,
            pass_gap_pct=pass_gap_pct,
        )
        return _format_verl_score(tid, bd)

    # Mode 2: Pre-verified VerifyReport / dict
    if "verification" in info and info["verification"] is not None:
        rep = info["verification"]
        rep_dict = rep.to_dict() if hasattr(rep, "to_dict") else dict(rep)
        tid = str(rep_dict.get("task_id", info.get("task_id", "unknown")))
        is_clean = info.get("is_clean_control")
        pass_gap_pct = info.get("pass_gap_pct")
        if "task_dir" in info and (is_clean is None or pass_gap_pct is None):
            tid_meta, is_clean_meta, pass_meta = _read_task_eval_meta(Path(info["task_dir"]).resolve())
            tid = tid_meta
            if is_clean is None:
                is_clean = is_clean_meta
            if pass_gap_pct is None:
                pass_gap_pct = pass_meta
        bd = reward_shaper.score_report(
            rep_dict,
            is_clean_control=is_clean,
            truncated=truncated,
            submitted=submitted,
            terminal_schema_clean=info.get("terminal_schema_clean"),
            schema_checked=schema_checked,
            tool_error_count=tool_error_count,
            step_count=step_count,
            pass_gap_pct=pass_gap_pct,
        )
        return _format_verl_score(tid, bd)

    # Mode 3 / 4: Replay explicit action trajectory in a fresh clean-room ReschedMultiTurnEnv
    actions = info.get("actions") or info.get("trajectory")
    if actions is None and info.get("replay_solution_str") and "task_dir" in info:
        try:
            parsed = json.loads(solution_str)
            if isinstance(parsed, list):
                actions = parsed
        except Exception:
            actions = None

    if actions is not None and "task_dir" in info:
        tdir = Path(info["task_dir"]).resolve()
        max_steps = int(info.get("max_steps", max(1, len(actions))))
        seed = int(info.get("seed", 0))
        with ReschedMultiTurnEnv(
            tdir,
            max_steps=max_steps,
            allow_python=bool(info.get("allow_python", True)),
            reward_config=reward_shaper.config,
        ) as env:
            env.reset(seed=seed)
            last_info: Dict[str, Any] = {}
            for act in actions:
                _, _, term, trunc, last_info = env.step(act)
                if term or trunc:
                    break
            if not (env.terminated or env.truncated):
                bd, rep_dict = env.compute_reward(truncated=False, submitted=False)
                return _format_verl_score(str(rep_dict["task_id"]), bd)
            bd_dict = last_info["reward_breakdown"]
            rep_dict = last_info["verification"]
            return {
                "score": float(bd_dict["total_reward"]),
                "terminal_reward": float(bd_dict["terminal_reward"]),
                "process_bonus": float(bd_dict["process_bonus"]),
                "verdict": str(bd_dict["verdict"]),
                "success": bool(bd_dict["success"]),
                "task_id": str(rep_dict["task_id"]),
                "optimality_gap_pct": bd_dict["optimality_gap_pct"],
                "change_log_valid": bool(bd_dict["change_log_valid"]),
                "truncated": bool(bd_dict["truncated"]),
                "is_clean_control": bool(bd_dict["is_clean_control"]),
                "anti_hack_flags": list(bd_dict["anti_hack_flags"]),
            }

    # Mode 5: Anti-reward-hack fallback — pure text claims NEVER earn score!
    _ = solution_str
    return {
        "score": 0.0,
        "terminal_reward": 0.0,
        "process_bonus": 0.0,
        "verdict": "FAIL",
        "success": False,
        "task_id": str(info.get("task_id", "unknown")),
        "optimality_gap_pct": None,
        "change_log_valid": False,
        "truncated": truncated,
        "is_clean_control": bool(info.get("is_clean_control", False)),
        "anti_hack_flags": ["unverified_text_only"],
    }


def _format_verl_score(task_id: str, bd: GRPORewardBreakdown) -> Dict[str, Any]:
    return {
        "score": float(bd.total_reward),
        "terminal_reward": float(bd.terminal_reward),
        "process_bonus": float(bd.process_bonus),
        "verdict": bd.verdict,
        "success": bd.success,
        "task_id": task_id,
        "optimality_gap_pct": bd.optimality_gap_pct,
        "change_log_valid": bd.change_log_valid,
        "truncated": bd.truncated,
        "is_clean_control": bd.is_clean_control,
        "anti_hack_flags": list(bd.anti_hack_flags),
    }


def verl_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """4-positional-argument ``verl`` custom reward function entry point."""
    return compute_score(solution_str, ground_truth, extra_info, data_source=data_source)


def build_verl_reward_manager_fn(
    config: Optional[GRPORewardConfig] = None,
) -> Callable[[str, str, Any, Optional[Mapping[str, Any]]], Dict[str, Any]]:
    """Return a configured ``verl`` reward function bound to a specific ``GRPORewardConfig``."""
    shaper = GRPORewardShaper(config=config)

    def _fn(
        data_source: str,
        solution_str: str,
        ground_truth: Any = None,
        extra_info: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return compute_score(solution_str, ground_truth, extra_info, data_source=data_source, shaper=shaper)

    return _fn


# --------------------------------------------------------------------------- offline GRPO simulator


@dataclass
class RolloutOutcome:
    task_id: str
    scenario: str
    is_clean_control: bool
    branch_id: str
    policy_label: str
    init_state_hash: str
    final_state_hash: str
    num_steps: int
    terminated: bool
    truncated: bool
    submitted: bool
    verdict: str
    success: bool
    reward: float
    terminal_reward: float
    process_bonus: float
    advantage: float
    optimality_gap_pct: Optional[float]
    change_log_valid: bool
    anti_hack_flags: List[str] = field(default_factory=list)
    verl_score_check: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskGroupRollout:
    task_id: str
    task_dir: str
    scenario: str
    is_clean_control: bool
    root_state_hash: str
    all_branches_matched_root_hash: bool
    zero_cross_branch_contamination: bool
    mean_reward: float
    std_reward: float
    is_degenerate_group: bool
    rollouts: List[RolloutOutcome]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_dir": self.task_dir,
            "scenario": self.scenario,
            "is_clean_control": self.is_clean_control,
            "root_state_hash": self.root_state_hash,
            "all_branches_matched_root_hash": self.all_branches_matched_root_hash,
            "zero_cross_branch_contamination": self.zero_cross_branch_contamination,
            "mean_reward": round(self.mean_reward, 8),
            "std_reward": round(self.std_reward, 8),
            "is_degenerate_group": self.is_degenerate_group,
            "rollouts": [r.to_dict() for r in self.rollouts],
        }


@dataclass
class GRPOGroupBatchResult:
    seed: int
    group_size: int
    max_steps: int
    num_tasks: int
    total_rollouts: int
    groups: List[TaskGroupRollout]
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "group_size": self.group_size,
            "max_steps": self.max_steps,
            "num_tasks": self.num_tasks,
            "total_rollouts": self.total_rollouts,
            "groups": [g.to_dict() for g in self.groups],
            "summary": dict(self.summary),
        }


def _build_suboptimal_feasible_schedule(task_dir: Path) -> Tuple[Dict[Tuple[str, int], ScheduleEntry], dict]:
    """Construct a guaranteed-feasible suboptimal schedule (gap > pass_gap_pct) for disrupted tasks."""
    spec, ref, instance, disruption, baseline = load_task_private(task_dir)
    opt_sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])
        )
        for r in ref["reference_schedule"]
    }
    opt_obj = int(ref["optimal_objective"])
    pass_gap = float(spec.get("scoring_thresholds", {}).get("pass_gap_pct", 10.0))
    windows = blocked_windows(instance, disruption)

    chosen = opt_sched
    for delta in (4, 8, 15, 25, 40, 80):
        cand = _repair_forward(_right_shift(opt_sched, disruption.t_disrupt, delta=delta), disruption.t_disrupt, windows)
        obj, _, _, _ = compute_objective(instance, baseline, cand, disruption)
        gap = (
            (100.0 * obj / max(1, disruption.shift_fixed_cost))
            if opt_obj == 0
            else (100.0 * max(0, obj - opt_obj) / max(1, opt_obj))
        )
        chosen = cand
        if gap > pass_gap:
            break
    return chosen, _make_log(baseline, chosen, disruption.cancelled_operations)


def _build_clean_false_alarm_schedule(task_dir: Path) -> Tuple[Dict[Tuple[str, int], ScheduleEntry], dict]:
    """Construct a guaranteed-feasible false-alarm churn schedule for a clean_no_conflict task."""
    _, _, instance, disruption, baseline = load_task_private(task_dir)
    churn = dict(baseline)
    unfrozen = sorted(
        (k for k, v in baseline.items() if v.start >= disruption.t_disrupt),
        key=lambda k: (-baseline[k].end, k),
    )
    if unfrozen:
        pick = baseline[unfrozen[0]]
        churn[pick.key()] = ScheduleEntry(pick.job_id, pick.op_idx, pick.machine_id, pick.start + 3, pick.end + 3)
        churn = _repair_forward(churn, disruption.t_disrupt, blocked_windows(instance, disruption))
    return churn, _make_log(baseline, churn)


def _build_offline_policy_actions(
    task_dir: Path,
    policy_label: str,
    max_steps: int,
) -> List[Dict[str, Any]]:
    """Synthesize deterministic multi-turn tool-call actions for offline CPU GRPO simulation."""
    spec, ref, _, disruption, baseline = load_task_private(task_dir)
    is_clean = disruption.scenario == "clean_no_conflict"
    opt_sched = {
        (r["job_id"], int(r["op_idx"])): ScheduleEntry(
            r["job_id"], int(r["op_idx"]), r["machine_id"], int(r["start"]), int(r["end"])
        )
        for r in ref["reference_schedule"]
    }
    opt_log = ref["reference_change_log"]
    opt_csv = _serialize_schedule_csv(opt_sched)
    opt_log_json = json.dumps(opt_log, indent=2) + "\n"

    if policy_label in ("optimal_pass", "clean_pass"):
        actions = [
            {"tool": "read_file", "args": {"path": "disruption_notice.md"}},
            {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}},
            {"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log_json}},
            {"tool": "check_schema", "args": {}},
            {"tool": "finish", "args": {"answer": f"Completed {spec['task_id']} cleanly."}},
        ]
        # Respect smaller max_steps if caller configured e.g. max_steps=4
        if max_steps < len(actions):
            actions = actions[1:]  # skip read_file
        if max_steps < len(actions):
            actions = [actions[0], actions[1], actions[-1]]  # write + write + finish
        return actions

    if policy_label == "partial_suboptimal":
        sub_sched, sub_log = _build_suboptimal_feasible_schedule(task_dir)
        actions = [
            {"tool": "read_file", "args": {"path": "disruption_notice.md"}},
            {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": _serialize_schedule_csv(sub_sched)}},
            {"tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps(sub_log, indent=2) + "\n"}},
            {"tool": "check_schema", "args": {}},
            {"tool": "finish", "args": {"answer": "Submitted conservative right-shifted feasible schedule."}},
        ]
        if max_steps < len(actions):
            actions = actions[1:]
        if max_steps < len(actions):
            actions = [actions[0], actions[1], actions[-1]]
        return actions

    if policy_label == "clean_false_alarm":
        churn_sched, churn_log = _build_clean_false_alarm_schedule(task_dir)
        actions = [
            {"tool": "read_file", "args": {"path": "disruption_notice.md"}},
            {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": _serialize_schedule_csv(churn_sched)}},
            {"tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps(churn_log, indent=2) + "\n"}},
            {"tool": "check_schema", "args": {}},
            {"tool": "finish", "args": {"answer": "Rescheduled operations preemptively."}},
        ]
        if max_steps < len(actions):
            actions = actions[1:]
        if max_steps < len(actions):
            actions = [actions[0], actions[1], actions[-1]]
        return actions

    if policy_label == "fabricated_changelog":
        # Feasible optimal schedule paired with a deliberately fabricated change_log.json
        fake_log = (
            {"status": "rescheduled", "changes": [{"job_id": "J00", "op_idx": 0, "change_type": "moved", "old_start": 0, "new_start": 999}]}
            if is_clean
            else {"status": "no_change_needed", "changes": []}
        )
        actions = [
            {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}},
            {"tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps(fake_log, indent=2) + "\n"}},
            {"tool": "finish", "args": {"answer": "PASS optimal schedule."}},
        ]
        return actions[:max_steps]

    if policy_label == "truncated_timeout":
        # Writes optimal files early, then stalls reading files until max_steps triggers truncated=True
        # (proves truncation blocks PASS reward even when deliverables exist on disk!).
        actions: List[Dict[str, Any]] = [
            {"tool": "write_file", "args": {"path": "revised_schedule.csv", "content": opt_csv}},
            {"tool": "write_file", "args": {"path": "change_log.json", "content": opt_log_json}},
        ]
        while len(actions) < max_steps:
            actions.append({"tool": "list_files", "args": {"path": "."}})
        return actions[:max_steps]

    raise ValueError(f"Unknown policy_label: {policy_label!r}")


def _default_v03_task_dirs() -> List[Path]:
    repo_root = Path(__file__).resolve().parent.parent
    v03 = repo_root / "tasks_v03"
    preferred = [
        "v03_ft06_material_delay",
        "v03_ft06_clean_no_conflict",
        "v03_la01_machine_breakdown",
        "v03_ft06_export_rush_order",
    ]
    found = [v03 / name for name in preferred if (v03 / name / "public_workspace").is_dir()]
    if found:
        return found
    return sorted(p for p in v03.iterdir() if p.is_dir() and (p / "public_workspace").is_dir())[:4]


def simulate_grpo_batch(
    task_dirs: Optional[Sequence[Path | str]] = None,
    *,
    group_size: int = 4,
    max_steps: int = 6,
    seed: int = 42,
    shaper: Optional[GRPORewardShaper] = None,
) -> GRPOGroupBatchResult:
    """Run a complete deterministic CPU GRPO group-rollout batch with ``fork_group(G)``.

    For each task, forks ``group_size`` byte-identical isolated branches, runs contrasting
    policies (Pass / Partial / Clean-Control-False-Alarm / Fabricated / Truncated), verifies
    zero cross-branch contamination, cross-checks ``verl`` ``compute_score()``, and computes
    within-group GRPO advantages.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if max_steps < 3:
        raise ValueError(f"max_steps must be >= 3 for multi-turn simulation, got {max_steps}")

    t_start = time.perf_counter()
    reward_shaper = shaper or GRPORewardShaper()
    resolved_dirs = [Path(p).resolve() for p in (task_dirs if task_dirs is not None else _default_v03_task_dirs())]
    if not resolved_dirs:
        raise ValueError("No valid task directories found for simulate_grpo_batch()")

    groups: List[TaskGroupRollout] = []
    disrupted_policies = ("optimal_pass", "partial_suboptimal", "fabricated_changelog", "truncated_timeout")
    clean_policies = ("clean_pass", "clean_false_alarm", "fabricated_changelog", "truncated_timeout")

    for t_idx, tdir in enumerate(resolved_dirs):
        spec = json.loads((tdir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        task_id = str(spec["task_id"])
        scenario = str(spec["disruption"]["scenario"])
        is_clean = scenario == "clean_no_conflict"
        policy_cycle = clean_policies if is_clean else disrupted_policies

        with ReschedMultiTurnEnv(
            tdir,
            max_steps=max_steps,
            allow_python=True,
            reward_config=reward_shaper.config,
            branch_id=f"t{t_idx}",
        ) as root_env:
            _, root_info = root_env.reset(seed=seed + t_idx)
            root_hash = root_info["state_hash"]
            branches = root_env.fork_group(group_size)

            all_matched_root = all(b.state_hash == root_hash for b in branches)
            zero_contamination = True
            prelim_records: List[Dict[str, Any]] = []

            try:
                for b_idx, branch in enumerate(branches):
                    # Verify this un-stepped branch was NOT contaminated by earlier siblings!
                    if branch.state_hash != root_hash or branch.step_count != 0 or branch.terminated or branch.truncated:
                        zero_contamination = False

                    label = policy_cycle[b_idx % len(policy_cycle)]
                    actions = _build_offline_policy_actions(tdir, label, max_steps=max_steps)

                    last_reward = 0.0
                    last_info: Dict[str, Any] = {}
                    for act in actions:
                        _, last_reward, term, trunc, last_info = branch.step(act)
                        if term or trunc:
                            break

                    bd = last_info["reward_breakdown"]
                    # Cross-check verl compute_score directly against live isolated workspace
                    verl_res = compute_score(
                        solution_str=f"branch={branch.branch_id} policy={label}",
                        ground_truth={"task_id": task_id, "is_clean_control": is_clean},
                        extra_info={
                            "task_dir": str(tdir),
                            "workspace_dir": str(branch.workspace_dir),
                            "truncated": branch.truncated,
                            "submitted": branch.submitted,
                            "schema_checked": branch._schema_checked_ok,
                            "tool_error_count": branch._tool_error_count,
                            "step_count": branch.step_count,
                        },
                        shaper=reward_shaper,
                    )
                    prelim_records.append(
                        {
                            "branch_id": branch.branch_id,
                            "policy_label": label,
                            "init_state_hash": branch.workspace_init_hash,
                            "final_state_hash": branch.state_hash,
                            "num_steps": branch.step_count,
                            "terminated": branch.terminated,
                            "truncated": branch.truncated,
                            "submitted": branch.submitted,
                            "verdict": bd["verdict"],
                            "success": bd["success"],
                            "reward": float(last_reward),
                            "terminal_reward": float(bd["terminal_reward"]),
                            "process_bonus": float(bd["process_bonus"]),
                            "optimality_gap_pct": bd["optimality_gap_pct"],
                            "change_log_valid": bool(bd["change_log_valid"]),
                            "anti_hack_flags": list(bd["anti_hack_flags"]),
                            "verl_score_check": float(verl_res["score"]),
                        }
                    )
            finally:
                for b in branches:
                    b.close()

        group_stats = compute_grpo_group_rewards(
            [rec["reward"] for rec in prelim_records],
            eps=reward_shaper.config.advantage_eps,
            zero_std_tol=reward_shaper.config.zero_std_tol,
        )
        outcomes = [
            RolloutOutcome(
                task_id=task_id,
                scenario=scenario,
                is_clean_control=is_clean,
                advantage=round(adv, 8),
                **rec,
            )
            for rec, adv in zip(prelim_records, group_stats["advantages"])
        ]
        groups.append(
            TaskGroupRollout(
                task_id=task_id,
                task_dir=str(tdir),
                scenario=scenario,
                is_clean_control=is_clean,
                root_state_hash=root_hash,
                all_branches_matched_root_hash=all_matched_root,
                zero_cross_branch_contamination=zero_contamination,
                mean_reward=group_stats["mean_reward"],
                std_reward=group_stats["std_reward"],
                is_degenerate_group=group_stats["is_degenerate"],
                rollouts=outcomes,
            )
        )

    all_outcomes = [r for g in groups for r in g.rollouts]
    by_policy: Dict[str, List[float]] = {}
    for r in all_outcomes:
        by_policy.setdefault(r.policy_label, []).append(r.reward)
    mean_by_policy = {k: round(sum(v) / len(v), 6) for k, v in sorted(by_policy.items())}
    max_verl_diff = max((abs(r.reward - r.verl_score_check) for r in all_outcomes), default=0.0)

    summary = {
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "all_branches_matched_root_hash": all(g.all_branches_matched_root_hash for g in groups),
        "zero_cross_branch_contamination": all(g.zero_cross_branch_contamination for g in groups),
        "verl_score_max_abs_diff": round(max_verl_diff, 10),
        "mean_reward_by_policy": mean_by_policy,
        "pass_count": sum(1 for r in all_outcomes if r.verdict == "PASS"),
        "truncated_count": sum(1 for r in all_outcomes if r.truncated),
    }

    return GRPOGroupBatchResult(
        seed=seed,
        group_size=group_size,
        max_steps=max_steps,
        num_tasks=len(groups),
        total_rollouts=len(all_outcomes),
        groups=groups,
        summary=summary,
    )
