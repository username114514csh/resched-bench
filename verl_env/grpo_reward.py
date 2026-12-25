"""Strictly monotonic, anti-reward-hack GRPO Group Reward Shaper for ReschedBench.

Zero external dependencies (Python standard library only).

Design invariants
-----------------
1. **Smoothness & zero jump discontinuities**:
   For any feasible disrupted schedule with an honest ``change_log.json``,
   the terminal verifier reward is a smooth, strictly decreasing function of
   ``optimality_gap_pct`` on ``[0, +inf)``:

       Q(g) = feasible_floor + (base_max - feasible_floor) / (1 + g / gap_scale)

   There are NO step jumps at ``pass_gap_pct`` (10%) or ``partial_gap_pct`` (100%),
   and no flat plateau at large gaps, giving GRPO informative policy gradients
   across the entire feasibility frontier.

2. **Strict anti-reward-hack dominance**:
   With default parameters (``max_format_bonus = 0.05``, ``base_max = 0.95``,
   ``feasible_floor = 0.40``):
   - Any submitted feasible valid schedule (honest ``change_log.json``, and
     untouched on clean-control tasks): ``total_reward > 0.40`` (up to ``1.00``).
   - Clean-control false alarm (unnecessary edits on ``clean_no_conflict``):
     strictly penalized to ``<= 0.32`` (``process_bonus = 0.0``).
   - Fabricated / inconsistent ``change_log.json``:
     strictly penalized to ``<= 0.30`` (``process_bonus = 0.0``).
   - Step-limit truncation (``truncated=True`` or unsubmitted):
     strictly capped at ``<= 0.25`` (``process_bonus = 0.0``), NEVER receives
     full PASS reward even if the workspace happens to hold an optimal file.
   - Format-hacked / infeasible schedule (clean CSV+JSON syntax, fails hard
     constraints): ``base_reward = 0.0``, ``process_bonus <= 0.05``, so total
     is strictly ``<= 0.05 << 0.40``.
   - Broken schema / text-only "PASS" claims: ``total_reward == 0.0``.

3. **Degenerate-safe GRPO group advantages**:
   Within-group normalized advantages ``A_i = (r_i - mean(r)) / (std(r) + eps)``
   return exact ``0.0`` (never ``NaN`` or ``Inf``) whenever the group has zero
   or near-zero variance (including IEEE-754 rounding noise on identical floats).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

__all__ = [
    "GRPORewardConfig",
    "GRPORewardBreakdown",
    "GRPORewardShaper",
    "compute_terminal_reward",
    "compute_grpo_advantages",
    "compute_grpo_group_rewards",
]


@dataclass(frozen=True)
class GRPORewardConfig:
    """Validated hyperparameters enforcing strict anti-reward-hack margins."""

    max_format_bonus: float = 0.05
    feasible_floor: float = 0.40
    gap_scale: float = 35.0
    fabricated_base_floor: float = 0.10
    fabricated_base_ceiling: float = 0.30
    clean_false_alarm_floor: float = 0.10
    clean_false_alarm_ceiling: float = 0.32
    truncation_cap: float = 0.25
    schema_clean_bonus: float = 0.02
    schema_check_tool_bonus: float = 0.015
    zero_tool_error_bonus: float = 0.015
    pass_gap_pct: float = 10.0
    advantage_eps: float = 1e-8
    zero_std_tol: float = 1e-12

    @property
    def base_max(self) -> float:
        return 1.0 - self.max_format_bonus

    def __post_init__(self) -> None:
        if not (0.0 <= self.max_format_bonus <= 0.05):
            raise ValueError(f"max_format_bonus must be in [0.0, 0.05], got {self.max_format_bonus}")
        bonus_sum = self.schema_clean_bonus + self.schema_check_tool_bonus + self.zero_tool_error_bonus
        if min(self.schema_clean_bonus, self.schema_check_tool_bonus, self.zero_tool_error_bonus) < 0.0:
            raise ValueError("Process bonus sub-components must be non-negative")
        if bonus_sum > self.max_format_bonus + 1e-12:
            raise ValueError(
                f"Sum of process bonus components ({bonus_sum:.6f}) exceeds max_format_bonus ({self.max_format_bonus:.6f})"
            )
        if not (0.0 < self.feasible_floor < self.base_max <= 1.0):
            raise ValueError(
                f"Must satisfy 0 < feasible_floor ({self.feasible_floor}) < base_max ({self.base_max}) <= 1"
            )
        if self.gap_scale <= 0.0:
            raise ValueError(f"gap_scale must be > 0, got {self.gap_scale}")
        if not (0.0 <= self.fabricated_base_floor <= self.fabricated_base_ceiling < self.feasible_floor):
            raise ValueError("Fabricated change_log ceiling must remain strictly below feasible_floor")
        if not (0.0 <= self.clean_false_alarm_floor <= self.clean_false_alarm_ceiling < self.feasible_floor):
            raise ValueError("Clean-control false-alarm ceiling must remain strictly below feasible_floor")
        if not (0.0 <= self.truncation_cap < self.feasible_floor):
            raise ValueError("truncation_cap must remain strictly below feasible_floor")
        if self.advantage_eps <= 0.0 or self.zero_std_tol < 0.0:
            raise ValueError("advantage_eps must be > 0 and zero_std_tol >= 0")


@dataclass
class GRPORewardBreakdown:
    """Detailed, auditable breakdown of one rollout's shaped GRPO reward."""

    total_reward: float
    terminal_reward: float
    process_bonus: float
    verdict: str  # PASS | PARTIAL | FAIL | TRUNCATED
    raw_verdict: str
    hard_feasible: bool
    change_log_valid: bool
    is_clean_control: bool
    clean_false_alarm: bool
    truncated: bool
    submitted: bool
    terminal_schema_clean: bool
    optimality_gap_pct: Optional[float]
    num_moved_ops: int
    total_shift: int
    anti_hack_flags: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.verdict == "PASS" and self.submitted and not self.truncated

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_reward"] = round(self.total_reward, 8)
        d["terminal_reward"] = round(self.terminal_reward, 8)
        d["process_bonus"] = round(self.process_bonus, 8)
        d["success"] = self.success
        return d


def _report_to_dict(report: Any) -> Dict[str, Any]:
    if isinstance(report, Mapping):
        return dict(report)
    if hasattr(report, "to_dict") and callable(report.to_dict):
        return dict(report.to_dict())
    raise TypeError(f"Expected VerifyReport or mapping, got {type(report).__name__}")


def _infer_hard_feasible(rep: Mapping[str, Any]) -> bool:
    checks = rep.get("checks") or []
    hard_checks = [c for c in checks if bool(c.get("is_hard", False))]
    if not hard_checks:
        return rep.get("verdict") in ("PASS", "PARTIAL") and rep.get("objective_value") is not None
    # VerifyReport returns early after schema_parse failure (only 1 hard check);
    # a full feasibility pass must pass all hard checks including disruption_constraints.
    has_full_checks = any(c.get("name") == "disruption_constraints" for c in hard_checks)
    return has_full_checks and all(bool(c.get("passed", False)) for c in hard_checks)


def _infer_clean_control(rep: Mapping[str, Any]) -> bool:
    for c in rep.get("checks") or []:
        ev = c.get("evidence") or {}
        if isinstance(ev, Mapping) and "is_clean_control" in ev:
            return bool(ev["is_clean_control"])
        if c.get("name") == "objective_quality":
            msg = str(c.get("message", ""))
            if msg.startswith("Clean-control"):
                return True
    return False


def _infer_terminal_schema_clean(rep: Mapping[str, Any]) -> bool:
    checks = {c.get("name"): c for c in (rep.get("checks") or []) if isinstance(c, Mapping)}
    schema_chk = checks.get("schema_parse")
    if schema_chk is not None and not bool(schema_chk.get("passed", False)):
        return False
    log_chk = checks.get("change_log_consistency")
    if log_chk is not None and not bool(log_chk.get("passed", False)):
        msg = str(log_chk.get("message", ""))
        if (
            msg.startswith("Missing secondary artifact")
            or msg.startswith("Invalid change_log.json")
            or msg.startswith("Malformed change entry")
        ):
            return False
    return schema_chk is not None and bool(schema_chk.get("passed", False))


class GRPORewardShaper:
    """Strictly monotonic, anti-reward-hack terminal + bounded-process reward shaper."""

    def __init__(self, config: Optional[GRPORewardConfig] = None) -> None:
        self.config = config or GRPORewardConfig()

    def _smooth_disrupted_quality(self, gap_pct: float) -> float:
        cfg = self.config
        g = max(0.0, float(gap_pct))
        if not math.isfinite(g):
            return cfg.feasible_floor
        return cfg.feasible_floor + (cfg.base_max - cfg.feasible_floor) / (1.0 + g / cfg.gap_scale)

    def _smooth_fabricated_quality(self, gap_pct: float) -> float:
        cfg = self.config
        g = max(0.0, float(gap_pct))
        if not math.isfinite(g):
            return cfg.fabricated_base_floor
        span = cfg.fabricated_base_ceiling - cfg.fabricated_base_floor
        return cfg.fabricated_base_floor + span / (1.0 + g / cfg.gap_scale)

    def _smooth_clean_false_alarm(self, num_moved_ops: int, total_shift: int, change_log_valid: bool) -> float:
        cfg = self.config
        moved = max(1, int(num_moved_ops))
        shift = max(0, int(total_shift))
        span = cfg.clean_false_alarm_ceiling - cfg.clean_false_alarm_floor
        raw = cfg.clean_false_alarm_floor + span / (1.0 + 0.5 * (moved - 1) + 0.02 * shift)
        if not change_log_valid:
            return 0.5 * raw
        return raw

    def _compute_process_bonus(
        self,
        *,
        terminal_schema_clean: bool,
        schema_checked: bool,
        tool_error_count: int,
        step_count: int,
    ) -> float:
        cfg = self.config
        if not terminal_schema_clean:
            return 0.0
        bonus = cfg.schema_clean_bonus
        if schema_checked:
            bonus += cfg.schema_check_tool_bonus
        if tool_error_count == 0 and step_count >= 1:
            bonus += cfg.zero_tool_error_bonus
        return min(cfg.max_format_bonus, max(0.0, bonus))

    def score_metrics(
        self,
        *,
        hard_feasible: bool,
        optimality_gap_pct: Optional[float],
        change_log_valid: bool,
        is_clean_control: bool = False,
        num_moved_ops: int = 0,
        total_shift: int = 0,
        truncated: bool = False,
        submitted: bool = True,
        terminal_schema_clean: bool = True,
        schema_checked: bool = False,
        tool_error_count: int = 0,
        step_count: int = 1,
        raw_verdict: Optional[str] = None,
        pass_gap_pct: Optional[float] = None,
    ) -> GRPORewardBreakdown:
        """Compute shaped reward directly from verified scalar metrics."""
        cfg = self.config
        pass_thresh = cfg.pass_gap_pct if pass_gap_pct is None else float(pass_gap_pct)
        flags: List[str] = []
        clean_false_alarm = False

        if not hard_feasible:
            raw_terminal = 0.0
            inferred_verdict = "FAIL"
            flags.append("hard_constraint_violation")
        elif is_clean_control:
            if num_moved_ops == 0 and change_log_valid:
                raw_terminal = cfg.base_max
                inferred_verdict = "PASS"
            elif num_moved_ops == 0 and not change_log_valid:
                raw_terminal = cfg.fabricated_base_ceiling
                inferred_verdict = "PARTIAL"
                flags.append("fabricated_change_log")
            else:
                clean_false_alarm = True
                raw_terminal = self._smooth_clean_false_alarm(num_moved_ops, total_shift, change_log_valid)
                inferred_verdict = "PARTIAL" if num_moved_ops <= 2 else "FAIL"
                flags.append("clean_control_false_alarm")
                if not change_log_valid:
                    flags.append("fabricated_change_log")
        else:
            gap = 0.0 if optimality_gap_pct is None else max(0.0, float(optimality_gap_pct))
            if change_log_valid:
                raw_terminal = self._smooth_disrupted_quality(gap)
                inferred_verdict = "PASS" if gap <= pass_thresh else "PARTIAL"
            else:
                raw_terminal = self._smooth_fabricated_quality(gap)
                inferred_verdict = "PARTIAL"
                flags.append("fabricated_change_log")

        effective_raw_verdict = raw_verdict or inferred_verdict

        # Enforce step-limit truncation and submission discipline strictly.
        if truncated or not submitted:
            scale = cfg.truncation_cap / cfg.base_max
            terminal_reward = min(cfg.truncation_cap, max(0.0, raw_terminal * scale))
            process_bonus = 0.0
            verdict = "TRUNCATED" if truncated else "FAIL"
            if truncated:
                flags.append("truncated_step_limit")
            if not submitted:
                flags.append("not_submitted")
        else:
            terminal_reward = raw_terminal
            verdict = inferred_verdict
            # Anti-hack rule: format/process bonus is strictly bounded <= 0.05,
            # ONLY granted when terminal schema is clean, and forfeited on
            # change_log fabrication or clean-control false alarms so no hack
            # can close the gap against an honest feasible schedule.
            if not terminal_schema_clean:
                process_bonus = 0.0
                flags.append("format_bonus_withheld_dirty_schema")
            elif hard_feasible and (not change_log_valid or clean_false_alarm):
                process_bonus = 0.0
                flags.append("format_bonus_withheld_anti_hack")
            else:
                process_bonus = self._compute_process_bonus(
                    terminal_schema_clean=terminal_schema_clean,
                    schema_checked=schema_checked,
                    tool_error_count=tool_error_count,
                    step_count=step_count,
                )

        total_reward = min(1.0, max(0.0, terminal_reward + process_bonus))
        return GRPORewardBreakdown(
            total_reward=total_reward,
            terminal_reward=terminal_reward,
            process_bonus=process_bonus,
            verdict=verdict,
            raw_verdict=effective_raw_verdict,
            hard_feasible=hard_feasible,
            change_log_valid=change_log_valid,
            is_clean_control=is_clean_control,
            clean_false_alarm=clean_false_alarm,
            truncated=truncated,
            submitted=submitted,
            terminal_schema_clean=terminal_schema_clean,
            optimality_gap_pct=optimality_gap_pct,
            num_moved_ops=int(num_moved_ops),
            total_shift=int(total_shift),
            anti_hack_flags=flags,
        )

    def score_report(
        self,
        report: Any,
        *,
        is_clean_control: Optional[bool] = None,
        truncated: bool = False,
        submitted: bool = True,
        terminal_schema_clean: Optional[bool] = None,
        schema_checked: bool = False,
        tool_error_count: int = 0,
        step_count: int = 1,
        pass_gap_pct: Optional[float] = None,
    ) -> GRPORewardBreakdown:
        """Compute shaped reward from a ``VerifyReport`` instance or serialized dict."""
        rep = _report_to_dict(report)
        hard_ok = _infer_hard_feasible(rep)
        clean_ctrl = _infer_clean_control(rep) if is_clean_control is None else bool(is_clean_control)
        schema_clean = (
            _infer_terminal_schema_clean(rep) if terminal_schema_clean is None else bool(terminal_schema_clean)
        )
        gap_raw = rep.get("optimality_gap_pct")
        gap_pct = None if gap_raw is None else float(gap_raw)
        return self.score_metrics(
            hard_feasible=hard_ok,
            optimality_gap_pct=gap_pct,
            change_log_valid=bool(rep.get("change_log_valid", False)),
            is_clean_control=clean_ctrl,
            num_moved_ops=int(rep.get("num_moved_ops", 0) or 0),
            total_shift=int(rep.get("total_shift", 0) or 0),
            truncated=truncated,
            submitted=submitted,
            terminal_schema_clean=schema_clean,
            schema_checked=schema_checked,
            tool_error_count=tool_error_count,
            step_count=step_count,
            raw_verdict=str(rep.get("verdict", "FAIL")),
            pass_gap_pct=pass_gap_pct,
        )


def compute_terminal_reward(
    report: Any,
    *,
    is_clean_control: Optional[bool] = None,
    truncated: bool = False,
    submitted: bool = True,
    terminal_schema_clean: Optional[bool] = None,
    schema_checked: bool = False,
    tool_error_count: int = 0,
    step_count: int = 1,
    pass_gap_pct: Optional[float] = None,
    config: Optional[GRPORewardConfig] = None,
) -> GRPORewardBreakdown:
    """Convenience functional wrapper around :class:`GRPORewardShaper`."""
    shaper = GRPORewardShaper(config=config)
    return shaper.score_report(
        report,
        is_clean_control=is_clean_control,
        truncated=truncated,
        submitted=submitted,
        terminal_schema_clean=terminal_schema_clean,
        schema_checked=schema_checked,
        tool_error_count=tool_error_count,
        step_count=step_count,
        pass_gap_pct=pass_gap_pct,
    )


def compute_grpo_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-8,
    zero_std_tol: float = 1e-12,
) -> List[float]:
    """Compute GRPO group-relative advantages ``A_i = (r_i - mean) / (std + eps)``.

    Safely handles degenerate zero-variance groups (including IEEE-754 rounding
    drift on identical floats) by returning exact ``0.0`` for every rollout.
    """
    n = len(rewards)
    if n == 0:
        return []
    vals = [float(r) for r in rewards]
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite reward in GRPO group: {v!r}")
    if n == 1:
        return [0.0]
    if max(vals) - min(vals) <= zero_std_tol:
        return [0.0] * n
    mean = math.fsum(vals) / n
    var = math.fsum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(max(0.0, var))
    if std <= zero_std_tol:
        return [0.0] * n
    denom = std + eps
    return [(v - mean) / denom for v in vals]


def compute_grpo_group_rewards(
    items: Sequence[Union[GRPORewardBreakdown, float, int]],
    *,
    eps: float = 1e-8,
    zero_std_tol: float = 1e-12,
) -> Dict[str, Any]:
    """Normalize a group of G rollout rewards/breakdowns into GRPO advantages and group stats."""
    rewards = [
        float(x.total_reward) if isinstance(x, GRPORewardBreakdown) else float(x)
        for x in items
    ]
    advantages = compute_grpo_advantages(rewards, eps=eps, zero_std_tol=zero_std_tol)
    n = len(rewards)
    if n == 0:
        return {
            "rewards": [],
            "advantages": [],
            "mean_reward": 0.0,
            "std_reward": 0.0,
            "is_degenerate": True,
        }
    mean = math.fsum(rewards) / n
    var = math.fsum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(max(0.0, var))
    is_degenerate = (n <= 1) or (max(rewards) - min(rewards) <= zero_std_tol) or (std <= zero_std_tol)
    return {
        "rewards": rewards,
        "advantages": advantages,
        "mean_reward": mean,
        "std_reward": 0.0 if is_degenerate else std,
        "is_degenerate": is_degenerate,
    }
