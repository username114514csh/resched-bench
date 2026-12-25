"""ReschedGym: Multi-Turn RL Environment & GRPO/verl Post-Training Adapter for ReschedBench.

Zero external RL framework dependencies (no hard ``gymnasium``, ``verl``, or ``torch`` import).
"""

from .grpo_reward import (
    GRPORewardBreakdown,
    GRPORewardConfig,
    GRPORewardShaper,
    compute_grpo_advantages,
    compute_grpo_group_rewards,
    compute_terminal_reward,
)
from .resched_gym import (
    EnvSnapshot,
    ReschedMultiTurnEnv,
    SnapshotIntegrityError,
    SpaceSpec,
    compute_files_hash,
    parse_action,
)
from .verl_rollout_adapter import (
    GRPOGroupBatchResult,
    RolloutOutcome,
    TaskGroupRollout,
    build_verl_reward_manager_fn,
    compute_score,
    simulate_grpo_batch,
    verl_compute_score,
)

__all__ = [
    "EnvSnapshot",
    "GRPOGroupBatchResult",
    "GRPORewardBreakdown",
    "GRPORewardConfig",
    "GRPORewardShaper",
    "ReschedMultiTurnEnv",
    "RolloutOutcome",
    "SnapshotIntegrityError",
    "SpaceSpec",
    "TaskGroupRollout",
    "build_verl_reward_manager_fn",
    "compute_files_hash",
    "compute_grpo_advantages",
    "compute_grpo_group_rewards",
    "compute_score",
    "compute_terminal_reward",
    "parse_action",
    "simulate_grpo_batch",
    "verl_compute_score",
]
