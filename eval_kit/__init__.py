"""Real multi-model benchmark orchestration, DPO harvesting & error-taxonomy engine.

Strictly isolated inside ``eval_kit/`` for ModelScope AIHT 2027 Track 8.1 (ReschedBench).
"""

from .batch_eval_spec import (
    DEFAULT_MODEL_SPECS,
    BatchPlan,
    ManifestEntry,
    RunItem,
    RunManifest,
    VALID_STATUSES,
    build_run_matrix,
    discover_suite_tasks,
    load_run_matrix,
    plan_batch_run,
    validate_run_matrix,
    write_run_matrix,
)
from .dpo_harvester import (
    DEFAULT_SYSTEM_PROMPT,
    NEGATIVE_TIER_ORDER,
    NEGATIVE_TIER_RANK,
    SplitLeakageError,
    classify_negative_tier,
    harvest_dpo_pairs,
    load_split_manifest,
    load_trajectories,
    trajectory_to_messages,
)
from .leaderboard_aggregator import (
    CANONICAL_SCENARIOS,
    TRACK81_ERROR_CATEGORIES,
    aggregate_leaderboards,
    export_master_leaderboard,
    infer_scenario,
    map_track81_error_category,
)

__all__ = [
    "CANONICAL_SCENARIOS",
    "DEFAULT_MODEL_SPECS",
    "DEFAULT_SYSTEM_PROMPT",
    "NEGATIVE_TIER_ORDER",
    "NEGATIVE_TIER_RANK",
    "TRACK81_ERROR_CATEGORIES",
    "VALID_STATUSES",
    "BatchPlan",
    "ManifestEntry",
    "RunItem",
    "RunManifest",
    "SplitLeakageError",
    "aggregate_leaderboards",
    "build_run_matrix",
    "classify_negative_tier",
    "discover_suite_tasks",
    "export_master_leaderboard",
    "harvest_dpo_pairs",
    "infer_scenario",
    "load_run_matrix",
    "load_split_manifest",
    "load_trajectories",
    "map_track81_error_category",
    "plan_batch_run",
    "trajectory_to_messages",
    "validate_run_matrix",
    "write_run_matrix",
]
