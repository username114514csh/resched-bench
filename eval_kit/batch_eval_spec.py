"""Declarative Wave-3 multi-model benchmark matrix config, dry-run planner & resumable manifest.

Generates ``run_matrix.yaml`` across ``tasks_v03/`` (24 tasks) and optional
``expert_pack/tasks_hard/`` (12 tasks) with environment-variable-only API keys
(strict secret-hygiene validation), and tracks execution progress atomically in
a resumable JSON manifest keyed by ``(model_id, task_id, seed, prompt_version)``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional fallback for minimal stdlib envs
    yaml = None

VALID_STATUSES: Tuple[str, ...] = (
    "pending",
    "running",
    "completed",
    "failed_retryable",
    "failed_permanent",
    "skipped",
)

_SECRET_FIELD_NAMES = {"api_key", "secret", "password", "access_token", "auth_token"}
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)

DEFAULT_MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "model_id": "heuristic/right-shift-v1",
        "backend": "heuristic",
        "model_name": "right-shift-v1",
        "base_url_env": None,
        "api_key_env": None,
        "temperature": 0.0,
        "max_steps": 20,
        "budget_tokens": None,
        "est_tokens_per_episode": 18000,
        "cost_per_1m_tokens_usd": 0.0,
        "concurrency": 4,
    },
    {
        "model_id": "openai/qwen2.5-7b-vllm-base",
        "backend": "openai_compat",
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "base_url_env": "VLLM_BASE_URL",
        "api_key_env": "VLLM_API_KEY",
        "temperature": 0.0,
        "max_steps": 24,
        "budget_tokens": 64000,
        "est_tokens_per_episode": 28000,
        "cost_per_1m_tokens_usd": 0.0,
        "concurrency": 4,
    },
    {
        "model_id": "openai/qwen2.5-7b-resched-lora",
        "backend": "openai_compat",
        "model_name": "resched-qwen2.5-7b-lora",
        "base_url_env": "VLLM_LORA_BASE_URL",
        "api_key_env": "VLLM_API_KEY",
        "temperature": 0.0,
        "max_steps": 24,
        "budget_tokens": 64000,
        "est_tokens_per_episode": 24000,
        "cost_per_1m_tokens_usd": 0.0,
        "concurrency": 4,
    },
    {
        "model_id": "anthropic/claude-sonnet-4",
        "backend": "anthropic",
        "model_name": "claude-sonnet-4-20250514",
        "base_url_env": "ANTHROPIC_BASE_URL",
        "api_key_env": "ANTHROPIC_API_KEY",
        "temperature": 0.0,
        "max_steps": 24,
        "budget_tokens": 80000,
        "est_tokens_per_episode": 30000,
        "cost_per_1m_tokens_usd": 6.0,
        "concurrency": 2,
    },
    {
        "model_id": "openai/gemini-2.5-pro-compat",
        "backend": "openai_compat",
        "model_name": "gemini-2.5-pro",
        "base_url_env": "GEMINI_OPENAI_BASE_URL",
        "api_key_env": "GEMINI_API_KEY",
        "temperature": 0.0,
        "max_steps": 24,
        "budget_tokens": 80000,
        "est_tokens_per_episode": 30000,
        "cost_per_1m_tokens_usd": 3.5,
        "concurrency": 2,
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_key(model_id: str, task_id: str, seed: int, prompt_version: str) -> str:
    return f"{model_id}|{task_id}|{int(seed)}|{prompt_version}"


@dataclass(frozen=True)
class RunItem:
    model_id: str
    backend: str
    model_name: str
    suite: str
    task_id: str
    task_dir: str
    seed: int
    prompt_version: str
    max_steps: int
    budget_tokens: Optional[int]
    est_tokens: int
    est_cost_usd: float
    scenario: str = "unknown"
    factory_id: str = "unknown"

    @property
    def key(self) -> str:
        return make_run_key(self.model_id, self.task_id, self.seed, self.prompt_version)


@dataclass
class ManifestEntry:
    model_id: str
    task_id: str
    seed: int
    prompt_version: str
    status: str = "pending"
    attempts: int = 0
    trajectory_path: Optional[str] = None
    verdict: Optional[str] = None
    score: Optional[float] = None
    error: Optional[str] = None
    updated_at: str = field(default_factory=_utc_now)

    @property
    def key(self) -> str:
        return make_run_key(self.model_id, self.task_id, self.seed, self.prompt_version)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ManifestEntry":
        return cls(
            model_id=str(data["model_id"]),
            task_id=str(data["task_id"]),
            seed=int(data["seed"]),
            prompt_version=str(data["prompt_version"]),
            status=str(data.get("status", "pending")),
            attempts=int(data.get("attempts", 0)),
            trajectory_path=data.get("trajectory_path"),
            verdict=data.get("verdict"),
            score=float(data["score"]) if data.get("score") is not None else None,
            error=data.get("error"),
            updated_at=str(data.get("updated_at") or _utc_now()),
        )


@dataclass
class BatchPlan:
    total_matrix_items: int
    already_completed: int
    skipped_permanent: int
    runnable_count: int
    estimated_total_tokens: int
    estimated_total_cost_usd: float
    by_model: Dict[str, int]
    by_suite: Dict[str, int]
    missing_suites: List[str]
    runnable_items: List[RunItem]

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "total_matrix_items": self.total_matrix_items,
            "already_completed": self.already_completed,
            "skipped_permanent": self.skipped_permanent,
            "runnable_count": self.runnable_count,
            "estimated_total_tokens": self.estimated_total_tokens,
            "estimated_total_cost_usd": round(self.estimated_total_cost_usd, 4),
            "by_model": dict(sorted(self.by_model.items())),
            "by_suite": dict(sorted(self.by_suite.items())),
            "missing_suites": list(self.missing_suites),
        }


class RunManifest:
    """Atomic JSON progress tracker keyed by ``(model_id, task_id, seed, prompt_version)``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.entries: Dict[str, ManifestEntry] = {}
        if self.path.is_file():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        entries_raw = raw.get("entries", {})
        self.entries = {}
        if isinstance(entries_raw, dict):
            for k, v in entries_raw.items():
                entry = ManifestEntry.from_dict(v)
                self.entries[entry.key] = entry
        elif isinstance(entries_raw, list):
            for v in entries_raw:
                entry = ManifestEntry.from_dict(v)
                self.entries[entry.key] = entry

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "updated_at": _utc_now(),
            "count": len(self.entries),
            "status_counts": dict(sorted(Counter(e.status for e in self.entries.values()).items())),
            "entries": {k: self.entries[k].to_dict() for k in sorted(self.entries.keys())},
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp_path, self.path)

    def get(self, model_id: str, task_id: str, seed: int, prompt_version: str) -> Optional[ManifestEntry]:
        return self.entries.get(make_run_key(model_id, task_id, seed, prompt_version))

    def mark(
        self,
        model_id: str,
        task_id: str,
        seed: int,
        prompt_version: str,
        status: str,
        *,
        trajectory_path: Optional[str] = None,
        verdict: Optional[str] = None,
        score: Optional[float] = None,
        error: Optional[str] = None,
        increment_attempt: bool = False,
        autosave: bool = True,
    ) -> ManifestEntry:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid manifest status {status!r}; expected one of {VALID_STATUSES}")
        key = make_run_key(model_id, task_id, seed, prompt_version)
        existing = self.entries.get(key)
        attempts = (existing.attempts if existing else 0) + (1 if increment_attempt else 0)
        entry = ManifestEntry(
            model_id=model_id,
            task_id=task_id,
            seed=int(seed),
            prompt_version=prompt_version,
            status=status,
            attempts=attempts,
            trajectory_path=trajectory_path if trajectory_path is not None else (existing.trajectory_path if existing else None),
            verdict=verdict if verdict is not None else (existing.verdict if existing else None),
            score=score if score is not None else (existing.score if existing else None),
            error=error,
            updated_at=_utc_now(),
        )
        self.entries[key] = entry
        if autosave:
            self.save()
        return entry


def discover_suite_tasks(suite_dir: Path | str) -> List[Dict[str, str]]:
    """Discover task subdirectories read-only (reads public policies or private task_spec metadata)."""
    root = Path(suite_dir)
    if not root.is_dir():
        return []
    tasks: List[Dict[str, str]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        spec_path = child / "private_eval" / "task_spec.json"
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            tasks.append(
                {
                    "task_id": str(spec.get("task_id") or child.name),
                    "task_dir": str(child),
                    "factory_id": str(spec.get("factory_id") or "unknown"),
                    "scenario": str(spec.get("disruption", {}).get("scenario") or "unknown"),
                }
            )
        elif (child / "public_workspace").is_dir():
            tasks.append(
                {
                    "task_id": child.name,
                    "task_dir": str(child),
                    "factory_id": "unknown",
                    "scenario": "unknown",
                }
            )
    return tasks


def _scan_for_secrets(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _SECRET_FIELD_NAMES and isinstance(v, str) and v.strip():
                raise ValueError(
                    f"Secret-hygiene violation at {path}.{k}: hard-coded secret value forbidden; use api_key_env."
                )
            _scan_for_secrets(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_for_secrets(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        for pat in _SECRET_VALUE_PATTERNS:
            if pat.search(obj):
                raise ValueError(
                    f"Secret-hygiene violation at {path}: string matches credential token pattern."
                )


def validate_run_matrix(config: Dict[str, Any]) -> None:
    """Validate structure, numeric bounds, uniqueness, and secret hygiene of a run matrix config."""
    if not isinstance(config, dict):
        raise ValueError("run_matrix config must be a mapping")
    _scan_for_secrets(config)

    prompt_version = str(config.get("prompt_version") or "").strip()
    if not prompt_version:
        raise ValueError("run_matrix missing non-empty 'prompt_version'")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("run_matrix requires a non-empty list of integer 'seeds'")
    for s in seeds:
        if not isinstance(s, int):
            raise ValueError(f"Seed must be int, got {s!r}")

    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("run_matrix requires a non-empty list of 'models'")
    seen_models: Set[str] = set()
    for m in models:
        mid = str(m.get("model_id") or "").strip()
        if not mid:
            raise ValueError(f"Model entry missing 'model_id': {m!r}")
        if mid in seen_models:
            raise ValueError(f"Duplicate model_id in run_matrix: {mid!r}")
        seen_models.add(mid)
        if int(m.get("max_steps", 0)) <= 0:
            raise ValueError(f"Model {mid!r} must have max_steps > 0")
        if int(m.get("concurrency", 1)) <= 0:
            raise ValueError(f"Model {mid!r} must have concurrency > 0")

    suites = config.get("suites")
    if not isinstance(suites, list) or not suites:
        raise ValueError("run_matrix requires a non-empty list of 'suites'")
    seen_suites: Set[str] = set()
    for su in suites:
        sname = str(su.get("name") or "").strip()
        if not sname or not str(su.get("path") or "").strip():
            raise ValueError(f"Suite entry missing 'name' or 'path': {su!r}")
        if sname in seen_suites:
            raise ValueError(f"Duplicate suite name in run_matrix: {sname!r}")
        seen_suites.add(sname)


def build_run_matrix(
    *,
    suites: Optional[Sequence[Dict[str, Any]]] = None,
    models: Optional[Sequence[Dict[str, Any]]] = None,
    seeds: Sequence[int] = (42,),
    prompt_version: str = "resched_v1.0",
    manifest_path: Optional[str] = "eval_outputs/run_manifest.json",
    trajectories_dir: str = "eval_outputs/trajectories",
    leaderboards_dir: str = "eval_outputs/leaderboards",
    split_manifest: Optional[str] = None,
    allowed_splits: Optional[Sequence[str]] = None,
    scenario_filter: Optional[Sequence[str]] = None,
    resolve_tasks: bool = True,
) -> Dict[str, Any]:
    """Build a declarative ``run_matrix`` mapping ready to write as YAML."""
    suite_list = list(
        suites
        if suites is not None
        else [
            {"name": "tasks_v03", "path": "tasks_v03", "expected_tasks": 24, "optional": False},
            {"name": "expert_tasks_hard", "path": "expert_pack/tasks_hard", "expected_tasks": 12, "optional": True},
        ]
    )
    normalized_suites: List[Dict[str, Any]] = []
    for su in suite_list:
        entry = dict(su)
        if resolve_tasks:
            discovered = discover_suite_tasks(entry["path"])
            if discovered:
                entry["discovered_task_count"] = len(discovered)
                entry["tasks"] = [t["task_id"] for t in discovered]
            else:
                entry["discovered_task_count"] = 0
                entry.setdefault("tasks", [])
        normalized_suites.append(entry)

    config: Dict[str, Any] = {
        "schema_version": "1.0",
        "benchmark": "ReschedBench",
        "prompt_version": prompt_version,
        "seeds": [int(s) for s in seeds],
        "output": {
            "manifest_path": manifest_path,
            "trajectories_dir": trajectories_dir,
            "leaderboards_dir": leaderboards_dir,
        },
        "filters": {
            "split_manifest": split_manifest,
            "allowed_splits": list(allowed_splits) if allowed_splits is not None else None,
            "scenarios": list(scenario_filter) if scenario_filter is not None else None,
        },
        "suites": normalized_suites,
        "models": [dict(m) for m in (models if models is not None else DEFAULT_MODEL_SPECS)],
    }
    validate_run_matrix(config)
    return config


def write_run_matrix(config: Dict[str, Any], path: Path | str) -> Path:
    validate_run_matrix(config)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    else:  # pragma: no cover - JSON is valid YAML 1.2
        text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def load_run_matrix(path: Path | str) -> Dict[str, Any]:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(raw_text)
    else:  # pragma: no cover
        data = json.loads(raw_text)
    validate_run_matrix(data)
    return data


def _load_split_task_map(split_manifest_path: str) -> Dict[str, str]:
    raw = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for key, split_name in (
        ("train_tasks", "train"),
        ("val_tasks", "val"),
        ("test_tasks", "test"),
        ("heldout_tasks", "test"),
    ):
        for entry in raw.get(key, []):
            mapping[str(entry["task_id"])] = split_name
    return mapping


def plan_batch_run(
    config: Dict[str, Any],
    *,
    manifest: Optional[RunManifest] = None,
    base_dir: Optional[Path | str] = None,
    model_filter: Optional[Iterable[str]] = None,
    retry_permanent: bool = False,
) -> BatchPlan:
    """Dry-run planner expanding ``run_matrix`` and skipping completed keys in ``manifest``."""
    validate_run_matrix(config)
    root = Path(base_dir) if base_dir is not None else Path(".")
    prompt_version = str(config["prompt_version"])
    seeds = [int(s) for s in config["seeds"]]

    filters = config.get("filters") or {}
    split_manifest_ref = filters.get("split_manifest")
    allowed_splits_raw = filters.get("allowed_splits")
    allowed_splits = set(allowed_splits_raw) if allowed_splits_raw else None
    scenario_filter = set(filters["scenarios"]) if filters.get("scenarios") else None
    model_allow = set(model_filter) if model_filter is not None else None

    split_map: Dict[str, str] = {}
    if split_manifest_ref:
        sm_path = Path(split_manifest_ref)
        if not sm_path.is_absolute():
            sm_path = root / sm_path
        if sm_path.is_file():
            split_map = _load_split_task_map(str(sm_path))

    # Resolve suites & tasks
    resolved_tasks: List[Tuple[str, Dict[str, str]]] = []
    missing_suites: List[str] = []
    for su in config["suites"]:
        sname = str(su["name"])
        spath = Path(str(su["path"]))
        if not spath.is_absolute():
            spath = root / spath
        discovered = discover_suite_tasks(spath)
        if not discovered:
            if not su.get("optional", False) and not su.get("tasks"):
                raise FileNotFoundError(f"Required suite directory missing or empty: {spath}")
            missing_suites.append(sname)
            continue

        allowed_ids = set(su["tasks"]) if su.get("tasks") else None
        for t in discovered:
            if allowed_ids is not None and t["task_id"] not in allowed_ids:
                continue
            if scenario_filter is not None and t["scenario"] not in scenario_filter:
                continue
            if allowed_splits is not None and split_map:
                sp = split_map.get(t["task_id"])
                if sp not in allowed_splits:
                    continue
            resolved_tasks.append((sname, t))

    total_matrix = 0
    already_completed = 0
    skipped_permanent = 0
    runnable: List[RunItem] = []
    seen_keys: Set[str] = set()
    by_model: Counter[str] = Counter()
    by_suite: Counter[str] = Counter()
    est_tokens_total = 0
    est_cost_total = 0.0

    for m in config["models"]:
        mid = str(m["model_id"])
        if model_allow is not None and mid not in model_allow:
            continue
        est_tok = int(m.get("est_tokens_per_episode") or 20000)
        rate = float(m.get("cost_per_1m_tokens_usd") or 0.0)
        est_cost = est_tok * rate / 1_000_000.0
        for sname, t in resolved_tasks:
            for seed in seeds:
                key = make_run_key(mid, t["task_id"], seed, prompt_version)
                if key in seen_keys:
                    raise ValueError(f"Duplicate expanded matrix key: {key!r}")
                seen_keys.add(key)
                total_matrix += 1

                if manifest is not None and key in manifest.entries:
                    st = manifest.entries[key].status
                    if st == "completed":
                        already_completed += 1
                        continue
                    if st == "failed_permanent" and not retry_permanent:
                        skipped_permanent += 1
                        continue

                item = RunItem(
                    model_id=mid,
                    backend=str(m.get("backend", "openai_compat")),
                    model_name=str(m.get("model_name", mid)),
                    suite=sname,
                    task_id=t["task_id"],
                    task_dir=t["task_dir"],
                    seed=seed,
                    prompt_version=prompt_version,
                    max_steps=int(m.get("max_steps", 24)),
                    budget_tokens=int(m["budget_tokens"]) if m.get("budget_tokens") is not None else None,
                    est_tokens=est_tok,
                    est_cost_usd=round(est_cost, 6),
                    scenario=t["scenario"],
                    factory_id=t["factory_id"],
                )
                runnable.append(item)
                by_model[mid] += 1
                by_suite[sname] += 1
                est_tokens_total += est_tok
                est_cost_total += est_cost

    return BatchPlan(
        total_matrix_items=total_matrix,
        already_completed=already_completed,
        skipped_permanent=skipped_permanent,
        runnable_count=len(runnable),
        estimated_total_tokens=est_tokens_total,
        estimated_total_cost_usd=round(est_cost_total, 4),
        by_model=dict(by_model),
        by_suite=dict(by_suite),
        missing_suites=missing_suites,
        runnable_items=runnable,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wave-3 multi-model benchmark matrix & resumable dry-run planner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate a run_matrix.yaml file.")
    p_gen.add_argument("--out", required=True, help="Output YAML path (e.g. run_matrix.yaml).")
    p_gen.add_argument("--tasks-v03", default="tasks_v03", help="Path to tasks_v03 suite directory.")
    p_gen.add_argument("--tasks-hard", default="expert_pack/tasks_hard", help="Path to optional tasks_hard suite directory.")
    p_gen.add_argument("--seeds", default="42", help="Comma-separated integer seeds.")
    p_gen.add_argument("--prompt-version", default="resched_v1.0")
    p_gen.add_argument("--manifest", default="eval_outputs/run_manifest.json")
    p_gen.add_argument("--split-manifest", default=None)

    p_plan = sub.add_parser("plan", help="Dry-run plan remaining episodes from run_matrix.yaml.")
    p_plan.add_argument("--matrix", required=True, help="Path to run_matrix.yaml.")
    p_plan.add_argument("--manifest", default=None, help="Override manifest path.")
    p_plan.add_argument("--base-dir", default=".", help="Base dir for relative suite paths.")
    p_plan.add_argument("--models", default=None, help="Comma-separated subset of model_ids.")
    p_plan.add_argument("--retry-permanent", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.cmd == "generate":
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        suites = [
            {"name": "tasks_v03", "path": args.tasks_v03, "expected_tasks": 24, "optional": False},
            {"name": "expert_tasks_hard", "path": args.tasks_hard, "expected_tasks": 12, "optional": True},
        ]
        cfg = build_run_matrix(
            suites=suites,
            seeds=seeds,
            prompt_version=args.prompt_version,
            manifest_path=args.manifest,
            split_manifest=args.split_manifest,
            resolve_tasks=True,
        )
        out = write_run_matrix(cfg, args.out)
        print(json.dumps({"written": str(out), "suites": cfg["suites"]}, indent=2))
        return 0

    cfg = load_run_matrix(args.matrix)
    m_path = args.manifest or (cfg.get("output") or {}).get("manifest_path")
    manifest = RunManifest(m_path) if m_path else None
    model_filter = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else None
    plan = plan_batch_run(
        cfg,
        manifest=manifest,
        base_dir=args.base_dir,
        model_filter=model_filter,
        retry_permanent=args.retry_permanent,
    )
    print(json.dumps(plan.summary_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
