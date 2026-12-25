"""Standalone Gymnasium-compatible Multi-Turn RL Environment for ReschedBench.

Zero hard external dependencies (does NOT import ``gymnasium``, ``verl``, or ``torch``).
Implements the Gymnasium ``reset()`` / ``step()`` / ``render()`` / ``close()`` contract
plus **O(1) in-memory copy-on-write ``snapshot()`` / ``restore()`` / ``rollback()``
and ``fork_group(G)``** engineered specifically for GRPO group rollouts.

Security & isolation guarantees
-------------------------------
- Mounts strictly from ``<task_dir>/public_workspace/``; ``private_eval/`` is NEVER
  copied, listed, read, or exposed in any observation.
- Every tool call validates paths against traversal, absolute paths, drive letters,
  alternate data streams, symlinks, and ``private_eval`` access.
- ``run_python`` runs inside a dedicated clean-room temp directory with a cross-platform
  default-deny ``sys.addaudithook`` under ``python -I -S -B``, blocking ``private_eval``,
  ``ortools``, ``resched_bench``, network, and subprocess escapes.
- ``snapshot()``, ``restore()``, ``fork()``, and ``fork_group(G)`` share immutable
  in-memory byte mappings and persistent step nodes in O(1) per snapshot/branch,
  lazily materializing per-branch clean-room temp directories only when disk-backed
  execution or external verification runs.
- Enforces strict ``max_steps`` budgets: reaching ``max_steps`` without calling ``finish``
  sets ``truncated=True`` and passes ``truncated=True, submitted=False`` to the
  anti-reward-hack :class:`GRPORewardShaper` so truncated trajectories can NEVER
  obtain full PASS reward.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from resched_bench.sandbox import PYTHON_GUARD_SOURCE, SnapshotIntegrityError, _python_child_env
from resched_bench.verifier import _parse_change_log, verify_workspace

from .grpo_reward import GRPORewardBreakdown, GRPORewardConfig, GRPORewardShaper

__all__ = [
    "EnvSnapshot",
    "ReschedMultiTurnEnv",
    "SnapshotIntegrityError",
    "SpaceSpec",
    "compute_files_hash",
    "parse_action",
]


@dataclass(frozen=True)
class SpaceSpec:
    """Lightweight duck-typed Gymnasium space descriptor (no hard ``gymnasium`` import)."""

    name: str
    dtype: str
    schema: Mapping[str, Any]

    def contains(self, value: Any) -> bool:
        if self.name == "Dict":
            return isinstance(value, Mapping)
        if self.name == "Action":
            return isinstance(value, (str, Mapping))
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "schema": dict(self.schema)}


@dataclass(frozen=True)
class _StepNode:
    """Persistent immutable singly-linked list node enabling O(1) append, snapshot, and fork."""

    step: Mapping[str, Any]
    prev: Optional["_StepNode"]
    length: int


@dataclass(frozen=True)
class EnvSnapshot:
    """O(1) immutable in-memory snapshot of workspace files, trajectory prefix, and RNG state."""

    snap_id: str
    task_dir: Path
    files: Mapping[str, bytes]
    state_hash: str
    workspace_init_hash: str
    steps_tail: Optional[_StepNode]
    step_count: int
    terminated: bool
    truncated: bool
    submitted: bool
    final_answer: Optional[str]
    schema_checked_ok: bool
    tool_error_count: int
    cumulative_reward: float
    rng_state: Tuple[Any, ...]
    seed: int
    last_tool: Optional[str]
    last_ok: Optional[bool]
    last_observation: Any
    last_error: Optional[str]


def compute_files_hash(files: Mapping[str, bytes]) -> str:
    """Deterministic SHA-256 byte-identical to ``resched_bench.workspace.compute_dir_fingerprint``."""
    h = hashlib.sha256()
    for rel in sorted(files.keys()):
        data = files[rel]
        h.update(b"PATH:")
        h.update(rel.encode("utf-8"))
        h.update(b"\0LEN:")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0DATA:")
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


def _load_public_workspace_files(task_dir: Path) -> Mapping[str, bytes]:
    public_src = task_dir / "public_workspace"
    if not public_src.is_dir():
        raise FileNotFoundError(f"Missing public_workspace in task dir: {public_src}")
    files: Dict[str, bytes] = {}
    for item in sorted(public_src.rglob("*"), key=lambda p: p.relative_to(public_src).as_posix()):
        if item.is_file():
            rel = item.relative_to(public_src).as_posix()
            if "private_eval" in rel.lower().split("/"):
                continue
            files[rel] = item.read_bytes()
    return MappingProxyType(files)


def _normalize_rel_path(rel_path: str, *, allow_root: bool = False) -> str:
    """Strict sandbox path normalization rejecting traversal, absolute paths, and private_eval."""
    if not isinstance(rel_path, str):
        raise PermissionError("Path must be a string")
    if "\x00" in rel_path:
        raise PermissionError("NUL byte in path is blocked")
    raw = rel_path.strip().replace("\\", "/")
    if not raw or raw == ".":
        if allow_root:
            return ""
        raise PermissionError(f"Invalid empty file path: {rel_path!r}")
    if raw.startswith("/") or os.path.isabs(rel_path) or ":" in raw:
        raise PermissionError(f"Absolute path or drive/stream specifier escapes sandbox: {rel_path!r}")
    parts: List[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise PermissionError(f"Path traversal escapes sandbox root: {rel_path!r}")
        if part.lower() == "private_eval" or "private_eval" in part.lower():
            raise PermissionError(f"Access to private_eval is blocked: {rel_path!r}")
        parts.append(part)
    if not parts:
        if allow_root:
            return ""
        raise PermissionError(f"Path resolves to sandbox root, expected a file: {rel_path!r}")
    return "/".join(parts)


def _check_workspace_schema(files: Mapping[str, bytes]) -> Tuple[bool, List[str]]:
    """Validate deliverable CSV/JSON syntactic schema strictly from public workspace files."""
    issues: List[str] = []

    rev_bytes = files.get("revised_schedule.csv")
    if rev_bytes is None:
        issues.append("missing revised_schedule.csv")
    else:
        try:
            text = rev_bytes.decode("utf-8")
            reader = csv.DictReader(io.StringIO(text))
            req = {"job_id", "op_idx", "machine_id", "start", "end"}
            if not reader.fieldnames or not req.issubset(set(reader.fieldnames)):
                issues.append(f"invalid revised_schedule.csv header: {reader.fieldnames}")
            else:
                seen = set()
                row_count = 0
                for idx, row in enumerate(reader, start=2):
                    row_count += 1
                    jid = (row.get("job_id") or "").strip()
                    mid = (row.get("machine_id") or "").strip()
                    if not jid or not mid:
                        issues.append(f"row {idx} has empty job_id or machine_id")
                        break
                    op_idx = int(str(row["op_idx"]).strip())
                    start = int(str(row["start"]).strip())
                    end = int(str(row["end"]).strip())
                    if start < 0 or end <= start:
                        issues.append(f"row {idx} has invalid interval [{start}, {end})")
                        break
                    key = (jid, op_idx)
                    if key in seen:
                        issues.append(f"duplicate operation key {key} at row {idx}")
                        break
                    seen.add(key)
                if row_count == 0:
                    issues.append("revised_schedule.csv contains no schedule rows")
        except Exception as exc:
            issues.append(f"invalid revised_schedule.csv: {exc}")

    clog_bytes = files.get("change_log.json")
    if clog_bytes is None:
        issues.append("missing change_log.json")
    else:
        try:
            _parse_change_log(clog_bytes.decode("utf-8"))
        except Exception as exc:
            issues.append(f"invalid change_log.json: {exc}")

    return (len(issues) == 0), issues


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def parse_action(action_json_or_dict: Union[str, Mapping[str, Any]]) -> Tuple[str, Dict[str, Any], str]:
    """Parse canonical, OpenAI/verl ``<tool_call>``, or raw JSON actions into ``(tool, args, thought)``."""
    thought = ""
    raw_obj: Any
    if isinstance(action_json_or_dict, Mapping):
        raw_obj = dict(action_json_or_dict)
    elif isinstance(action_json_or_dict, str):
        text = action_json_or_dict.strip()
        if not text:
            raise ValueError("Empty action string")
        think_match = _THINK_TAG_RE.search(text)
        if think_match:
            thought = think_match.group(1).strip()
        m = _TOOL_CALL_TAG_RE.search(text) or _CODE_FENCE_RE.search(text)
        payload = m.group(1) if m else text
        raw_obj = json.loads(payload)
    else:
        raise ValueError(f"Action must be a JSON string or dict, got {type(action_json_or_dict).__name__}")

    if not isinstance(raw_obj, Mapping):
        raise ValueError("Action JSON must decode to an object")

    tool_raw = raw_obj.get("tool") or raw_obj.get("name") or raw_obj.get("action")
    if not isinstance(tool_raw, str) or not tool_raw.strip():
        raise ValueError("Action object must contain non-empty 'tool' or 'name' field")
    tool = tool_raw.strip().split(":", 1)[-1]

    if "args" in raw_obj:
        args_raw = raw_obj["args"]
    elif "arguments" in raw_obj:
        args_raw = raw_obj["arguments"]
    else:
        args_raw = {}

    if isinstance(args_raw, str):
        args_raw = json.loads(args_raw) if args_raw.strip() else {}
    if args_raw is None:
        args_raw = {}
    if not isinstance(args_raw, Mapping):
        raise ValueError("Action 'args'/'arguments' must be a JSON object")

    if raw_obj.get("thought"):
        thought = str(raw_obj["thought"])

    return tool, dict(args_raw), thought


def _cleanup_dir(path_str: str) -> None:
    if path_str and os.path.exists(path_str):
        shutil.rmtree(path_str, ignore_errors=True)


class ReschedMultiTurnEnv:
    """Gymnasium-compatible multi-turn tool-use environment with O(1) snapshot/fork for GRPO."""

    metadata: Dict[str, Any] = {"render_modes": ["ansi", "dict"]}

    def __init__(
        self,
        task_dir: Path | str | None = None,
        *,
        max_steps: int = 16,
        allow_python: bool = True,
        python_timeout_s: float = 15.0,
        reward_config: Optional[GRPORewardConfig] = None,
        branch_id: str = "root",
    ) -> None:
        if int(max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self._default_task_dir: Optional[Path] = Path(task_dir).resolve() if task_dir is not None else None
        self.task_dir: Optional[Path] = self._default_task_dir
        self.max_steps: int = int(max_steps)
        self.allow_python: bool = bool(allow_python)
        self.python_timeout_s: float = float(python_timeout_s)
        self.reward_shaper = GRPORewardShaper(config=reward_config)
        self.branch_id: str = str(branch_id)

        self.observation_space = SpaceSpec(
            name="Dict",
            dtype="object",
            schema={
                "task_name": "string",
                "state_hash": "sha256_hex",
                "workspace_files": "list[str]",
                "disruption_notice": "string",
                "tools": "list[ToolSchema]",
                "step_count": "int",
                "max_steps": "int",
                "steps_remaining": "int",
                "terminated": "bool",
                "truncated": "bool",
                "last_tool": "optional[str]",
                "last_ok": "optional[bool]",
                "last_observation": "any",
                "last_error": "optional[str]",
            },
        )
        self.action_space = SpaceSpec(
            name="Action",
            dtype="object",
            schema={
                "accepted_forms": [
                    '{"tool": "<name>", "args": {...}, "thought": "..."}',
                    '{"name": "<name>", "arguments": {...}}',
                    '<tool_call>{"name": "<name>", "arguments": {...}}</tool_call>',
                ]
            },
        )

        # Immutable copy-on-write state
        self._files: Mapping[str, bytes] = MappingProxyType({})
        self._state_hash: str = ""
        self._workspace_init_hash: str = ""
        self._steps_tail: Optional[_StepNode] = None
        self._step_count: int = 0
        self._terminated: bool = False
        self._truncated: bool = False
        self._submitted: bool = False
        self._final_answer: Optional[str] = None
        self._schema_checked_ok: bool = False
        self._tool_error_count: int = 0
        self._cumulative_reward: float = 0.0
        self._seed: int = 0
        self._rng: random.Random = random.Random(0)
        self._last_tool: Optional[str] = None
        self._last_ok: Optional[bool] = None
        self._last_observation: Any = None
        self._last_error: Optional[str] = None
        self._last_verification: Optional[Dict[str, Any]] = None
        self._last_reward_breakdown: Optional[GRPORewardBreakdown] = None

        # O(1) in-memory snapshot registry
        self._snap_counter: int = 0
        self._snapshots: Dict[str, EnvSnapshot] = {}
        self._latest_snap_id: Optional[str] = None

        # Lazily materialized clean-room temp directory (strictly per-instance!)
        self._temp_root: Optional[Path] = None
        self._temp_finalizer: Optional[weakref.finalize] = None
        self._disk_synced_hash: Optional[str] = None

    # ------------------------------------------------------------------ properties

    @property
    def state_hash(self) -> str:
        return self._state_hash

    @property
    def workspace_init_hash(self) -> str:
        return self._workspace_init_hash

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def submitted(self) -> bool:
        return self._submitted

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """Materialize step history in chronological order without mutating internal linked nodes."""
        rev: List[Dict[str, Any]] = []
        node = self._steps_tail
        while node is not None:
            rev.append(dict(node.step))
            node = node.prev
        rev.reverse()
        return rev

    @property
    def workspace_dir(self) -> Path:
        """Return this instance's isolated clean-room workspace dir, syncing lazily from memory."""
        return self.materialize_workspace()

    def list_tools(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = [
            {
                "name": "list_files",
                "description": "List files inside the isolated workspace.",
                "parameters": [{"name": "path", "type": "str", "default": "."}],
            },
            {
                "name": "read_file",
                "description": "Read a UTF-8 text file inside the workspace.",
                "parameters": [{"name": "path", "type": "str"}],
            },
            {
                "name": "write_file",
                "description": "Create or overwrite a UTF-8 file inside the workspace.",
                "parameters": [{"name": "path", "type": "str"}, {"name": "content", "type": "str"}],
            },
            {
                "name": "check_schema",
                "description": "Validate revised_schedule.csv and change_log.json format (no hidden solution access).",
                "parameters": [],
            },
            {
                "name": "finish",
                "description": "Submit deliverables for external independent verification.",
                "parameters": [{"name": "answer", "type": "str", "default": ""}],
            },
        ]
        if self.allow_python:
            tools.insert(
                3,
                {
                    "name": "run_python",
                    "description": "Execute a guarded Python snippet inside the confined workspace directory.",
                    "parameters": [{"name": "code", "type": "str"}],
                },
            )
        return tools

    # ------------------------------------------------------------------ lazy clean-room disk sync

    def _ensure_temp_root(self) -> Path:
        if self._temp_root is None or not self._temp_root.exists():
            root = Path(tempfile.mkdtemp(prefix=f"resched_gym_{self.branch_id}_"))
            self._temp_root = root
            self._temp_finalizer = weakref.finalize(self, _cleanup_dir, str(root))
            self._disk_synced_hash = None
        return self._temp_root

    def materialize_workspace(self) -> Path:
        """Ensure this instance's isolated temp directory matches the in-memory workspace bit-for-bit."""
        if self.task_dir is None:
            raise RuntimeError("Environment has not been reset yet.")
        root = self._ensure_temp_root()
        ws_dir = root / "workspace"
        if self._disk_synced_hash == self._state_hash and ws_dir.is_dir():
            return ws_dir
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        ws_dir.mkdir(parents=True, exist_ok=True)
        for rel in sorted(self._files.keys()):
            target = ws_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self._files[rel])
        self._disk_synced_hash = self._state_hash
        return ws_dir

    def _sync_from_disk(self, ws_dir: Path) -> None:
        new_files: Dict[str, bytes] = {}
        for item in sorted(ws_dir.rglob("*"), key=lambda p: p.relative_to(ws_dir).as_posix()):
            if item.is_file():
                rel = item.relative_to(ws_dir).as_posix()
                parts = rel.split("/")
                if "__pycache__" in parts or ".no_pycache" in parts or item.suffix in (".pyc", ".pyo"):
                    continue
                new_files[rel] = item.read_bytes()
        self._files = MappingProxyType(new_files)
        self._state_hash = compute_files_hash(self._files)
        self._disk_synced_hash = self._state_hash

    # ------------------------------------------------------------------ observation builder

    def get_observation(self) -> Dict[str, Any]:
        """Build public-only observation dict (strictly zero ``private_eval`` exposure)."""
        notice_bytes = self._files.get("disruption_notice.md", b"")
        return {
            "task_name": self.task_dir.name if self.task_dir is not None else "",
            "state_hash": self._state_hash,
            "workspace_files": sorted(self._files.keys()),
            "disruption_notice": notice_bytes.decode("utf-8", errors="replace"),
            "tools": self.list_tools(),
            "step_count": self._step_count,
            "max_steps": self.max_steps,
            "steps_remaining": max(0, self.max_steps - self._step_count),
            "terminated": self._terminated,
            "truncated": self._truncated,
            "last_tool": self._last_tool,
            "last_ok": self._last_ok,
            "last_observation": self._last_observation,
            "last_error": self._last_error,
        }

    # ------------------------------------------------------------------ reset

    def reset(
        self,
        task_dir: Path | str | int | None = None,
        seed: Optional[int] = None,
        *,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset environment from immutable ``public_workspace/`` and return ``(obs, info)``.

        Supports both ``env.reset(task_dir, seed)`` and Gymnasium ``env.reset(seed=..., options=...)``.
        """
        opts = dict(options or {})
        if isinstance(task_dir, int) and seed is None and self._default_task_dir is not None:
            seed = task_dir
            task_dir = None

        resolved_dir = task_dir if task_dir is not None else opts.get("task_dir", self._default_task_dir)
        if resolved_dir is None:
            raise ValueError("task_dir must be provided to ReschedMultiTurnEnv.__init__ or reset(task_dir, seed)")
        self.task_dir = Path(resolved_dir).resolve()
        if self._default_task_dir is None:
            self._default_task_dir = self.task_dir

        if "max_steps" in opts:
            ms = int(opts["max_steps"])
            if ms < 1:
                raise ValueError(f"max_steps must be >= 1, got {ms}")
            self.max_steps = ms

        self._seed = 0 if seed is None else int(seed)
        self._rng = random.Random(self._seed)

        # Load strictly from public_workspace/ (never reads private_eval/)
        self._files = _load_public_workspace_files(self.task_dir)
        self._state_hash = compute_files_hash(self._files)
        self._workspace_init_hash = self._state_hash
        self._disk_synced_hash = None

        self._steps_tail = None
        self._step_count = 0
        self._terminated = False
        self._truncated = False
        self._submitted = False
        self._final_answer = None
        self._schema_checked_ok = False
        self._tool_error_count = 0
        self._cumulative_reward = 0.0
        self._last_tool = None
        self._last_ok = None
        self._last_observation = None
        self._last_error = None
        self._last_verification = None
        self._last_reward_breakdown = None

        self._snap_counter = 0
        self._snapshots.clear()
        self._latest_snap_id = None
        root_snap = self.snapshot()

        obs = self.get_observation()
        info = {
            "state_hash": self._state_hash,
            "workspace_init_hash": self._workspace_init_hash,
            "root_snap_id": root_snap.snap_id,
            "seed": self._seed,
            "branch_id": self.branch_id,
            "task_name": self.task_dir.name,
            "step_count": 0,
            "max_steps": self.max_steps,
            "private_eval_visible": False,
        }
        return obs, info

    # ------------------------------------------------------------------ O(1) snapshot / restore / fork

    def snapshot(self) -> EnvSnapshot:
        """Capture an O(1) immutable in-memory snapshot (zero disk I/O, zero byte copies)."""
        if self.task_dir is None:
            raise RuntimeError("Cannot snapshot before reset()")
        self._snap_counter += 1
        snap_id = f"snap_{self._snap_counter:04d}"
        snap = EnvSnapshot(
            snap_id=snap_id,
            task_dir=self.task_dir,
            files=self._files,
            state_hash=self._state_hash,
            workspace_init_hash=self._workspace_init_hash,
            steps_tail=self._steps_tail,
            step_count=self._step_count,
            terminated=self._terminated,
            truncated=self._truncated,
            submitted=self._submitted,
            final_answer=self._final_answer,
            schema_checked_ok=self._schema_checked_ok,
            tool_error_count=self._tool_error_count,
            cumulative_reward=self._cumulative_reward,
            rng_state=self._rng.getstate(),
            seed=self._seed,
            last_tool=self._last_tool,
            last_ok=self._last_ok,
            last_observation=self._last_observation,
            last_error=self._last_error,
        )
        self._snapshots[snap_id] = snap
        self._latest_snap_id = snap_id
        return snap

    def restore(self, snap: Union[EnvSnapshot, str]) -> str:
        """Restore environment state in O(1) from an ``EnvSnapshot`` or snapshot ID and verify SHA-256."""
        if isinstance(snap, str):
            if snap not in self._snapshots:
                raise KeyError(f"Unknown snapshot id: {snap!r}")
            target = self._snapshots[snap]
        elif isinstance(snap, EnvSnapshot):
            target = snap
        else:
            raise TypeError(f"Expected EnvSnapshot or str snap_id, got {type(snap).__name__}")

        self.task_dir = target.task_dir
        self._files = target.files
        self._state_hash = target.state_hash
        self._workspace_init_hash = target.workspace_init_hash
        self._steps_tail = target.steps_tail
        self._step_count = target.step_count
        self._terminated = target.terminated
        self._truncated = target.truncated
        self._submitted = target.submitted
        self._final_answer = target.final_answer
        self._schema_checked_ok = target.schema_checked_ok
        self._tool_error_count = target.tool_error_count
        self._cumulative_reward = target.cumulative_reward
        self._seed = target.seed
        self._rng = random.Random()
        self._rng.setstate(target.rng_state)
        self._last_tool = target.last_tool
        self._last_ok = target.last_ok
        self._last_observation = target.last_observation
        self._last_error = target.last_error
        self._last_verification = None
        self._last_reward_breakdown = None
        if self._disk_synced_hash != self._state_hash:
            self._disk_synced_hash = None

        verified = compute_files_hash(self._files)
        if verified != target.state_hash:
            raise SnapshotIntegrityError(
                f"Snapshot {target.snap_id} integrity mismatch: expected {target.state_hash}, got {verified}"
            )
        return verified

    def rollback(self, snap: Optional[Union[EnvSnapshot, str]] = None) -> str:
        """Roll back to ``snap`` (or the most recent snapshot if omitted) and return verified SHA-256."""
        if snap is None:
            if self._latest_snap_id is None:
                raise RuntimeError("No snapshot available to roll back to; call reset() or snapshot() first.")
            snap = self._latest_snap_id
        return self.restore(snap)

    def _clone_from_snapshot(self, snap: EnvSnapshot, branch_id: str, seed: int) -> "ReschedMultiTurnEnv":
        clone = ReschedMultiTurnEnv(
            task_dir=snap.task_dir,
            max_steps=self.max_steps,
            allow_python=self.allow_python,
            python_timeout_s=self.python_timeout_s,
            reward_config=self.reward_shaper.config,
            branch_id=branch_id,
        )
        clone.restore(snap)
        clone._seed = int(seed)
        clone._rng = random.Random(clone._seed)
        # Seed clone's local snapshot table with the fork point so the clone can roll back independently.
        clone._snapshots[snap.snap_id] = snap
        clone._latest_snap_id = snap.snap_id
        clone._snap_counter = self._snap_counter
        return clone

    def fork(self, *, branch_id: Optional[str] = None, seed: Optional[int] = None) -> "ReschedMultiTurnEnv":
        """Create one O(1) isolated sibling environment forked from the exact current state."""
        snap = self.snapshot()
        bid = branch_id or f"{self.branch_id}_fork"
        bseed = self._seed if seed is None else int(seed)
        child = self._clone_from_snapshot(snap, bid, bseed)
        if child.state_hash != snap.state_hash:
            raise SnapshotIntegrityError(f"Fork {bid} hash mismatch: {child.state_hash} != {snap.state_hash}")
        return child

    def fork_group(self, group_size: int, *, seed_offset: int = 0) -> List["ReschedMultiTurnEnv"]:
        """Fork ``G`` byte-identical isolated sibling environments for GRPO group rollouts.

        All ``G`` branches share the exact initial ``state_hash`` via O(1) copy-on-write
        in-memory snapshots and own independent clean-room temp directories on demand,
        guaranteeing zero cross-rollout contamination.
        """
        g = int(group_size)
        if g < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        snap = self.snapshot()
        branches: List[ReschedMultiTurnEnv] = []
        for idx in range(g):
            bid = f"{self.branch_id}_g{idx}"
            bseed = self._seed * 1009 + int(seed_offset) + idx
            branch = self._clone_from_snapshot(snap, bid, bseed)
            if branch.state_hash != snap.state_hash:
                raise SnapshotIntegrityError(
                    f"GRPO branch {bid} hash mismatch: {branch.state_hash} != {snap.state_hash}"
                )
            branches.append(branch)
        return branches

    # ------------------------------------------------------------------ private_eval terminal grading

    def _read_private_metadata_for_eval(self) -> Tuple[bool, float]:
        """Strictly internal terminal-only reader for clean-control flag and pass threshold."""
        assert self.task_dir is not None
        spec_path = self.task_dir / "private_eval" / "task_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        is_clean = spec.get("disruption", {}).get("scenario") == "clean_no_conflict"
        pass_gap_pct = float(spec.get("scoring_thresholds", {}).get("pass_gap_pct", 10.0))
        return is_clean, pass_gap_pct

    def compute_reward(
        self,
        *,
        truncated: Optional[bool] = None,
        submitted: Optional[bool] = None,
    ) -> Tuple[GRPORewardBreakdown, Dict[str, Any]]:
        """Run independent external verification on the isolated workspace and return ``(breakdown, report_dict)``."""
        if self.task_dir is None:
            raise RuntimeError("Cannot compute reward before reset()")
        ws_dir = self.materialize_workspace()
        report = verify_workspace(self.task_dir, ws_dir)
        rep_dict = report.to_dict()
        is_clean, pass_gap_pct = self._read_private_metadata_for_eval()
        schema_clean, _ = _check_workspace_schema(self._files)

        eff_truncated = self._truncated if truncated is None else bool(truncated)
        eff_submitted = self._submitted if submitted is None else bool(submitted)

        breakdown = self.reward_shaper.score_report(
            rep_dict,
            is_clean_control=is_clean,
            truncated=eff_truncated,
            submitted=eff_submitted,
            terminal_schema_clean=schema_clean,
            schema_checked=self._schema_checked_ok,
            tool_error_count=self._tool_error_count,
            step_count=self._step_count,
            pass_gap_pct=pass_gap_pct,
        )
        return breakdown, rep_dict

    # ------------------------------------------------------------------ tool execution

    def _execute_tool(self, tool: str, args: Dict[str, Any]) -> Tuple[bool, Any, Optional[str], int, bool]:
        """Execute one tool strictly within the isolated workspace; returns ``(ok, obs, error, code, is_final)``."""
        try:
            if tool == "list_files":
                rel = _normalize_rel_path(str(args.get("path", ".")), allow_root=True)
                if not rel:
                    return True, sorted(self._files.keys()), None, 0, False
                if rel in self._files:
                    return True, [rel], None, 0, False
                prefix = rel + "/"
                matched = sorted(k for k in self._files.keys() if k.startswith(prefix))
                if not matched:
                    return False, None, f"Path not found: {args.get('path')}", 4040, False
                return True, matched, None, 0, False

            if tool == "read_file":
                if "path" not in args:
                    return False, None, "read_file requires 'path'", 4002, False
                rel = _normalize_rel_path(str(args["path"]))
                data = self._files.get(rel)
                if data is None:
                    return False, None, f"File not found: {args['path']}", 4040, False
                return True, data.decode("utf-8"), None, 0, False

            if tool == "write_file":
                if "path" not in args or "content" not in args:
                    return False, None, "write_file requires 'path' and 'content'", 4002, False
                rel = _normalize_rel_path(str(args["path"]))
                encoded = str(args["content"]).encode("utf-8")
                updated = dict(self._files)
                updated[rel] = encoded
                self._files = MappingProxyType(updated)
                self._state_hash = compute_files_hash(self._files)
                self._disk_synced_hash = None
                return True, f"Wrote {len(encoded)} bytes to {rel}", None, 0, False

            if tool == "check_schema":
                valid, issues = _check_workspace_schema(self._files)
                if valid:
                    self._schema_checked_ok = True
                return valid, {"valid": valid, "issues": issues}, None if valid else "; ".join(issues), 0 if valid else 4001, False

            if tool == "run_python":
                if not self.allow_python:
                    return False, None, "run_python disabled", 4031, False
                if "code" not in args:
                    return False, None, "run_python requires 'code'", 4002, False
                ws_dir = self.materialize_workspace().resolve()
                payload = json.dumps({"root": str(ws_dir), "code": str(args["code"])})
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", PYTHON_GUARD_SOURCE.read_text(encoding="utf-8")],
                    input=payload,
                    cwd=str(ws_dir),
                    env=_python_child_env(ws_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.python_timeout_s,
                )
                self._sync_from_disk(ws_dir)
                out = (proc.stdout + proc.stderr)[:4000]
                ok = proc.returncode == 0
                return ok, out, None if ok else f"exit={proc.returncode}", proc.returncode, False

            if tool == "finish":
                # Anti-reward-hacking: never assume success here!
                self._submitted = True
                self._final_answer = str(args.get("answer", ""))
                return (
                    True,
                    "Submission recorded; pending external independent verification.",
                    None,
                    0,
                    True,
                )

            return False, None, f"Unknown tool: {tool}", 4004, False
        except PermissionError as exc:
            return False, None, str(exc), 4030, False
        except subprocess.TimeoutExpired:
            return False, None, "Python execution timed out", 4080, False
        except Exception as exc:
            return False, None, str(exc), 5000, False

    # ------------------------------------------------------------------ step

    def step(
        self,
        action_json_or_dict: Union[str, Mapping[str, Any]],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one agent turn and return ``(obs, reward, terminated, truncated, info)``."""
        if self.task_dir is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        if self._terminated or self._truncated:
            obs = self.get_observation()
            info: Dict[str, Any] = {
                "state_hash": self._state_hash,
                "state_hash_before": self._state_hash,
                "state_hash_after": self._state_hash,
                "workspace_init_hash": self._workspace_init_hash,
                "step_count": self._step_count,
                "max_steps": self.max_steps,
                "branch_id": self.branch_id,
                "ok": False,
                "code": 4090,
                "error": "Episode already ended; call reset() or restore() first.",
                "terminated": self._terminated,
                "truncated": self._truncated,
                "submitted": self._submitted,
                "private_eval_visible": False,
            }
            if self._last_verification is not None:
                info["verification"] = self._last_verification
            if self._last_reward_breakdown is not None:
                info["reward_breakdown"] = self._last_reward_breakdown.to_dict()
            return obs, 0.0, self._terminated, self._truncated, info

        hash_before = self._state_hash
        t0 = time.perf_counter()

        try:
            tool, args, thought = parse_action(action_json_or_dict)
            ok, tool_obs, error, code, is_final = self._execute_tool(tool, args)
        except Exception as exc:
            tool, args, thought = "__invalid__", {}, ""
            ok, tool_obs, error, code, is_final = False, None, f"Invalid action: {exc}", 4000, False

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        hash_after = self._state_hash

        if not ok:
            self._tool_error_count += 1

        step_record = {
            "step_idx": self._step_count,
            "thought": thought,
            "action": {"tool": tool, "args": dict(args)},
            "ok": ok,
            "code": code,
            "observation": tool_obs,
            "error": error,
            "state_hash_before": hash_before,
            "state_hash_after": hash_after,
            "elapsed_ms": elapsed_ms,
        }
        self._steps_tail = _StepNode(step=step_record, prev=self._steps_tail, length=self._step_count + 1)
        self._step_count += 1

        self._last_tool = tool
        self._last_ok = ok
        self._last_observation = tool_obs
        self._last_error = error

        # Strict max_steps termination vs truncation logic
        if is_final:
            self._terminated = True
            self._truncated = False
        elif self._step_count >= self.max_steps:
            self._terminated = False
            self._truncated = True

        reward = 0.0
        info = {
            "state_hash": hash_after,
            "state_hash_before": hash_before,
            "state_hash_after": hash_after,
            "workspace_init_hash": self._workspace_init_hash,
            "step_count": self._step_count,
            "max_steps": self.max_steps,
            "branch_id": self.branch_id,
            "seed": self._seed,
            "action": {"tool": tool, "args": dict(args)},
            "ok": ok,
            "code": code,
            "error": error,
            "elapsed_ms": elapsed_ms,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "submitted": self._submitted,
            "private_eval_visible": False,
        }

        if self._terminated or self._truncated:
            breakdown, rep_dict = self.compute_reward()
            reward = breakdown.total_reward
            self._cumulative_reward += reward
            self._last_verification = rep_dict
            self._last_reward_breakdown = breakdown
            info.update(
                verification=rep_dict,
                reward_breakdown=breakdown.to_dict(),
                verdict=breakdown.verdict,
                success=breakdown.success,
                score=breakdown.total_reward,
                raw_verifier_score=float(rep_dict["score"]),
                cumulative_reward=self._cumulative_reward,
            )

        obs = self.get_observation()
        return obs, reward, self._terminated, self._truncated, info

    # ------------------------------------------------------------------ render / close

    def render(self, mode: str = "ansi") -> Union[str, Dict[str, Any]]:
        if mode == "dict":
            return self.get_observation()
        if mode != "ansi":
            raise ValueError(f"Unsupported render mode: {mode!r}")
        task_name = self.task_dir.name if self.task_dir else "<uninitialized>"
        return (
            f"ReschedMultiTurnEnv(task={task_name}, branch={self.branch_id}, "
            f"step={self._step_count}/{self.max_steps}, hash={self._state_hash[:12]}, "
            f"terminated={self._terminated}, truncated={self._truncated})"
        )

    def close(self) -> None:
        if self._temp_finalizer is not None and self._temp_finalizer.alive:
            self._temp_finalizer()
        elif self._temp_root is not None and self._temp_root.exists():
            shutil.rmtree(self._temp_root, ignore_errors=True)
        self._temp_root = None
        self._temp_finalizer = None
        self._disk_synced_hash = None

    def __enter__(self) -> "ReschedMultiTurnEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
