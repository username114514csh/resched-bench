from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .verifier import _parse_change_log, verify_workspace
from .workspace import TaskWorkspace


PYTHON_GUARD_SOURCE = Path(__file__).with_name("_python_guard.py")


class SnapshotIntegrityError(RuntimeError):
    """A snapshot or a restored workspace does not match the SHA-256 recorded when the snapshot was taken."""


class ReplayRejectedError(PermissionError):
    """A recorded trajectory asks for an action that this replay does not permit."""


def _python_child_env(root: Path) -> Dict[str, str]:
    """Minimal environment for ``run_python``: nothing from the host except what the interpreter needs to start."""
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR") if k in os.environ}
    env.update({k: str(root) for k in ("TEMP", "TMP", "TMPDIR")})
    return env


@dataclass
class ToolSchema:
    name: str
    description: str = ""
    parameters: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class ToolResult:
    ok: bool
    observation: Any = None
    raw: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    code: Optional[int] = None
    is_final: bool = False
    elapsed_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "observation": self.observation,
            "raw": self.raw,
            "error": self.error,
            "code": self.code,
            "is_final": self.is_final,
            "elapsed_ms": self.elapsed_ms,
        }


class SandboxClientABC(ABC):
    """Minimal contract mirror of OpenDCAI/DataFlow-Agent SandboxClientABC (zero hard dep)."""

    @abstractmethod
    def list_tools(self) -> List[ToolSchema]:
        raise NotImplementedError

    @abstractmethod
    def execute(self, tool: str, args: Dict[str, Any]) -> ToolResult:
        raise NotImplementedError


class ReschedSandboxClient(SandboxClientABC):
    """Confined, snapshot-forkable rescheduling sandbox with anti-reward-hacking verification.

    Calling ``finish`` NEVER marks ``success=True`` blindly; final verdict comes solely
    from the independent external ``verifier.verify_workspace()`` evaluator.
    """

    def __init__(
        self,
        task_dir: Path | str,
        work_root: Path | str | None = None,
        allow_python: bool = True,
        python_timeout_s: float = 20.0,
    ) -> None:
        self.task_dir = Path(task_dir).resolve()
        self.workspace = TaskWorkspace(self.task_dir, work_root=work_root)
        self.allow_python = allow_python
        self.python_timeout_s = python_timeout_s
        self.steps: List[Dict[str, Any]] = []
        self.finished = False
        self.final_answer: Optional[str] = None
        self.verification: Optional[Dict[str, Any]] = None
        self._snapshot_states: Dict[str, Dict[str, Any]] = {}

    def list_tools(self) -> List[ToolSchema]:
        tools = [
            ToolSchema("list_files", "List files inside the active workspace.", [{"name": "path", "type": "str", "default": "."}]),
            ToolSchema("read_file", "Read a UTF-8 text file inside the workspace.", [{"name": "path", "type": "str"}]),
            ToolSchema("write_file", "Create or overwrite a UTF-8 file inside the workspace.", [{"name": "path", "type": "str"}, {"name": "content", "type": "str"}]),
            ToolSchema("check_schema", "Validate CSV/JSON deliverable format (no hidden solution access).", []),
            ToolSchema("finish", "Submit deliverables for external independent verification.", [{"name": "answer", "type": "str"}]),
        ]
        if self.allow_python:
            tools.insert(
                3,
                ToolSchema("run_python", "Execute a Python snippet (standard library only) inside the confined workspace directory.", [{"name": "code", "type": "str"}]),
            )
        return tools

    def _safe_resolve(self, rel_path: str) -> Path:
        root = self.workspace.active_dir.resolve()
        candidate = (root / rel_path).resolve()
        if candidate != root and root not in candidate.parents:
            raise PermissionError(f"Path escapes sandbox root: {rel_path!r}")
        return candidate

    def reset(self) -> str:
        self.steps.clear()
        self.finished = False
        self.final_answer = None
        self.verification = None
        return self.workspace.reset()

    def snapshot(self) -> Dict[str, Any]:
        """Freeze the whole episode state: files, their SHA-256, the action log, and the submission state."""
        self.workspace.strip_bytecode_caches()
        sha256 = self.workspace.fingerprint()
        snap_id = self.workspace.snapshot()
        if self.workspace.snapshot_fingerprint(snap_id) != sha256:
            raise SnapshotIntegrityError(f"{snap_id}: stored copy differs from the active workspace")
        self._snapshot_states[snap_id] = {
            "sha256": sha256,
            "steps": copy.deepcopy(self.steps),
            "finished": self.finished,
            "final_answer": self.final_answer,
            "verification": copy.deepcopy(self.verification),
        }
        return {
            "snap_id": snap_id,
            "step_count": len(self.steps),
            "sha256": sha256,
            "finished": self.finished,
            "final_answer": self.final_answer,
        }

    def restore(self, snap: Dict[str, Any] | str) -> str:
        """Return to ``snap`` (a :meth:`snapshot` result or its id), including the action log and submission state.

        The stored copy is checked before anything is touched, so a damaged snapshot leaves the current state as it was.
        """
        snap_id = snap["snap_id"] if isinstance(snap, dict) else snap
        state = self._snapshot_states.get(snap_id)
        if state is None:
            raise KeyError(f"Unknown snapshot id: {snap_id}")
        expected = state["sha256"]
        if isinstance(snap, dict) and snap.get("sha256", expected) != expected:
            raise SnapshotIntegrityError(f"{snap_id}: token says {snap['sha256']}, recorded {expected}")
        stored = self.workspace.snapshot_fingerprint(snap_id)
        if stored != expected:
            raise SnapshotIntegrityError(f"{snap_id}: expected {expected}, stored copy is {stored}")
        restored = self.workspace.restore(snap_id)
        if restored != expected:
            raise SnapshotIntegrityError(f"{snap_id}: expected {expected}, got {restored}")
        self.steps = copy.deepcopy(state["steps"])
        self.finished = state["finished"]
        self.final_answer = state["final_answer"]
        self.verification = copy.deepcopy(state["verification"])
        return restored

    def _run_python(self, code: str) -> ToolResult:
        """Run ``code`` in a separate interpreter behind the guard in ``_python_guard.py``."""
        root = self.workspace.active_dir.resolve()
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", PYTHON_GUARD_SOURCE.read_text(encoding="utf-8")],
            cwd=str(root),
            env=_python_child_env(root),
            input=json.dumps({"root": str(root), "code": code}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.python_timeout_s,
        )
        out = (proc.stdout + proc.stderr).replace(str(root), "<workspace>").replace(root.as_posix(), "<workspace>")[:4000]
        ok = proc.returncode == 0
        return ToolResult(ok, observation=out, error=None if ok else f"exit={proc.returncode}", code=proc.returncode)

    def _execute_raw(self, tool: str, args: Dict[str, Any]) -> ToolResult:
        try:
            if tool == "list_files":
                rel = str(args.get("path", "."))
                target = self._safe_resolve(rel)
                if not target.exists():
                    return ToolResult(False, error=f"Path not found: {rel}", code=4040)
                if target.is_file():
                    return ToolResult(True, observation=[target.relative_to(self.workspace.active_dir).as_posix()], code=0)
                items = sorted(
                    p.relative_to(self.workspace.active_dir).as_posix()
                    for p in target.rglob("*")
                    if p.is_file()
                )
                return ToolResult(True, observation=items, code=0)

            if tool == "read_file":
                target = self._safe_resolve(str(args["path"]))
                if not target.is_file():
                    return ToolResult(False, error=f"File not found: {args['path']}", code=4040)
                return ToolResult(True, observation=target.read_text(encoding="utf-8"), code=0)

            if tool == "write_file":
                target = self._safe_resolve(str(args["path"]))
                target.parent.mkdir(parents=True, exist_ok=True)
                content = str(args["content"])
                target.write_bytes(content.encode("utf-8"))
                return ToolResult(True, observation=f"Wrote {len(content.encode('utf-8'))} bytes to {args['path']}", code=0)

            if tool == "run_python":
                if not self.allow_python:
                    return ToolResult(False, error="run_python disabled", code=4031)
                return self._run_python(str(args["code"]))

            if tool == "check_schema":
                import csv

                root = self.workspace.active_dir
                issues = []
                rev = root / "revised_schedule.csv"
                if not rev.is_file():
                    issues.append("missing revised_schedule.csv")
                else:
                    with rev.open("r", encoding="utf-8", newline="") as fh:
                        r = csv.DictReader(fh)
                        req = {"job_id", "op_idx", "machine_id", "start", "end"}
                        if not r.fieldnames or not req.issubset(set(r.fieldnames)):
                            issues.append(f"invalid revised_schedule.csv header: {r.fieldnames}")
                clog = root / "change_log.json"
                if not clog.is_file():
                    issues.append("missing change_log.json")
                else:
                    try:
                        _parse_change_log(clog.read_text(encoding="utf-8"))
                    except Exception as exc:
                        issues.append(f"invalid change_log.json: {exc}")
                return ToolResult(not issues, observation={"valid": not issues, "issues": issues}, code=0 if not issues else 4001)

            if tool == "finish":
                # Anti-reward-hacking: never assume success here!
                self.finished = True
                self.final_answer = str(args.get("answer", ""))
                return ToolResult(
                    True,
                    observation="Submission recorded; pending external independent verification.",
                    code=0,
                    is_final=True,
                )

            return ToolResult(False, error=f"Unknown tool: {tool}", code=4004)
        except PermissionError as exc:
            return ToolResult(False, error=str(exc), code=4030)
        except subprocess.TimeoutExpired:
            return ToolResult(False, error="Python execution timed out", code=4080)
        except Exception as exc:
            return ToolResult(False, error=str(exc), code=5000)

    def execute(self, tool: str, args: Dict[str, Any], thought: str = "") -> ToolResult:
        hash_before = self.workspace.fingerprint()
        t0 = time.perf_counter()
        res = self._execute_raw(tool, args)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        res.elapsed_ms = elapsed_ms
        self.workspace.strip_bytecode_caches()
        hash_after = self.workspace.fingerprint()
        self.steps.append(
            {
                "step_idx": len(self.steps),
                "thought": thought,
                "action": {"tool": tool, "args": dict(args)},
                "ok": res.ok,
                "code": res.code,
                "observation": res.observation,
                "error": res.error,
                "state_hash_before": hash_before,
                "state_hash_after": hash_after,
                "elapsed_ms": elapsed_ms,
            }
        )
        return res

    def finalize_and_verify(self) -> Dict[str, Any]:
        """Run external hidden evaluator and export canonical trajectory record."""
        report = verify_workspace(self.task_dir, self.workspace.active_dir)
        self.verification = report.to_dict()
        return {
            "task_id": report.task_id,
            "workspace_init_hash": self.steps[0]["state_hash_before"] if self.steps else self.workspace.fingerprint(),
            "workspace_final_hash": self.workspace.fingerprint(),
            "steps": list(self.steps),
            "num_steps": len(self.steps),
            "final_answer": self.final_answer or "",
            "success": report.verdict == "PASS",
            "verdict": report.verdict,
            "score": report.score,
            "verification": self.verification,
        }

    def close(self) -> None:
        self.workspace.close()


def _same_verdict(recorded: Any, replayed: Dict[str, Any]) -> bool:
    """Exact verdict and score equality (at the 6 decimals reports store); anything malformed counts as a mismatch."""
    if not isinstance(recorded, dict):
        return False
    score = recorded.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return False
    return recorded.get("verdict") == replayed["verdict"] and round(float(score), 6) == round(float(replayed["score"]), 6)


def _headline_consistent(traj: Dict[str, Any], replayed: Dict[str, Any]) -> bool:
    """The trajectory's own ``verdict``/``success``/``score`` may not claim more than the verifier grants.

    A run that hit its step budget is the one legitimate difference: the runner downgrades its headline to FAIL.
    """
    if traj.get("step_limit_exceeded") is True:
        raw_score = traj.get("score", 0.0)
        zero_score = (
            not isinstance(raw_score, bool)
            and isinstance(raw_score, (int, float))
            and math.isfinite(raw_score)
            and float(raw_score) == 0.0
        )
        return traj.get("verdict", "FAIL") == "FAIL" and not traj.get("success", False) and zero_score
    if "verdict" in traj and traj["verdict"] != replayed["verdict"]:
        return False
    if "success" in traj and bool(traj["success"]) != (replayed["verdict"] == "PASS"):
        return False
    return "score" not in traj or _same_verdict({"verdict": replayed["verdict"], "score": traj["score"]}, replayed)


def replay_trajectory(
    task_dir: Path | str,
    trajectory: Dict[str, Any] | Path | str,
    allow_python: bool = False,
    require_recorded_verification: bool = True,
) -> Dict[str, Any]:
    """Deterministically replay a recorded trajectory in a fresh workspace and re-verify the result.

    ``replay_ok`` needs every step hash, the final workspace SHA-256, and the recorded verdict and score to match a fresh
    ``verify_workspace()`` run. A trajectory without a recorded verification fails, unless the caller passes
    ``require_recorded_verification=False``.

    Recorded ``run_python`` code is not executed by default: :class:`ReplayRejectedError` is raised unless the caller
    opts in with ``allow_python=True``. Steps that were already refused when recorded (code 4031) replay as refusals.
    """
    if isinstance(trajectory, (str, Path)):
        traj = json.loads(Path(trajectory).read_text(encoding="utf-8"))
    else:
        traj = trajectory

    if not allow_python:
        blocked = [
            i for i, rec in enumerate(traj["steps"]) if rec["action"]["tool"] == "run_python" and rec.get("code") != 4031
        ]
        if blocked:
            raise ReplayRejectedError(
                f"Trajectory runs Python at step(s) {blocked}; pass allow_python=True to replay it deliberately"
            )

    client = ReschedSandboxClient(task_dir, allow_python=allow_python)
    try:
        init_hash = client.reset()
        hash_mismatches = []
        for idx, rec in enumerate(traj["steps"]):
            client.execute(
                tool=rec["action"]["tool"],
                args=rec["action"]["args"],
                thought=rec.get("thought", ""),
            )
            step_now = client.steps[-1]
            expected = (rec.get("state_hash_before"), rec.get("state_hash_after"))
            actual = (step_now["state_hash_before"], step_now["state_hash_after"])
            if expected != actual:
                hash_mismatches.append(
                    {
                        "step_idx": idx,
                        "tool": rec["action"]["tool"],
                        "expected_before": expected[0],
                        "actual_before": actual[0],
                        "expected_after": expected[1],
                        "actual_after": actual[1],
                    }
                )
        replayed = client.finalize_and_verify()
        expected_ver = traj.get("verification")
        verification_present = isinstance(expected_ver, dict) and bool(expected_ver)
        if verification_present:
            verdict_match = _same_verdict(expected_ver, replayed)
        else:
            verdict_match = expected_ver is None and not require_recorded_verification
        verdict_match = verdict_match and _headline_consistent(traj, replayed)
        init_hash_match = traj.get("workspace_init_hash", init_hash) == init_hash
        final_hash_match = traj.get("workspace_final_hash") == replayed["workspace_final_hash"]
        return {
            "task_id": replayed["task_id"],
            "replay_ok": not hash_mismatches and init_hash_match and final_hash_match and verdict_match,
            "num_steps_replayed": len(traj["steps"]),
            "init_hash": init_hash,
            "hash_mismatches": hash_mismatches,
            "final_hash": replayed["workspace_final_hash"],
            "final_hash_match": final_hash_match,
            "verification_present": verification_present,
            "verdict_match": verdict_match,
            "expected_verdict": expected_ver.get("verdict") if verification_present else None,
            "replayed_verdict": replayed["verdict"],
            "replayed_score": replayed["score"],
            "replayed_verification": replayed["verification"],
        }
    finally:
        client.close()
