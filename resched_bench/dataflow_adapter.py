"""DataFlow-Agent adapter: snapshot-safe tree exploration, verifier-gated success, and training-data exports.

Zero hard dependency: nothing from ``dataflow_agent``, ``ms-swift`` or ``verl`` is imported. The client mirrors the
call shape of OpenDCAI/DataFlow-Agent ``SandboxClientABC`` (``execute(tool, args, worker_id=...)`` plus the session
lifecycle), so it can be handed to its operators by duck typing.

``SnapshotTreeExplorer`` replaces upstream ``AgentExploreTreeGenerator`` for stateful workspaces, because two of its
behaviours cannot be corrected from inside a sandbox client:

1. It runs sibling actions one after another in the same sandbox with no rollback, so each branch sees the files its
   earlier siblings wrote. Here every child starts from a restored parent snapshot whose SHA-256 is checked first.
2. It handles ``finish`` itself and stores ``success=True``. Here ``success``, ``verdict`` and ``score`` come only from
   the external ``verify_workspace()``.
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .sandbox import ReschedSandboxClient, SandboxClientABC, SnapshotIntegrityError, ToolResult, ToolSchema
from .verifier import verify_workspace

__all__ = [
    "DataFlowReschedClient",
    "SandboxClientABC",
    "SnapshotIntegrityError",
    "SnapshotTreeExplorer",
    "ToolResult",
    "ToolSchema",
    "export_dpo_pairs_jsonl",
    "export_msswift_sft_jsonl",
    "verl_compute_score",
    "verl_reward_fn",
]

SYSTEM_PROMPT = (
    "You are an autonomous export-manufacturing production rescheduling agent. "
    "Inspect the workspace files, preserve all frozen operations (start < t_disrupt), "
    "resolve any conflicts (or keep baseline untouched if clean), write revised_schedule.csv "
    "and change_log.json, verify schema, and call finish."
)
_DEFAULT_WORKER = "default"
_JSON_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}


class DataFlowReschedClient(SandboxClientABC):
    """One isolated workspace per ``worker_id``, using the DataFlow-Agent client call shape."""

    stateful = True

    def __init__(self, task_dir: Path | str, allow_python: bool = True, python_timeout_s: float = 20.0) -> None:
        self.task_dir = Path(task_dir).resolve()
        self.allow_python = allow_python
        self.python_timeout_s = python_timeout_s
        self._sessions: Dict[str, ReschedSandboxClient] = {}
        self._lock = threading.Lock()

    def session(self, worker_id: Optional[str] = None) -> ReschedSandboxClient:
        key = worker_id or _DEFAULT_WORKER
        with self._lock:
            if key not in self._sessions:
                self._sessions[key] = ReschedSandboxClient(
                    self.task_dir, allow_python=self.allow_python, python_timeout_s=self.python_timeout_s
                )
            return self._sessions[key]

    def list_tools(self, domain: Optional[str] = None) -> List[ToolSchema]:
        return self.session().list_tools()

    def execute(
        self,
        tool: str,
        args: Optional[Dict[str, Any]] = None,
        thought: str = "",
        *,
        worker_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> ToolResult:
        """Run one tool call. ``finish`` only records the submission; the verdict comes from :meth:`finalize`."""
        sb = self.session(worker_id)
        if sb.finished:
            return ToolResult(False, error="Episode already finished; restore or reset first", code=4090)
        name = str(tool).split(":", 1)[-1]  # accepts "resource:action"
        previous = sb.python_timeout_s
        if timeout is not None:
            sb.python_timeout_s = min(previous, float(timeout))
        try:
            return sb.execute(name, dict(args or {}), thought=thought)
        finally:
            sb.python_timeout_s = previous

    def snapshot(self, worker_id: Optional[str] = None) -> Dict[str, Any]:
        """Snapshot the workspace and record the SHA-256 it must have after every restore."""
        return self.session(worker_id).snapshot()

    def restore(self, snap: Dict[str, Any], worker_id: Optional[str] = None) -> str:
        """Roll back to ``snap``; raises :class:`SnapshotIntegrityError` unless the result is bit-for-bit identical."""
        return self.session(worker_id).restore(snap)

    def finalize(self, worker_id: Optional[str] = None) -> Dict[str, Any]:
        """Grade the workspace with the external verifier and return the canonical trajectory."""
        sb = self.session(worker_id)
        return {**sb.finalize_and_verify(), "submitted": sb.finished}

    def create_session(
        self, domain: str = "", *, worker_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None
    ) -> str:
        self.session(worker_id).reset()
        return worker_id or _DEFAULT_WORKER

    def destroy_session(self, domain: str = "", *, worker_id: Optional[str] = None) -> None:
        with self._lock:
            sb = self._sessions.pop(worker_id or _DEFAULT_WORKER, None)
        if sb is not None:
            sb.close()

    def new_worker_id(self) -> str:
        return f"worker_{uuid.uuid4().hex[:8]}"

    def health_check(self) -> bool:
        return (self.task_dir / "public_workspace").is_dir()

    def close(self) -> None:
        with self._lock:
            sessions, self._sessions = list(self._sessions.values()), {}
        for sb in sessions:
            sb.close()

    def __enter__(self) -> "DataFlowReschedClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- tree exploration

Proposer = Callable[[Dict[str, Any]], Iterable[Dict[str, Any]]]


def _action_key(tool: Any, args: Any) -> Tuple[str, str]:
    return str(tool), json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)


class SnapshotTreeExplorer:
    """Depth-first trajectory tree in which no branch can see a sibling's side effects.

    ``propose(state)`` returns candidate actions ``{"tool", "args", "thought"}`` for one node (wrap an LLM or a script).
    ``state`` has ``task_id``, ``depth``, ``history`` (steps so far), ``state_hash`` and ``tools``; it never contains
    verifier output.
    """

    def __init__(
        self,
        task_dir: Path | str,
        propose: Proposer,
        max_depth: int = 8,
        max_children: int = 3,
        max_nodes: int = 64,
        allow_python: bool = True,
    ) -> None:
        if min(max_depth, max_children, max_nodes) < 1:
            raise ValueError("max_depth, max_children and max_nodes must be >= 1")
        self.task_dir = Path(task_dir).resolve()
        self.propose = propose
        self.max_depth = max_depth
        self.max_children = max_children
        self.max_nodes = max_nodes
        self.allow_python = allow_python

    def explore(self) -> Dict[str, Any]:
        """Return ``{task_id, workspace_init_hash, tree, trajectories, num_*, rollback_checks}``."""
        with DataFlowReschedClient(self.task_dir, allow_python=self.allow_python) as client:
            sb = client.session()
            init_hash = sb.reset()
            task_id = json.loads((self.task_dir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))["task_id"]
            tools = [t.to_dict() for t in client.list_tools()]
            trajectories: List[Dict[str, Any]] = []
            checks: List[Dict[str, Any]] = []
            count = 0

            def leaf(node: Dict[str, Any], reason: str) -> None:
                traj = {**client.finalize(), "terminal": reason, "node_id": node["node_id"]}
                trajectories.append(traj)
                node.update(
                    terminal=reason,
                    success=traj["success"],
                    verdict=traj["verdict"],
                    score=traj["score"],
                    trajectory_index=len(trajectories) - 1,
                )

            def expand(node: Dict[str, Any], depth: int) -> None:
                nonlocal count
                if depth >= self.max_depth or count >= self.max_nodes:
                    leaf(node, "max_depth" if depth >= self.max_depth else "max_nodes")
                    return
                state = {
                    "task_id": task_id,
                    "depth": depth,
                    "history": json.loads(json.dumps(sb.steps, default=str)),  # a copy: proposers cannot edit the record
                    "state_hash": node["state_hash"],
                    "tools": tools,
                }
                actions: Dict[Tuple[str, str], Dict[str, Any]] = {}
                for act in self.propose(state):
                    actions.setdefault(_action_key(act.get("tool"), act.get("args")), act)
                if not actions:
                    leaf(node, "no_action")
                    return
                snap = client.snapshot()
                for act in list(actions.values())[: self.max_children]:
                    if count >= self.max_nodes:
                        break
                    restored = client.restore(snap)  # raises on any SHA-256 mismatch
                    if restored != node["state_hash"]:
                        raise SnapshotIntegrityError(f"node {node['node_id']}: snapshot was not taken at the parent state")
                    count += 1
                    child: Dict[str, Any] = {
                        "node_id": count,
                        "depth": depth + 1,
                        "action": {"tool": act.get("tool"), "args": dict(act.get("args") or {})},
                        "thought": act.get("thought") or "",
                        "parent_hash": restored,
                        "children": [],
                    }
                    checks.append({"node_id": count, "parent_id": node["node_id"], "expected": node["state_hash"], "restored": restored})
                    res = client.execute(child["action"]["tool"], child["action"]["args"], thought=child["thought"])
                    child.update(ok=res.ok, code=res.code, error=res.error, state_hash=sb.steps[-1]["state_hash_after"])
                    node["children"].append(child)
                    if sb.finished:
                        leaf(child, "finish")
                    else:
                        expand(child, depth + 1)

            root: Dict[str, Any] = {"node_id": 0, "depth": 0, "state_hash": init_hash, "children": []}
            expand(root, 0)
            return {
                "task_id": task_id,
                "workspace_init_hash": init_hash,
                "tree": root,
                "trajectories": trajectories,
                "num_nodes": count,
                "num_trajectories": len(trajectories),
                "num_success": sum(t["success"] for t in trajectories),
                "rollback_checks": checks,
            }


# --------------------------------------------------------------------------- training-data exports


def _tools_json(tools: Iterable[ToolSchema]) -> str:
    """ms-swift ``tools`` column: a JSON string holding OpenAI-style function schemas."""
    out = []
    for t in tools:
        props = {p["name"]: {"type": _JSON_TYPES.get(p.get("type", "str"), "string")} for p in t.parameters}
        required = [p["name"] for p in t.parameters if "default" not in p]
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": {"type": "object", "properties": props, "required": required},
            },
        })
    return json.dumps(out, ensure_ascii=False)


def _default_tools() -> List[ToolSchema]:
    # list_tools() only reads allow_python, so no workspace is needed to describe the tools.
    stub = ReschedSandboxClient.__new__(ReschedSandboxClient)
    stub.allow_python = True
    return stub.list_tools()


def _prompt_messages(task_id: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task ID: {task_id}. Inspect the workspace and resolve any production disruption."},
    ]


def _step_messages(steps: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """ms-swift agent roles: ``tool_call`` and ``tool_response`` contents are JSON strings.

    The last step's response is left out, so every sample ends on a turn the model is trained on.
    """
    steps = list(steps)
    msgs: List[Dict[str, str]] = []
    for i, s in enumerate(steps):
        if s.get("thought"):
            msgs.append({"role": "assistant", "content": s["thought"]})
        call = {"name": s["action"]["tool"], "arguments": s["action"]["args"]}
        msgs.append({"role": "tool_call", "content": json.dumps(call, ensure_ascii=False)})
        if i == len(steps) - 1:
            break
        reply: Dict[str, Any] = {"ok": s["ok"], "observation": s["observation"]}
        if not s["ok"]:
            reply.update(code=s.get("code"), error=s.get("error"))
        msgs.append({"role": "tool_response", "content": json.dumps(reply, ensure_ascii=False, default=str)})
    return msgs


def _flatten(items: Any) -> List[Dict[str, Any]]:
    """Accept trajectories, tree outputs, a mix of both, or a single one of either."""
    if isinstance(items, dict):
        items = [items]
    out: List[Dict[str, Any]] = []
    for it in items:
        out.extend(it["trajectories"] if "trajectories" in it else [it])
    return out


def _verified_verdict(traj: Dict[str, Any]) -> Optional[str]:
    """Verdict from the attached verifier report; ``None`` when missing or when the headline fields disagree with it."""
    verdict = (traj.get("verification") or {}).get("verdict")
    if verdict != traj.get("verdict") or bool(traj.get("success")) != (verdict == "PASS"):
        return None
    return verdict


def _write_jsonl(rows: Iterable[Dict[str, Any]], out_path: Path | str) -> int:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def export_msswift_sft_jsonl(trajectories: Any, out_path: Path | str) -> int:
    """Write submitted, verifier-PASS trajectories as ms-swift agent SFT rows; returns the row count."""
    tools = _tools_json(_default_tools())
    rows = [
        {
            "messages": _prompt_messages(t["task_id"]) + _step_messages(t["steps"]),
            "tools": tools,
            "task_id": t["task_id"],
            "verdict": t["verdict"],
            "score": t["score"],
            "workspace_init_hash": t["workspace_init_hash"],
            "workspace_final_hash": t["workspace_final_hash"],
        }
        for t in _flatten(trajectories)
        if _verified_verdict(t) == "PASS" and t.get("submitted", True)
    ]
    return _write_jsonl(rows, out_path)


def _divergence(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> int:
    """Length of the identical prefix (same action, thought, observation and resulting state)."""

    def sig(s: Dict[str, Any]) -> Tuple[Any, ...]:
        obs = json.dumps(s["observation"], sort_keys=True, default=str)
        return (_action_key(s["action"]["tool"], s["action"]["args"]), s.get("thought", ""), obs, s["state_hash_after"])

    k = 0
    while k < min(len(a), len(b)) and sig(a[k]) == sig(b[k]):
        k += 1
    return k


def export_dpo_pairs_jsonl(trajectories_or_tree_outputs: Any, out_path: Path | str) -> int:
    """Write ms-swift DPO rows (``messages`` vs ``rejected_messages``); returns the pair count.

    A verifier-PASS trajectory is paired with each PARTIAL/FAIL one of the same task that started from the same
    workspace hash. Both sides share the messages up to the branch point, where their workspace SHA-256 is equal.
    """
    trajs = _flatten(trajectories_or_tree_outputs)
    tools = _tools_json(_default_tools())
    rows = []
    for c in trajs:
        if _verified_verdict(c) != "PASS" or not c.get("submitted", True):
            continue
        for r in trajs:
            if _verified_verdict(r) not in ("PARTIAL", "FAIL") or r["task_id"] != c["task_id"]:
                continue
            if r["workspace_init_hash"] != c["workspace_init_hash"]:
                continue
            k = _divergence(c["steps"], r["steps"])
            if k >= len(c["steps"]) or k >= len(r["steps"]):
                continue  # one is a prefix of the other: nothing to prefer
            parent = c["steps"][k]["state_hash_before"]
            if parent != r["steps"][k]["state_hash_before"]:
                continue
            prompt = _prompt_messages(c["task_id"])
            rows.append({
                "messages": prompt + _step_messages(c["steps"]),
                "rejected_messages": prompt + _step_messages(r["steps"]),
                "tools": tools,
                "rejected_tools": tools,
                "task_id": c["task_id"],
                "chosen_verdict": c["verdict"],
                "chosen_score": c["score"],
                "rejected_verdict": r["verdict"],
                "rejected_score": r["score"],
                "workspace_init_hash": c["workspace_init_hash"],
                "branch_parent_hash": parent,
                "branch_step": k,
            })
    return _write_jsonl(rows, out_path)


def verl_reward_fn(task_dir: Path | str, workspace_dir: Path | str, return_metadata: bool = False) -> Any:
    """Verifier score as a float in [0, 1]; with ``return_metadata=True`` returns ``(score, metadata)``."""
    rep = verify_workspace(task_dir, workspace_dir).to_dict()
    score = float(rep["score"])
    if not return_metadata:
        return score
    return score, {"task_id": rep["task_id"], "verdict": rep["verdict"], "success": rep["verdict"] == "PASS", "verification": rep}


def verl_compute_score(
    data_source: str, solution_str: str, ground_truth: Any, extra_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Raw verifier ``verl`` ``custom_reward_function`` entry point.

    Reads ``task_dir`` and ``workspace_dir`` from ``extra_info`` (or ``ground_truth`` when it is a mapping)
    and fails closed with ``score=0.0, verdict='FAIL'`` whenever either path is missing.
    ``solution_str`` is ignored on purpose: a claim of success in the response earns nothing.

    Returns the raw 4-key verifier dict (``score``, ``verdict``, ``success``, ``task_id``). For the
    GRPO-shaped 11-key reward entry point with bounded process bonus and truncation caps, use
    ``verl_env.verl_compute_score``.
    """
    info: Dict[str, Any] = dict(extra_info or {})
    if isinstance(ground_truth, dict):
        for key in ("task_dir", "workspace_dir", "task_id"):
            if key not in info and key in ground_truth:
                info[key] = ground_truth[key]
    task_dir = info.get("task_dir")
    workspace_dir = info.get("workspace_dir")
    if not task_dir or not workspace_dir:
        return {
            "score": 0.0,
            "verdict": "FAIL",
            "success": False,
            "task_id": str(info.get("task_id", "unknown")),
        }
    score, meta = verl_reward_fn(task_dir, workspace_dir, return_metadata=True)
    return {"score": score, "verdict": meta["verdict"], "success": meta["success"], "task_id": meta["task_id"]}
