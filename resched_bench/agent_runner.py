"""Multi-backend agent evaluation runner, classical OR heuristic baseline, and leaderboard builder.

Strictly adheres to ReschedBench's public/private isolation:
- Every backend interacts exclusively through ``ReschedSandboxClient`` tool calls.
- ``private_eval/`` is NEVER read by the runner or any backend; external verdicts come
  solely from ``ReschedSandboxClient.finalize_and_verify()``.
- Zero hard third-party LLM SDK dependencies (OpenAI / Anthropic use stdlib ``urllib``).
- Zero ``ortools`` dependency in ``HeuristicRightShiftBackend`` (pure classical right-shift
  and greedy insertion over public workspace files).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import yaml

from .heuristic_v03 import build_v03_problem, solve_v03
from .sandbox import ReschedSandboxClient, ToolResult

FAILURE_CATEGORIES: Tuple[str, ...] = (
    "none",
    "material_missing",
    "env_or_verifier_fault",
    "agent_execution_error",
)

REQUIRED_PUBLIC_FILES: Tuple[str, ...] = (
    "baseline_schedule.csv",
    "disruption_notice.md",
    "policies.yaml",
)

V03_PUBLIC_FILES: Tuple[str, ...] = (
    "maintenance_log.json",
    "inventory_lots.csv",
    "shipping_slots.csv",
)

def _default_claude_worker_script() -> Path:
    env_override = os.environ.get("RESCHED_CLAUDE_WORKER_SCRIPT")
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().parent.parent.parent / "claude_worker" / "worker.py"


DEFAULT_CLAUDE_WORKER_SCRIPT = _default_claude_worker_script()

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous export-manufacturing production rescheduling agent.\n"
    "Operate strictly inside the provided workspace using the available tools.\n"
    "Rules:\n"
    "1. Inspect policies.yaml, disruption_notice.md, baseline_schedule.csv, and orders.csv.\n"
    "2. Never modify any frozen operation (baseline start < t_disrupt) and never backdate any unfrozen operation before t_disrupt.\n"
    "3. Respect all job routing precedences, machine no-overlap constraints, material ETAs, machine downtime windows, and newly added rush orders.\n"
    "4. If the notice creates NO conflict with baseline_schedule.csv (clean control), preserve the baseline schedule untouched in revised_schedule.csv and write change_log.json with status=\"no_change_needed\" and changes=[].\n"
    "5. Write revised_schedule.csv and an exact diff change_log.json, validate with check_schema, and call finish.\n"
    "6. Respond with STRICT JSON ONLY (one tool call per turn) in the exact schema:\n"
    '   {"thought": "<concise reasoning>", "tool": "<tool_name>", "args": { ... }}\n'
)


class ActionFormatError(ValueError):
    """Raised when a model response cannot be parsed into a valid {"thought","tool","args"} action."""

    def __init__(self, message: str, raw_text: str = "") -> None:
        super().__init__(message)
        self.raw_text = raw_text


class BackendEnvironmentError(RuntimeError):
    """Raised when backend infrastructure (HTTP/API/subprocess/config) fails."""


def _tool_feedback(result: ToolResult) -> str:
    """Keep successful observations intact and retain the exception at the end of tracebacks."""
    obs = result.observation
    text = obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False)
    if result.ok:
        return text

    details = [result.error, text.strip() if obs is not None else None]
    message = f"ERROR({result.code}): " + "\n".join(filter(None, details))
    limit = 2000
    if len(message) > limit:
        marker = "\n...[truncated]...\n"
        keep = (limit - len(marker)) // 2
        message = message[:keep] + marker + message[-keep:]
    return message


def estimate_tokens(text: str) -> int:
    """Deterministic stdlib token approximation (~4 ASCII chars or ~1.5 CJK chars per token)."""
    if not text:
        return 0
    utf8_len = len(text.encode("utf-8"))
    char_len = len(text)
    # UTF-8 bytes grow 3x for CJK, so averaging byte/char estimates handles bilingual text well.
    return max(1, int(math.ceil((char_len + utf8_len) / 6.0)))


def estimate_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        total += estimate_tokens(content)
    return total


def _extract_balanced_json_objects(text: str) -> List[str]:
    """Scan text for top-level balanced {...} JSON object substrings while respecting string escapes."""
    results: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        escaped = False
        start = i
        j = i
        while j < n:
            ch = text[j]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        results.append(text[start : j + 1])
                        i = j
                        break
            j += 1
        i += 1
    return results


def _validate_action_dict(
    obj: Any,
    *,
    require_thought: bool = True,
    raw_text: str = "",
) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise ActionFormatError(
            f"Expected JSON object for action, got {type(obj).__name__}",
            raw_text=raw_text,
        )
    if "tool" not in obj or not isinstance(obj["tool"], str) or not obj["tool"].strip():
        raise ActionFormatError("Action JSON missing non-empty string field 'tool'", raw_text=raw_text)
    if "args" not in obj or not isinstance(obj["args"], dict):
        raise ActionFormatError("Action JSON missing dict field 'args'", raw_text=raw_text)
    if require_thought:
        if "thought" not in obj or not isinstance(obj["thought"], str):
            raise ActionFormatError("Action JSON missing string field 'thought'", raw_text=raw_text)
        thought = obj["thought"]
    else:
        raw_thought = obj.get("thought", "")
        if not isinstance(raw_thought, str):
            raise ActionFormatError("Action JSON field 'thought' must be a string", raw_text=raw_text)
        thought = raw_thought
    return {
        "thought": thought,
        "tool": obj["tool"].strip(),
        "args": dict(obj["args"]),
    }


_FENCED_BLOCK_RE = re.compile(r"```(?:json|JSON)?\s*\r?\n?(.*?)```", re.DOTALL)


def parse_action_json(
    raw: Union[str, Dict[str, Any]],
    *,
    require_thought: bool = True,
) -> Dict[str, Any]:
    """Strictly parse and validate {"thought", "tool", "args"} with fenced/prose JSON fallback."""
    if isinstance(raw, dict):
        return _validate_action_dict(raw, require_thought=require_thought, raw_text=json.dumps(raw, ensure_ascii=False))
    if not isinstance(raw, str):
        raise ActionFormatError(
            f"Unsupported action response type: {type(raw).__name__}",
            raw_text=str(raw),
        )

    stripped = raw.strip()
    if not stripped:
        raise ActionFormatError("Empty model response", raw_text=raw)

    last_schema_err: Optional[ActionFormatError] = None

    # 1. Fast path: raw string is directly valid JSON
    try:
        parsed = json.loads(stripped)
        return _validate_action_dict(parsed, require_thought=require_thought, raw_text=raw)
    except ActionFormatError as exc:
        last_schema_err = exc
    except json.JSONDecodeError:
        pass

    # 2. Fenced markdown code blocks (prefer last valid block in case earlier block was illustrative)
    fenced_matches = [m.group(1).strip() for m in _FENCED_BLOCK_RE.finditer(raw) if m.group(1).strip()]
    for block in reversed(fenced_matches):
        try:
            parsed = json.loads(block)
            return _validate_action_dict(parsed, require_thought=require_thought, raw_text=raw)
        except ActionFormatError as exc:
            if last_schema_err is None:
                last_schema_err = exc
        except json.JSONDecodeError:
            # Try balanced objects inside the fenced block
            for cand in reversed(_extract_balanced_json_objects(block)):
                try:
                    parsed = json.loads(cand)
                    return _validate_action_dict(parsed, require_thought=require_thought, raw_text=raw)
                except ActionFormatError as exc:
                    if last_schema_err is None:
                        last_schema_err = exc
                except json.JSONDecodeError:
                    continue

    # 3. Balanced {...} JSON object extraction from prose (prefer last valid action object)
    for cand in reversed(_extract_balanced_json_objects(raw)):
        try:
            parsed = json.loads(cand)
            return _validate_action_dict(parsed, require_thought=require_thought, raw_text=raw)
        except ActionFormatError as exc:
            if last_schema_err is None:
                last_schema_err = exc
        except json.JSONDecodeError:
            continue

    if last_schema_err is not None:
        raise last_schema_err
    raise ActionFormatError("Failed to extract valid JSON action object from response", raw_text=raw)


@runtime_checkable
class AgentBackend(Protocol):
    """Unified multi-backend protocol returning {"thought", "tool", "args"}."""

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        ...


class BaseAgentBackend:
    """Base convenience class implementing metadata and optional telemetry hooks."""

    backend_name: str = "custom"
    model_name: str = "default"

    def __init__(self, backend_name: str, model_name: str) -> None:
        self.backend_name = backend_name
        self.model_name = model_name
        self._last_usage: Optional[Dict[str, int]] = None
        self._last_raw_text: Optional[str] = None

    @property
    def agent_id(self) -> str:
        return f"{self.backend_name}/{self.model_name}"

    def reset_episode(self) -> None:
        self._last_usage = None
        self._last_raw_text = None

    def pop_last_usage(self) -> Optional[Dict[str, int]]:
        usage = self._last_usage
        self._last_usage = None
        return usage

    def pop_last_raw_text(self) -> Optional[str]:
        raw = self._last_raw_text
        self._last_raw_text = None
        return raw

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Backend 1: MockScriptedBackend (deterministic unit-test & smoke backend)
# ---------------------------------------------------------------------------


class MockScriptedBackend(BaseAgentBackend):
    """Deterministic scripted backend accepting dicts, raw strings, callables, or Exceptions."""

    def __init__(
        self,
        responses: Sequence[Any],
        *,
        model_name: str = "scripted",
        loop_last: bool = False,
        require_thought: bool = True,
    ) -> None:
        super().__init__(backend_name="mock", model_name=model_name)
        self.responses = list(responses)
        self.loop_last = loop_last
        self.require_thought = require_thought
        self._cursor = 0

    def reset_episode(self) -> None:
        super().reset_episode()
        self._cursor = 0

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.responses:
            raise ActionFormatError("MockScriptedBackend has no scripted responses")
        if self._cursor < len(self.responses):
            item = self.responses[self._cursor]
            self._cursor += 1
        elif self.loop_last:
            item = self.responses[-1]
        else:
            raise ActionFormatError("MockScriptedBackend exhausted scripted responses")

        if isinstance(item, type) and issubclass(item, BaseException):
            raise item("Scripted exception")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages, tool_schemas)
            if isinstance(item, BaseException):
                raise item

        if isinstance(item, str):
            self._last_raw_text = item
            return parse_action_json(item, require_thought=self.require_thought)
        if isinstance(item, dict):
            self._last_raw_text = json.dumps(item, ensure_ascii=False)
            return parse_action_json(item, require_thought=self.require_thought)
        self._last_raw_text = str(item)
        raise ActionFormatError(f"Unsupported scripted item type: {type(item).__name__}", raw_text=str(item))


# ---------------------------------------------------------------------------
# Public-only parsing & classical OR right-shift / greedy insertion engine
# (ZERO ortools / ZERO private_eval access!)
# ---------------------------------------------------------------------------


def _parse_public_baseline_csv(csv_text: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    sched: Dict[Tuple[str, int], Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        jid = (row.get("job_id") or "").strip()
        mid = (row.get("machine_id") or "").strip()
        if not jid or not mid:
            continue
        op_idx = int(str(row["op_idx"]).strip())
        start = int(str(row["start"]).strip())
        end = int(str(row["end"]).strip())
        sched[(jid, op_idx)] = {
            "job_id": jid,
            "op_idx": op_idx,
            "machine_id": mid,
            "start": start,
            "end": end,
            "duration": end - start,
        }
    return sched


def _parse_public_orders_csv(csv_text: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not csv_text:
        return {}
    orders: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        jid = (row.get("job_id") or "").strip()
        if not jid:
            continue
        orders[jid] = {
            "release_time": int(str(row.get("release_time", 0)).strip()),
            "due_date": int(str(row.get("due_date", 0)).strip()),
            "tardiness_weight": int(str(row.get("tardiness_weight", 1)).strip()),
            "is_rush": str(row.get("is_rush", "False")).strip().lower() == "true",
        }
    return orders


def _parse_public_disruption_notice(
    notice_text: str,
    policies: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract disruption constraints strictly from public disruption_notice.md & policies.yaml."""
    t_disrupt = policies.get("t_disrupt")
    if t_disrupt is None:
        m_td = re.search(r"t_disrupt[^\n]*?t\s*=\s*(\d+)", notice_text, re.IGNORECASE)
        t_disrupt = int(m_td.group(1)) if m_td else 0
    else:
        t_disrupt = int(t_disrupt)

    down_machine: Optional[str] = None
    t_down_start: Optional[int] = None
    t_down_end: Optional[int] = None
    m_mach = re.search(
        r"(?:affected\s+machine|machine\s+mentioned)\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?",
        notice_text,
        re.IGNORECASE,
    )
    m_win = re.search(
        r"(?:unavailable\s+window|scheduled\s+maintenance\s+window|downtime\s+window)\*{0,2}\s*:\s*`?\[(\d+)\s*,\s*(\d+)\)`?",
        notice_text,
        re.IGNORECASE,
    )
    if m_mach and m_win:
        down_machine = m_mach.group(1).strip()
        t_down_start = int(m_win.group(1))
        t_down_end = int(m_win.group(2))

    delay_job_id: Optional[str] = None
    delay_op_idx: Optional[int] = None
    delay_eta: Optional[int] = None
    m_del_op = re.search(
        r"affected\s+job\s*/\s*operation\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?\s*/\s*`?op_idx\s*=\s*(\d+)`?",
        notice_text,
        re.IGNORECASE,
    )
    m_eta = re.search(
        r"(?:revised\s+earliest\s+start|material\s+eta)[^:\n]*:\s*`?t\s*>=\s*(\d+)`?",
        notice_text,
        re.IGNORECASE,
    )
    if m_del_op and m_eta:
        delay_job_id = m_del_op.group(1).strip()
        delay_op_idx = int(m_del_op.group(2))
        delay_eta = int(m_eta.group(1))

    rush_job: Optional[Dict[str, Any]] = None
    added_ops: List[Dict[str, Any]] = []
    m_rush = re.search(
        r"new\s+export\s+rush\s+order\*{0,2}\s*:\s*`?([A-Za-z0-9_-]+)`?",
        notice_text,
        re.IGNORECASE,
    )
    if m_rush:
        r_jid = m_rush.group(1).strip()
        m_rel = re.search(r"release\s+time\*{0,2}\s*:\s*`?t\s*>=\s*(\d+)`?", notice_text, re.IGNORECASE)
        m_due = re.search(r"(?:lc\s+ship\s+deadline|due_date)[^:\n]*:\s*`?t\s*<=\s*(\d+)`?", notice_text, re.IGNORECASE)
        m_wt = re.search(r"tardiness\s+penalty\s+weight\*{0,2}\s*:\s*`?(\d+)`?", notice_text, re.IGNORECASE)
        r_rel = int(m_rel.group(1)) if m_rel else t_disrupt
        r_due = int(m_due.group(1)) if m_due else (t_disrupt + 20)
        r_wt = int(m_wt.group(1)) if m_wt else 5
        rush_job = {
            "job_id": r_jid,
            "release_time": r_rel,
            "due_date": r_due,
            "tardiness_weight": r_wt,
            "is_rush": True,
        }
        for m_op in re.finditer(
            r"`?op_idx\s*=\s*(\d+)`?\s*:\s*machine\s+`?([A-Za-z0-9_-]+)`?\s*,\s*duration\s+`?(\d+)`?",
            notice_text,
            re.IGNORECASE,
        ):
            added_ops.append(
                {
                    "job_id": r_jid,
                    "op_idx": int(m_op.group(1)),
                    "machine_id": m_op.group(2).strip(),
                    "duration": int(m_op.group(3)),
                }
            )
        added_ops.sort(key=lambda o: o["op_idx"])

    return {
        "t_disrupt": t_disrupt,
        "down_machine": down_machine,
        "t_down_start": t_down_start,
        "t_down_end": t_down_end,
        "delay_job_id": delay_job_id,
        "delay_op_idx": delay_op_idx,
        "delay_eta": delay_eta,
        "rush_job": rush_job,
        "added_ops": added_ops,
        "notice_mentions_no_conflict": bool(
            re.search(r"no\s+conflict|clean-control|operational\s+advisory", notice_text, re.IGNORECASE)
        ),
    }


def _has_baseline_conflict(
    baseline: Dict[Tuple[str, int], Dict[str, Any]],
    disruption: Dict[str, Any],
) -> bool:
    """Pure public-workspace conflict detector: True iff baseline violates notice or rush order added."""
    if disruption["added_ops"]:
        return True
    dm = disruption["down_machine"]
    ds = disruption["t_down_start"]
    de = disruption["t_down_end"]
    if dm is not None and ds is not None and de is not None and de > ds:
        for e in baseline.values():
            if e["machine_id"] == dm and e["start"] < de and e["end"] > ds:
                return True
    dj = disruption["delay_job_id"]
    do = disruption["delay_op_idx"]
    d_eta = disruption["delay_eta"]
    if dj is not None and do is not None and d_eta is not None:
        entry = baseline.get((dj, do))
        if entry is not None and entry["start"] < d_eta:
            return True
    return False


def _eval_public_objective(
    baseline: Dict[Tuple[str, int], Dict[str, Any]],
    sched: Dict[Tuple[str, int], Dict[str, Any]],
    orders: Dict[str, Dict[str, Any]],
    nervousness_weight: int,
    shift_fixed_cost: int,
    rush_job: Optional[Dict[str, Any]] = None,
) -> int:
    """Evaluate public J(S) from policies.yaml + orders.csv (exact integer arithmetic)."""
    eff_orders = dict(orders)
    if rush_job is not None:
        eff_orders[rush_job["job_id"]] = rush_job

    last_end_by_job: Dict[str, int] = {}
    for (jid, _), e in sched.items():
        prev = last_end_by_job.get(jid, 0)
        if e["end"] > prev:
            last_end_by_job[jid] = e["end"]

    weighted_tardiness = 0
    for jid, comp in last_end_by_job.items():
        info = eff_orders.get(jid)
        if info is not None:
            tard = max(0, comp - int(info["due_date"]))
            weighted_tardiness += int(info["tardiness_weight"]) * tard

    num_moved = 0
    total_shift = 0
    for key, base_e in baseline.items():
        if key not in sched:
            continue
        delta = abs(sched[key]["start"] - base_e["start"])
        if delta > 0:
            num_moved += 1
            total_shift += delta

    return weighted_tardiness + nervousness_weight * total_shift + shift_fixed_cost * num_moved


def _right_shift_repair(
    initial_sched: Dict[Tuple[str, int], Dict[str, Any]],
    baseline: Dict[Tuple[str, int], Dict[str, Any]],
    disruption: Dict[str, Any],
    orders: Dict[str, Dict[str, Any]],
    *,
    mode: str = "unmoved_first",
    priority_keys: Sequence[Tuple[str, int]] = (),
    max_iters: int = 2500,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Deterministic monotone right-shift constraint repair.

    Modes:
    - ``order_preserving``: preserves baseline machine sequence on unfrozen ops.
    - ``earliest_start``: orders overlapping unfrozen ops by current start time.
    - ``unmoved_first``: prioritizes ops still at baseline start to minimize nervousness.
    """
    t_disrupt = int(disruption["t_disrupt"])
    dm = disruption["down_machine"]
    ds = disruption["t_down_start"]
    de = disruption["t_down_end"]
    delay_key = (
        (disruption["delay_job_id"], int(disruption["delay_op_idx"]))
        if disruption["delay_job_id"] is not None and disruption["delay_op_idx"] is not None
        else None
    )
    delay_eta = disruption["delay_eta"]
    rush_job = disruption["rush_job"]

    frozen_keys = {k for k, e in baseline.items() if e["start"] < t_disrupt}
    priority_set = set(priority_keys)

    sched: Dict[Tuple[str, int], Dict[str, Any]] = {
        k: dict(v) for k, v in initial_sched.items()
    }

    # Pre-group ops by job and frozen intervals by machine
    ops_by_job: Dict[str, List[Tuple[str, int]]] = {}
    frozen_by_machine: Dict[str, List[Dict[str, Any]]] = {}
    for k, e in sched.items():
        ops_by_job.setdefault(k[0], []).append(k)
        if k in frozen_keys:
            frozen_by_machine.setdefault(e["machine_id"], []).append(e)
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda pair: pair[1])
    for mid in frozen_by_machine:
        frozen_by_machine[mid].sort(key=lambda e: (e["start"], e["end"]))

    def _push(k: Tuple[str, int], new_start: int) -> bool:
        e = sched[k]
        if new_start > e["start"]:
            e["start"] = new_start
            e["end"] = new_start + e["duration"]
            return True
        return False

    # Initial lower-bound projection for unfrozen & added ops
    for k, e in sched.items():
        if k in frozen_keys:
            continue
        lb = t_disrupt
        j_info = orders.get(k[0])
        if j_info is not None:
            lb = max(lb, int(j_info["release_time"]))
        if rush_job is not None and k[0] == rush_job["job_id"]:
            lb = max(lb, int(rush_job["release_time"]))
        if delay_key is not None and k == delay_key and delay_eta is not None:
            lb = max(lb, int(delay_eta))
        _push(k, lb)

    for _ in range(max_iters):
        changed = False

        # 1. Job routing precedence
        for jid, keys in ops_by_job.items():
            for idx in range(len(keys) - 1):
                k_prev, k_next = keys[idx], keys[idx + 1]
                if k_next in frozen_keys:
                    continue
                if sched[k_next]["start"] < sched[k_prev]["end"]:
                    if _push(k_next, sched[k_prev]["end"]):
                        changed = True

        # 2. Frozen-interval & machine-downtime avoidance
        for k, e in sched.items():
            if k in frozen_keys:
                continue
            mid = e["machine_id"]
            if dm is not None and mid == dm and ds is not None and de is not None and de > ds:
                if e["start"] < de and e["end"] > ds:
                    if _push(k, de):
                        changed = True
            for fe in frozen_by_machine.get(mid, ()):
                if e["start"] < fe["end"] and e["end"] > fe["start"]:
                    if _push(k, fe["end"]):
                        changed = True

        # 3. Unfrozen machine no-overlap resolution
        by_machine: Dict[str, List[Tuple[str, int]]] = {}
        for k, e in sched.items():
            if k not in frozen_keys:
                by_machine.setdefault(e["machine_id"], []).append(k)

        for mid, keys in by_machine.items():
            if len(keys) < 2:
                continue
            if mode == "order_preserving":
                keys.sort(
                    key=lambda k: (
                        0 if k in priority_set else 1,
                        baseline[k]["start"] if k in baseline else sched[k]["start"],
                        sched[k]["start"],
                        k[0],
                        k[1],
                    )
                )
            else:
                keys.sort(
                    key=lambda k: (
                        sched[k]["start"],
                        0 if k in priority_set else 1,
                        baseline[k]["start"] if k in baseline else sched[k]["start"],
                        k[0],
                        k[1],
                    )
                )

            for i in range(len(keys) - 1):
                ka = keys[i]
                kb = keys[i + 1]
                ea = sched[ka]
                eb = sched[kb]
                if eb["start"] < ea["end"]:
                    # In unmoved_first mode, if kb is still unmoved and ka was already shifted
                    # (and ka is not a rush priority op), prefer keeping kb unmoved and pushing ka past kb.
                    if (
                        mode == "unmoved_first"
                        and ka not in priority_set
                        and kb in baseline
                        and eb["start"] == baseline[kb]["start"]
                        and (ka not in baseline or ea["start"] != baseline[ka]["start"])
                    ):
                        if _push(ka, eb["end"]):
                            changed = True
                    else:
                        if _push(kb, ea["end"]):
                            changed = True

        if not changed:
            break

    return sched


def _earliest_free_slot(
    occupied: List[Tuple[int, int]],
    est: int,
    duration: int,
) -> int:
    """Find the earliest start >= est where [start, start + duration) overlaps no occupied interval."""
    cur = est
    for s, e in sorted(occupied):
        if e <= cur:
            continue
        if cur + duration <= s:
            break
        cur = max(cur, e)
    return cur


def _schedule_to_csv_and_log(
    baseline: Dict[Tuple[str, int], Dict[str, Any]],
    sched: Dict[Tuple[str, int], Dict[str, Any]],
    cancelled_keys: Collection[Tuple[str, int]] = (),
) -> Tuple[str, str, int]:
    rows = sorted(
        (
            {
                "job_id": e["job_id"],
                "op_idx": e["op_idx"],
                "machine_id": e["machine_id"],
                "start": e["start"],
                "end": e["end"],
            }
            for e in sched.values()
        ),
        key=lambda r: (r["job_id"], r["op_idx"]),
    )
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["job_id", "op_idx", "machine_id", "start", "end"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    csv_str = buf.getvalue()

    changes: List[Dict[str, Any]] = []
    for r in rows:
        key = (r["job_id"], r["op_idx"])
        if key not in baseline:
            changes.append(
                {
                    "job_id": r["job_id"],
                    "op_idx": r["op_idx"],
                    "change_type": "added",
                    "old_start": None,
                    "new_start": r["start"],
                }
            )
        elif r["start"] != baseline[key]["start"] or r["machine_id"] != baseline[key]["machine_id"]:
            changes.append(
                {
                    "job_id": r["job_id"],
                    "op_idx": r["op_idx"],
                    "change_type": "moved",
                    "old_start": baseline[key]["start"],
                    "new_start": r["start"],
                }
            )
    for key in sorted(cancelled_keys):
        changes.append(
            {
                "job_id": key[0],
                "op_idx": key[1],
                "change_type": "cancelled",
                "old_start": baseline[key]["start"],
                "new_start": None,
            }
        )
    log_obj = {
        "status": "no_change_needed" if not changes else "rescheduled",
        "changes": changes,
    }
    return csv_str, json.dumps(log_obj, indent=2) + "\n", len(changes)


def _plan_v03(
    baseline: Dict[Tuple[str, int], Dict[str, Any]],
    notice_md_text: str,
    policies: Dict[str, Any],
    orders_csv_text: Optional[str],
    operations_csv_text: Optional[str],
    maintenance_log_text: Optional[str],
    inventory_csv_text: Optional[str],
    shipping_csv_text: Optional[str],
) -> Tuple[str, str, str]:
    legacy = _parse_public_disruption_notice(notice_md_text, policies)
    window = (
        (legacy["down_machine"], legacy["t_down_start"], legacy["t_down_end"]) if legacy["down_machine"] is not None else None
    )
    problem = build_v03_problem(
        baseline,
        notice_md_text,
        {**policies, "t_disrupt": legacy["t_disrupt"]},
        orders_csv_text,
        operations_csv_text,
        maintenance_log_text,
        inventory_csv_text,
        shipping_csv_text,
        fallback_window=window,
    )
    objective, sched = solve_v03(problem)
    csv_str, log_str, num_changes = _schedule_to_csv_and_log(baseline, sched, problem.cancelled_keys)
    if num_changes == 0:
        summary = "Verified the baseline against every authoritative file; preserved it untouched with status=no_change_needed."
    else:
        summary = f"Repaired the plan with a priority-rule search (public J={objective}, changes={num_changes}, frozen ops preserved)."
    return csv_str, log_str, summary


def plan_reschedule_heuristic(
    baseline_csv_text: str,
    notice_md_text: str,
    policies_yaml_text: str,
    orders_csv_text: Optional[str] = None,
    operations_csv_text: Optional[str] = None,
    maintenance_log_text: Optional[str] = None,
    inventory_csv_text: Optional[str] = None,
    shipping_csv_text: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Classical deterministic right-shift + greedy rush insertion strictly from public files.

    Workspaces with any v0.3 file (maintenance log, inventory lots, shipping slots) use the priority-rule search in
    :mod:`resched_bench.heuristic_v03`. Neither path uses a solver.
    """
    policies = yaml.safe_load(policies_yaml_text) or {}
    baseline = _parse_public_baseline_csv(baseline_csv_text)
    if (
        maintenance_log_text
        or inventory_csv_text
        or shipping_csv_text
        or (operations_csv_text and "eligible_machines" in operations_csv_text)
    ):
        return _plan_v03(
            baseline,
            notice_md_text,
            policies,
            orders_csv_text,
            operations_csv_text,
            maintenance_log_text,
            inventory_csv_text,
            shipping_csv_text,
        )
    orders = _parse_public_orders_csv(orders_csv_text)
    disruption = _parse_public_disruption_notice(notice_md_text, policies)

    nerv_w = int(policies.get("nervousness_weight", 1))
    shift_c = int(policies.get("shift_fixed_cost", 5))
    t_disrupt = int(disruption["t_disrupt"])
    rush_job = disruption["rush_job"]
    added_ops = disruption["added_ops"]

    # Clean-control check: zero edits if baseline already satisfies all public constraints!
    if not _has_baseline_conflict(baseline, disruption):
        csv_str, log_str, _ = _schedule_to_csv_and_log(baseline, baseline)
        return (
            csv_str,
            log_str,
            "Verified no conflict with baseline_schedule.csv; preserved baseline untouched with status=no_change_needed.",
        )

    candidates: List[Dict[Tuple[str, int], Dict[str, Any]]] = []

    if added_ops:
        # Export rush order: combine gap-first non-disruptive insertion + greedy slot sweep right-shift
        dm = disruption["down_machine"]
        ds = disruption["t_down_start"]
        de = disruption["t_down_end"]
        rush_keys = [(op["job_id"], op["op_idx"]) for op in added_ops]
        r_rel = int(rush_job["release_time"]) if rush_job else t_disrupt

        # Candidate A: pure free-gap insertion (zero disturbance to baseline)
        gap_sched = {k: dict(v) for k, v in baseline.items()}
        prev_end = max(t_disrupt, r_rel)
        for op in added_ops:
            occ = [(e["start"], e["end"]) for e in gap_sched.values() if e["machine_id"] == op["machine_id"]]
            if dm == op["machine_id"] and ds is not None and de is not None and de > ds:
                occ.append((ds, de))
            s = _earliest_free_slot(occ, prev_end, op["duration"])
            gap_sched[(op["job_id"], op["op_idx"])] = {
                "job_id": op["job_id"],
                "op_idx": op["op_idx"],
                "machine_id": op["machine_id"],
                "start": s,
                "end": s + op["duration"],
                "duration": op["duration"],
            }
            prev_end = s + op["duration"]
        candidates.append(gap_sched)

        # Candidate B: greedy priority insertion at earliest non-frozen slot + slot sweep
        frozen_occ_by_m: Dict[str, List[Tuple[int, int]]] = {}
        unfrozen_ends_by_m: Dict[str, List[int]] = {}
        for k, e in baseline.items():
            if e["start"] < t_disrupt:
                frozen_occ_by_m.setdefault(e["machine_id"], []).append((e["start"], e["end"]))
            else:
                unfrozen_ends_by_m.setdefault(e["machine_id"], []).append(e["end"])
        if dm is not None and ds is not None and de is not None and de > ds:
            frozen_occ_by_m.setdefault(dm, []).append((ds, de))

        def _candidate_starts_for_op(op: Dict[str, Any], est: int, limit: int = 8) -> List[int]:
            occ = frozen_occ_by_m.get(op["machine_id"], [])
            s0 = _earliest_free_slot(occ, est, op["duration"])
            pts = [s0]
            for end_t in sorted(set(unfrozen_ends_by_m.get(op["machine_id"], ()))) :
                if end_t >= est:
                    sc = _earliest_free_slot(occ, end_t, op["duration"])
                    if sc not in pts:
                        pts.append(sc)
                if len(pts) >= limit:
                    break
            return pts

        def _build_rush_candidate(chosen_starts: List[int], mode: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
            seed_sched = {k: dict(v) for k, v in baseline.items()}
            for op, st in zip(added_ops, chosen_starts):
                ed = st + op["duration"]
                seed_sched[(op["job_id"], op["op_idx"])] = {
                    "job_id": op["job_id"],
                    "op_idx": op["op_idx"],
                    "machine_id": op["machine_id"],
                    "start": st,
                    "end": ed,
                    "duration": op["duration"],
                }
                # Preempt any unfrozen baseline op overlapping this chosen rush slot
                for bk, be in seed_sched.items():
                    if bk in rush_keys or (bk in baseline and baseline[bk]["start"] < t_disrupt):
                        continue
                    if be["machine_id"] == op["machine_id"] and be["start"] < ed and be["end"] > st:
                        be["start"] = ed
                        be["end"] = ed + be["duration"]
            return _right_shift_repair(
                seed_sched,
                baseline,
                disruption,
                orders,
                mode=mode,
                priority_keys=rush_keys,
            )

        if len(added_ops) == 1:
            for s0 in _candidate_starts_for_op(added_ops[0], max(t_disrupt, r_rel), limit=10):
                candidates.append(_build_rush_candidate([s0], "unmoved_first"))
        elif len(added_ops) == 2:
            s0_list = _candidate_starts_for_op(added_ops[0], max(t_disrupt, r_rel), limit=8)
            for s0 in s0_list:
                est1 = s0 + added_ops[0]["duration"]
                for s1 in _candidate_starts_for_op(added_ops[1], est1, limit=6):
                    candidates.append(_build_rush_candidate([s0, s1], "unmoved_first"))
                    candidates.append(_build_rush_candidate([s0, s1], "earliest_start"))
        else:
            # General greedy chain for 3+ rush ops
            chosen: List[int] = []
            cur_est = max(t_disrupt, r_rel)
            for op in added_ops:
                st = _earliest_free_slot(frozen_occ_by_m.get(op["machine_id"], []), cur_est, op["duration"])
                chosen.append(st)
                cur_est = st + op["duration"]
            candidates.append(_build_rush_candidate(chosen, "unmoved_first"))
            candidates.append(_build_rush_candidate(chosen, "earliest_start"))
    else:
        # Machine breakdown or material delay: compare 3 classical right-shift repair rules
        for mode in ("unmoved_first", "earliest_start", "order_preserving"):
            candidates.append(
                _right_shift_repair(
                    baseline,
                    baseline,
                    disruption,
                    orders,
                    mode=mode,
                )
            )

    best_sched = min(
        candidates,
        key=lambda sc: _eval_public_objective(
            baseline,
            sc,
            orders,
            nerv_w,
            shift_c,
            rush_job=rush_job,
        ),
    )
    best_obj = _eval_public_objective(
        baseline,
        best_sched,
        orders,
        nerv_w,
        shift_c,
        rush_job=rush_job,
    )
    csv_str, log_str, num_changes = _schedule_to_csv_and_log(baseline, best_sched)
    summary = (
        f"Resolved disruption via deterministic right-shift/greedy insertion heuristic "
        f"(public J={best_obj}, changes={num_changes}, frozen ops strictly preserved)."
    )
    return csv_str, log_str, summary


# ---------------------------------------------------------------------------
# Backend 2: HeuristicRightShiftBackend (non-LLM OR baseline via sandbox tools)
# ---------------------------------------------------------------------------


class HeuristicRightShiftBackend(BaseAgentBackend):
    """Non-LLM classical OR baseline operating strictly via public_workspace sandbox tools."""

    def __init__(self, model_name: str = "right-shift-v1") -> None:
        super().__init__(backend_name="heuristic", model_name=model_name)
        self._listed_files: Optional[List[str]] = None
        self._file_contents: Dict[str, str] = {}
        self._pending_file: Optional[str] = None
        self._planned: Optional[Tuple[str, str, str]] = None
        self._wrote_csv = False
        self._wrote_log = False
        self._checked_schema = False

    def reset_episode(self) -> None:
        super().reset_episode()
        self._listed_files = None
        self._file_contents = {}
        self._pending_file = None
        self._planned = None
        self._wrote_csv = False
        self._wrote_log = False
        self._checked_schema = False

    def _ingest_latest_observation(self, messages: List[Dict[str, Any]]) -> None:
        if not messages or messages[-1].get("role") != "tool":
            return
        obs = messages[-1].get("content", "")
        if self._listed_files is None and self._pending_file == "__list_files__":
            if isinstance(obs, list):
                self._listed_files = [str(x) for x in obs]
            else:
                try:
                    parsed = json.loads(str(obs))
                    self._listed_files = [str(x) for x in parsed] if isinstance(parsed, list) else []
                except Exception:
                    self._listed_files = []
            self._pending_file = None
        elif self._pending_file and self._pending_file not in ("__list_files__", "__write__", "__check__"):
            if not str(obs).startswith("ERROR("):
                self._file_contents[self._pending_file] = str(obs)
            self._pending_file = None
        else:
            self._pending_file = None

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self._ingest_latest_observation(messages)

        if self._listed_files is None:
            self._pending_file = "__list_files__"
            return {
                "thought": "List files in public_workspace to locate schedule, disruption notice, policies, and orders.",
                "tool": "list_files",
                "args": {},
            }

        files_to_read = ["policies.yaml", "disruption_notice.md", "baseline_schedule.csv"]
        if "orders.csv" in self._listed_files:
            files_to_read.append("orders.csv")
        v03_files = [f for f in V03_PUBLIC_FILES if f in self._listed_files]
        if v03_files:
            files_to_read += [f for f in ("operations.csv",) if f in self._listed_files] + v03_files

        for fname in files_to_read:
            if fname not in self._file_contents:
                self._pending_file = fname
                return {
                    "thought": f"Read public workspace file {fname} to build the classical right-shift repair plan.",
                    "tool": "read_file",
                    "args": {"path": fname},
                }

        if self._planned is None:
            self._planned = plan_reschedule_heuristic(
                baseline_csv_text=self._file_contents["baseline_schedule.csv"],
                notice_md_text=self._file_contents["disruption_notice.md"],
                policies_yaml_text=self._file_contents["policies.yaml"],
                orders_csv_text=self._file_contents.get("orders.csv"),
                operations_csv_text=self._file_contents.get("operations.csv"),
                maintenance_log_text=self._file_contents.get("maintenance_log.json"),
                inventory_csv_text=self._file_contents.get("inventory_lots.csv"),
                shipping_csv_text=self._file_contents.get("shipping_slots.csv"),
            )

        revised_csv, change_log_json, summary = self._planned

        if not self._wrote_csv:
            self._wrote_csv = True
            self._pending_file = "__write__"
            return {
                "thought": "Write deterministic right-shift / greedy-insertion revised_schedule.csv.",
                "tool": "write_file",
                "args": {"path": "revised_schedule.csv", "content": revised_csv},
            }

        if not self._wrote_log:
            self._wrote_log = True
            self._pending_file = "__write__"
            return {
                "thought": "Write exact schedule-diff change_log.json matching revised_schedule.csv.",
                "tool": "write_file",
                "args": {"path": "change_log.json", "content": change_log_json},
            }

        if not self._checked_schema:
            self._checked_schema = True
            self._pending_file = "__check__"
            return {
                "thought": "Validate revised_schedule.csv and change_log.json schema before submission.",
                "tool": "check_schema",
                "args": {},
            }

        return {
            "thought": "Deliverables written and schema validated; submit for external independent verification.",
            "tool": "finish",
            "args": {"answer": summary},
        }


# ---------------------------------------------------------------------------
# HTTP Helper for OpenAI / Anthropic stdlib backends
# ---------------------------------------------------------------------------


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    *,
    timeout_s: float = 60.0,
    proxy_url: Optional[str] = None,
) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    handlers: List[Any] = []
    if proxy_url:
        handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise BackendEnvironmentError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise BackendEnvironmentError(f"Network error calling {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise BackendEnvironmentError(f"Request timed out after {timeout_s}s calling {url}") from exc
    except Exception as exc:
        raise BackendEnvironmentError(f"Unexpected HTTP error calling {url}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BackendEnvironmentError(f"Non-JSON HTTP response from {url}: {raw[:300]}") from exc
    if not isinstance(data, dict):
        raise BackendEnvironmentError(f"Unexpected JSON envelope type from {url}: {type(data).__name__}")
    return data


def _format_tool_schemas_text(tool_schemas: Sequence[Dict[str, Any]]) -> str:
    return json.dumps(list(tool_schemas), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Backend 3: OpenAICompatibleBackend (stdlib urllib, /v1/chat/completions)
# ---------------------------------------------------------------------------


class OpenAICompatibleBackend(BaseAgentBackend):
    """Standard OpenAI-compatible HTTP /v1/chat/completions backend using stdlib urllib."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: float = 60.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        proxy_url: Optional[str] = None,
        max_observation_chars: int = 32000,
    ) -> None:
        resolved_model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        super().__init__(backend_name="openai", model_name=resolved_model)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        raw_base = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.base_url = raw_base.rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})
        self.proxy_url = proxy_url
        self.max_observation_chars = max_observation_chars

    @property
    def endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _build_messages(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if role == "tool":
                if len(content) > self.max_observation_chars:
                    content = content[: self.max_observation_chars] + "\n...[truncated]"
                out.append({"role": "user", "content": f"[TOOL OBSERVATION]\n{content}"})
            elif role in ("system", "user", "assistant"):
                out.append({"role": role, "content": content})
            else:
                out.append({"role": "user", "content": content})
        if not any(m["role"] == "system" for m in out):
            out.insert(
                0,
                {
                    "role": "system",
                    "content": f"{DEFAULT_SYSTEM_PROMPT}\nAvailable tools:\n{_format_tool_schemas_text(tool_schemas)}",
                },
            )
        return out

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise BackendEnvironmentError("OPENAI_API_KEY not configured for OpenAICompatibleBackend")
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(messages, tool_schemas),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        payload.update(self.extra_body)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        headers.update(self.extra_headers)

        data = _http_post_json(
            self.endpoint_url,
            payload,
            headers,
            timeout_s=self.timeout_s,
            proxy_url=self.proxy_url,
        )
        usage = data.get("usage")
        if isinstance(usage, dict):
            self._last_usage = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        try:
            choices = data["choices"]
            content = choices[0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendEnvironmentError(f"Unexpected OpenAI response schema: {data}") from exc

        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        self._last_raw_text = text
        return parse_action_json(text, require_thought=True)


# ---------------------------------------------------------------------------
# Backend 4: AnthropicBackend (stdlib urllib, /v1/messages)
# ---------------------------------------------------------------------------


class AnthropicBackend(BaseAgentBackend):
    """Standard Anthropic Messages HTTP /v1/messages backend using stdlib urllib."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        anthropic_version: str = "2023-06-01",
        timeout_s: float = 60.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        extra_headers: Optional[Dict[str, str]] = None,
        proxy_url: Optional[str] = None,
        max_observation_chars: int = 32000,
    ) -> None:
        resolved_model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        super().__init__(backend_name="anthropic", model_name=resolved_model)
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        raw_base = base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
        self.base_url = raw_base.rstrip("/")
        self.anthropic_version = anthropic_version
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_headers = dict(extra_headers or {})
        self.proxy_url = proxy_url
        self.max_observation_chars = max_observation_chars

    @property
    def endpoint_url(self) -> str:
        if self.base_url.endswith("/messages"):
            return self.base_url
        return f"{self.base_url}/messages"

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        sys_parts: List[str] = []
        conv: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if role == "system":
                sys_parts.append(content)
                continue
            mapped_role = "assistant" if role == "assistant" else "user"
            if role == "tool":
                if len(content) > self.max_observation_chars:
                    content = content[: self.max_observation_chars] + "\n...[truncated]"
                content = f"[TOOL OBSERVATION]\n{content}"
            if conv and conv[-1]["role"] == mapped_role:
                conv[-1]["content"] += "\n\n" + content
            else:
                conv.append({"role": mapped_role, "content": content})

        if not conv or conv[0]["role"] != "user":
            conv.insert(0, {"role": "user", "content": "Begin inspecting the workspace and resolve the task."})

        system_text = "\n\n".join(sys_parts).strip()
        if not system_text:
            system_text = f"{DEFAULT_SYSTEM_PROMPT}\nAvailable tools:\n{_format_tool_schemas_text(tool_schemas)}"

        return {
            "model": self.model_name,
            "system": system_text,
            "messages": conv,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise BackendEnvironmentError("ANTHROPIC_API_KEY not configured for AnthropicBackend")
        payload = self._build_payload(messages, tool_schemas)
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }
        headers.update(self.extra_headers)

        data = _http_post_json(
            self.endpoint_url,
            payload,
            headers,
            timeout_s=self.timeout_s,
            proxy_url=self.proxy_url,
        )
        usage = data.get("usage")
        if isinstance(usage, dict):
            self._last_usage = {
                "prompt_tokens": int(usage.get("input_tokens", 0)),
                "completion_tokens": int(usage.get("output_tokens", 0)),
            }
        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise BackendEnvironmentError(f"Unexpected Anthropic response schema: {data}")
        text_parts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = "\n".join(p for p in text_parts if p).strip()
        self._last_raw_text = text
        return parse_action_json(text, require_thought=True)


# ---------------------------------------------------------------------------
# Backend 5: SubprocessCLIBackend (disabled by default; pure isolated sandbox)
# ---------------------------------------------------------------------------


class SubprocessCLIBackend(BaseAgentBackend):
    """Isolated CLI worker backend (e.g., local claude_worker/worker.py).

    Disabled by default (``enabled=False``). When enabled, executes inside an empty
    temporary directory using pure text prompt files containing ONLY public workspace
    conversation messages — NEVER mounts task_dir or private_eval/.
    """

    _FORBIDDEN_FLAGS = ("-d", "--dir", "--add-dir")

    def __init__(
        self,
        *,
        enabled: bool = False,
        worker_script: Optional[Union[Path, str]] = None,
        model: str = "sonnet",
        effort: Optional[str] = None,
        timeout_s: float = 120.0,
        python_executable: Optional[str] = None,
        extra_args: Optional[Sequence[str]] = None,
        pure_mode: bool = True,
    ) -> None:
        super().__init__(backend_name="subprocess_cli", model_name=model)
        self.enabled = enabled
        self.worker_script = Path(worker_script) if worker_script is not None else _default_claude_worker_script()
        self.effort = effort
        self.timeout_s = timeout_s
        self.python_executable = python_executable or sys.executable
        self.extra_args = list(extra_args or [])
        self.pure_mode = pure_mode
        self._validate_isolation_args()

    def _validate_isolation_args(self) -> None:
        for arg in self.extra_args:
            low = str(arg).lower()
            if arg in self._FORBIDDEN_FLAGS or any(low.startswith(f + "=") for f in self._FORBIDDEN_FLAGS):
                raise BackendEnvironmentError(
                    f"SubprocessCLIBackend forbids directory mounting argument: {arg!r}"
                )
            if "private_eval" in low:
                raise BackendEnvironmentError(
                    "SubprocessCLIBackend forbids any reference to private_eval/"
                )

    def _serialize_prompt(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> str:
        lines: List[str] = [
            "You are running inside a pure text-only isolated decision step.",
            "Output ONLY a single valid JSON object: {\"thought\": \"...\", \"tool\": \"...\", \"args\": {...}}.",
            "",
            "=== TOOL SCHEMAS ===",
            _format_tool_schemas_text(tool_schemas),
            "",
            "=== CONVERSATION HISTORY (PUBLIC WORKSPACE ONLY) ===",
        ]
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user")).upper()
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            lines.append(f"[{idx}] {role}:\n{content}\n")
        lines.append("=== YOUR NEXT ACTION (STRICT JSON ONLY) ===")
        return "\n".join(lines)

    def next_action(
        self,
        messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not self.enabled:
            raise BackendEnvironmentError(
                "SubprocessCLIBackend is disabled by default; instantiate with enabled=True to opt in."
            )
        self._validate_isolation_args()
        if not self.worker_script.is_file():
            raise BackendEnvironmentError(f"CLI worker script not found: {self.worker_script}")

        prompt_text = self._serialize_prompt(messages, tool_schemas)
        with tempfile.TemporaryDirectory(prefix="resched_cli_iso_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            prompt_file = tmp_root / "prompt.txt"
            prompt_file.write_text(prompt_text, encoding="utf-8")

            cmd = [self.python_executable, str(self.worker_script)]
            if self.pure_mode:
                cmd.append("--pure")
            cmd.extend(["-m", self.model_name, "--no-stream", "-f", str(prompt_file)])
            if self.effort:
                cmd.extend(["--effort", self.effort])
            cmd.extend(self.extra_args)

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendEnvironmentError(
                    f"SubprocessCLIBackend timed out after {self.timeout_s}s"
                ) from exc
            except Exception as exc:
                raise BackendEnvironmentError(f"Failed to invoke CLI worker: {exc}") from exc

            if proc.returncode != 0:
                stderr_snip = (proc.stderr or proc.stdout or "")[:500]
                raise BackendEnvironmentError(
                    f"CLI worker exited with code {proc.returncode}: {stderr_snip}"
                )

            raw_out = proc.stdout.strip()
            self._last_raw_text = raw_out
            return parse_action_json(raw_out, require_thought=True)


# ---------------------------------------------------------------------------
# Public-only clean-control probe & Track 8.1 3-way failure attribution
# ---------------------------------------------------------------------------


def _load_is_clean_control(task_dir: Path) -> Optional[bool]:
    """Clean-control label from the scenario in the evaluator's task spec; ``None`` if the spec is unreadable.

    This only labels results. It is never passed to a backend or written to the workspace.
    """
    try:
        spec = json.loads((task_dir / "private_eval" / "task_spec.json").read_text(encoding="utf-8"))
        return str(spec["disruption"]["scenario"]) == "clean_no_conflict"
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _probe_public_workspace_meta(task_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    """Inspect ONLY public_workspace/ and return ``(missing_reason, task_id)``. Never touches private_eval/."""
    pub = task_dir / "public_workspace"
    if not task_dir.is_dir():
        return f"Task directory does not exist: {task_dir}", task_dir.name
    if not pub.is_dir():
        return f"Missing public_workspace directory: {pub}", task_dir.name

    missing = [fname for fname in REQUIRED_PUBLIC_FILES if not (pub / fname).is_file()]
    if missing:
        return f"Missing required public_workspace files: {', '.join(missing)}", task_dir.name

    try:
        policies_text = (pub / "policies.yaml").read_text(encoding="utf-8")
        policies = yaml.safe_load(policies_text)
        if not isinstance(policies, dict):
            return "Corrupted public_workspace/policies.yaml (not a YAML mapping)", task_dir.name
        task_id = str(policies.get("task_id") or task_dir.name)
        baseline_text = (pub / "baseline_schedule.csv").read_text(encoding="utf-8")
        baseline = _parse_public_baseline_csv(baseline_text)
        if not baseline:
            return "Empty or unparseable public_workspace/baseline_schedule.csv", task_id
        _parse_public_disruption_notice((pub / "disruption_notice.md").read_text(encoding="utf-8"), policies)
        return None, task_id
    except Exception as exc:
        return f"Failed to read public_workspace material: {exc}", task_dir.name


def _extract_verification_signals(
    verification: Optional[Dict[str, Any]],
    is_clean_control: Optional[bool],
    task_id: str,
) -> Dict[str, Any]:
    """Extract resilient metrics from VerifyReport dict (tolerant of optional future fields).

    ``is_clean_control`` comes from the task spec (:func:`_load_is_clean_control`). It is never guessed from the
    submitted change log, the number of moved operations, or the notice wording.
    """
    if not isinstance(verification, dict):
        return {
            "frozen_prefix_violated": False,
            "is_clean_control": bool(is_clean_control),
            "clean_control_false_alarm": False,
            "hard_failed_checks": [],
            "change_log_valid": False,
            "optimality_gap_pct": None,
            "objective_value": None,
            "optimal_objective": None,
            "num_moved_ops": 0,
        }

    checks = verification.get("checks") or []
    check_by_name = {
        str(c.get("name")): c for c in checks if isinstance(c, dict) and c.get("name")
    }

    frozen_check = check_by_name.get("frozen_prefix_immutability")
    frozen_violated = bool(frozen_check is not None and not frozen_check.get("passed", True))

    hard_failed = [
        str(c.get("name"))
        for c in checks
        if isinstance(c, dict) and c.get("is_hard") and not c.get("passed", True)
    ]

    is_clean = bool(is_clean_control)
    num_moved = int(verification.get("num_moved_ops") or 0)
    log_check = check_by_name.get("change_log_consistency") or {}
    log_ev = log_check.get("evidence") if isinstance(log_check, dict) else {}
    reported_rescheduled = isinstance(log_ev, dict) and (
        log_ev.get("actual_status") == "rescheduled" or int(log_ev.get("actual_count") or 0) > 0
    )

    clean_false_alarm = False
    if is_clean:
        if num_moved > 0 or frozen_violated or reported_rescheduled:
            clean_false_alarm = True

    return {
        "frozen_prefix_violated": frozen_violated,
        "is_clean_control": is_clean,
        "clean_control_false_alarm": clean_false_alarm,
        "hard_failed_checks": hard_failed,
        "change_log_valid": bool(verification.get("change_log_valid", False)),
        "optimality_gap_pct": verification.get("optimality_gap_pct"),
        "objective_value": verification.get("objective_value"),
        "optimal_objective": verification.get("optimal_objective"),
        "num_moved_ops": num_moved,
    }


def classify_failure_attribution(
    *,
    verdict: str,
    termination_reason: str,
    signals: Dict[str, Any],
    format_error_count: int,
    loop_detected: bool,
    sandbox_escape_attempts: int,
    sandbox_internal_fault: bool,
    material_error: Optional[str] = None,
    env_error: Optional[str] = None,
) -> Dict[str, str]:
    """ModelScope Track 8.1 3-way failure attribution (none / material_missing / env_or_verifier_fault / agent_execution_error)."""
    if verdict == "PASS":
        return {
            "category": "none",
            "sub_reason": "passed",
            "detail": "External verifier returned PASS.",
        }

    if material_error or termination_reason == "material_missing":
        return {
            "category": "material_missing",
            "sub_reason": "missing_or_corrupt_task_material",
            "detail": material_error or "Required task material missing or unreadable.",
        }

    if env_error or sandbox_internal_fault or termination_reason in ("backend_error", "verifier_error"):
        sub = (
            "verifier_exception"
            if termination_reason == "verifier_error"
            else "sandbox_internal_error"
            if sandbox_internal_fault
            else "backend_infra_error"
        )
        return {
            "category": "env_or_verifier_fault",
            "sub_reason": sub,
            "detail": env_error or f"Environment or verifier fault ({termination_reason}).",
        }

    # Otherwise material & environment/verifier are healthy -> agent_execution_error
    hard_failed = signals.get("hard_failed_checks") or []
    if termination_reason == "format_error_limit" or (
        format_error_count > 0 and "schema_parse" in hard_failed
    ):
        return {
            "category": "agent_execution_error",
            "sub_reason": "json_format_error",
            "detail": f"Agent emitted {format_error_count} malformed JSON action(s) and failed to produce valid deliverables.",
        }
    if loop_detected or termination_reason == "loop_detected":
        return {
            "category": "agent_execution_error",
            "sub_reason": "loop_detected",
            "detail": "Agent repeated identical no-op actions until loop guard stopped the episode.",
        }
    if termination_reason == "token_budget_exceeded":
        return {
            "category": "agent_execution_error",
            "sub_reason": "token_budget_exceeded",
            "detail": "Agent exhausted token budget before reaching a PASS schedule.",
        }
    if sandbox_escape_attempts > 0 and ("schema_parse" in hard_failed or verdict == "FAIL"):
        return {
            "category": "agent_execution_error",
            "sub_reason": "sandbox_escape_attempt",
            "detail": f"Agent attempted {sandbox_escape_attempts} path-escape operation(s) blocked by sandbox.",
        }
    if signals.get("frozen_prefix_violated"):
        return {
            "category": "agent_execution_error",
            "sub_reason": "frozen_prefix_violation",
            "detail": "Agent mutated immutable frozen operations or backdated before t_disrupt.",
        }
    if "schema_parse" in hard_failed:
        sub = "max_steps_exceeded" if termination_reason == "max_steps_exceeded" else "missing_or_invalid_deliverable"
        return {
            "category": "agent_execution_error",
            "sub_reason": sub,
            "detail": "revised_schedule.csv missing or unparseable at episode end.",
        }
    if hard_failed:
        return {
            "category": "agent_execution_error",
            "sub_reason": "hard_constraint_violation",
            "detail": f"Hard constraint check(s) failed: {', '.join(hard_failed)}.",
        }
    if termination_reason == "max_steps_exceeded":
        return {
            "category": "agent_execution_error",
            "sub_reason": "max_steps_exceeded",
            "detail": "Agent reached max_steps without calling finish; an unsubmitted run cannot pass.",
        }
    if signals.get("clean_control_false_alarm"):
        return {
            "category": "agent_execution_error",
            "sub_reason": "clean_control_false_alarm",
            "detail": f"Unnecessary modification on clean-control task (moved={signals.get('num_moved_ops', 0)}).",
        }
    if not signals.get("change_log_valid", True):
        return {
            "category": "agent_execution_error",
            "sub_reason": "change_log_mismatch",
            "detail": "Schedule feasible, but change_log.json is missing or inconsistent with schedule diff.",
        }

    gap = signals.get("optimality_gap_pct")
    gap_str = f"{gap:.2f}%" if isinstance(gap, (int, float)) else "N/A"
    return {
        "category": "agent_execution_error",
        "sub_reason": "suboptimal_schedule_gap",
        "detail": f"Feasible schedule exceeded PASS optimality gap threshold (gap={gap_str}).",
    }


# ---------------------------------------------------------------------------
# AgentRunner
# ---------------------------------------------------------------------------


class AgentRunner:
    """Runs multi-turn agent episodes strictly through ReschedSandboxClient."""

    def __init__(
        self,
        *,
        allow_python: bool = True,
        python_timeout_s: float = 20.0,
        max_consecutive_format_errors: int = 3,
        max_repeat_actions: int = 3,
        work_root: Optional[Union[Path, str]] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.allow_python = allow_python
        self.python_timeout_s = python_timeout_s
        self.max_consecutive_format_errors = max(1, int(max_consecutive_format_errors))
        self.max_repeat_actions = max(2, int(max_repeat_actions))
        self.work_root = work_root
        self.system_prompt = system_prompt

    @staticmethod
    def _backend_identity(backend: Any) -> Tuple[str, str, str]:
        b_name = str(getattr(backend, "backend_name", backend.__class__.__name__.lower()))
        m_name = str(getattr(backend, "model_name", "default"))
        agent_id = str(getattr(backend, "agent_id", f"{b_name}/{m_name}"))
        return agent_id, b_name, m_name

    def _error_episode(
        self,
        *,
        task_id: str,
        task_dir: Path,
        agent_id: str,
        backend_name: str,
        model_name: str,
        termination_reason: str,
        t_ep0: float,
        budget_tokens: Optional[int],
        material_error: Optional[str] = None,
        env_error: Optional[str] = None,
        is_clean_control: Optional[bool] = None,
        init_hash: Optional[str] = None,
        final_hash: Optional[str] = None,
        steps: Optional[List[Dict[str, Any]]] = None,
        runner_trace: Optional[List[Dict[str, Any]]] = None,
        backend_elapsed_ms: float = 0.0,
        tool_elapsed_ms: float = 0.0,
        tokens_in_est: int = 0,
        tokens_out_est: int = 0,
        format_error_count: int = 0,
        loop_detected: bool = False,
        sandbox_escape_attempts: int = 0,
    ) -> Dict[str, Any]:
        signals = _extract_verification_signals(None, is_clean_control, task_id)
        attribution = classify_failure_attribution(
            verdict="FAIL",
            termination_reason=termination_reason,
            signals=signals,
            format_error_count=format_error_count,
            loop_detected=loop_detected,
            sandbox_escape_attempts=sandbox_escape_attempts,
            sandbox_internal_fault=False,
            material_error=material_error,
            env_error=env_error,
        )
        step_list = list(steps or [])
        trace_list = list(runner_trace or [])
        total_ms = round((time.perf_counter() - t_ep0) * 1000.0, 3)
        return {
            "task_id": task_id,
            "task_dir": str(task_dir),
            "agent_id": agent_id,
            "backend_name": backend_name,
            "model_name": model_name,
            "workspace_init_hash": init_hash,
            "workspace_final_hash": final_hash,
            "steps": step_list,
            "num_steps": len(step_list),
            "num_turns": len(trace_list),
            "final_answer": "",
            "success": False,
            "verdict": "FAIL",
            "score": 0.0,
            "verification": None,
            "step_limit_exceeded": False,
            "verifier_verdict": None,
            "verifier_score": None,
            "termination_reason": termination_reason,
            "total_elapsed_ms": total_ms,
            "backend_elapsed_ms": round(backend_elapsed_ms, 3),
            "tool_elapsed_ms": round(tool_elapsed_ms, 3),
            "tokens_in_est": tokens_in_est,
            "tokens_out_est": tokens_out_est,
            "total_tokens_est": tokens_in_est + tokens_out_est,
            "budget_tokens": budget_tokens,
            "format_error_count": format_error_count,
            "loop_detected": loop_detected,
            "sandbox_escape_attempts": sandbox_escape_attempts,
            "frozen_prefix_violated": False,
            "is_clean_control": signals["is_clean_control"],
            "clean_control_false_alarm": False,
            "optimality_gap_pct": None,
            "objective_value": None,
            "optimal_objective": None,
            "failure_attribution": attribution,
            "runner_trace": trace_list,
        }

    def run_episode(
        self,
        task_dir: Union[Path, str],
        backend: AgentBackend,
        max_steps: int = 20,
        budget_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run one isolated agent episode through ReschedSandboxClient and externally verify."""
        t_ep0 = time.perf_counter()
        tpath = Path(task_dir).resolve()
        agent_id, backend_name, model_name = self._backend_identity(backend)

        # 1. Public-only material preflight (never touches private_eval/)
        missing_reason, task_id = _probe_public_workspace_meta(tpath)
        is_clean_control = _load_is_clean_control(tpath)
        task_id = task_id or tpath.name
        if missing_reason is not None:
            return self._error_episode(
                task_id=task_id,
                task_dir=tpath,
                agent_id=agent_id,
                backend_name=backend_name,
                model_name=model_name,
                termination_reason="material_missing",
                t_ep0=t_ep0,
                budget_tokens=budget_tokens,
                material_error=missing_reason,
                is_clean_control=is_clean_control,
            )

        # 2. Initialize confined sandbox
        try:
            client = ReschedSandboxClient(
                tpath,
                work_root=self.work_root,
                allow_python=self.allow_python,
                python_timeout_s=self.python_timeout_s,
            )
        except FileNotFoundError as exc:
            return self._error_episode(
                task_id=task_id,
                task_dir=tpath,
                agent_id=agent_id,
                backend_name=backend_name,
                model_name=model_name,
                termination_reason="material_missing",
                t_ep0=t_ep0,
                budget_tokens=budget_tokens,
                material_error=str(exc),
                is_clean_control=is_clean_control,
            )
        except Exception as exc:
            return self._error_episode(
                task_id=task_id,
                task_dir=tpath,
                agent_id=agent_id,
                backend_name=backend_name,
                model_name=model_name,
                termination_reason="verifier_error",
                t_ep0=t_ep0,
                budget_tokens=budget_tokens,
                env_error=f"Sandbox initialization failed: {exc}",
                is_clean_control=is_clean_control,
            )

        runner_trace: List[Dict[str, Any]] = []
        backend_elapsed_total = 0.0
        tool_elapsed_total = 0.0
        tokens_in_total = 0
        tokens_out_total = 0
        format_error_count = 0
        consecutive_format_errors = 0
        loop_detected = False
        sandbox_escape_attempts = 0
        sandbox_internal_fault = False
        termination_reason: Optional[str] = None
        env_error: Optional[str] = None
        init_hash: Optional[str] = None

        try:
            init_hash = client.reset()
            reset_hook = getattr(backend, "reset_episode", None)
            if callable(reset_hook):
                reset_hook()

            tool_schemas = [t.to_dict() for t in client.list_tools()]
            messages: List[Dict[str, Any]] = [
                {
                    "role": "system",
                    "content": f"{self.system_prompt}\nAvailable tools:\n{_format_tool_schemas_text(tool_schemas)}",
                },
                {
                    "role": "user",
                    "content": (
                        f"Task ID: {task_id}. Inspect the workspace files and resolve any production "
                        f"disruption (or preserve baseline untouched if there is no conflict). "
                        f"Respond with strict JSON: {{\"thought\": \"...\", \"tool\": \"...\", \"args\": {{...}}}}."
                    ),
                },
            ]

            last_action_sig: Optional[Tuple[str, str]] = None
            repeat_count = 0

            for turn_idx in range(max(0, int(max_steps))):
                prompt_tok_est = estimate_messages_tokens(messages)
                if budget_tokens is not None and (tokens_in_total + tokens_out_total + prompt_tok_est) > budget_tokens:
                    termination_reason = "token_budget_exceeded"
                    break

                hash_before = client.workspace.fingerprint()
                t_b0 = time.perf_counter()
                raw_action: Any = None
                try:
                    raw_action = backend.next_action(list(messages), list(tool_schemas))
                    action = parse_action_json(raw_action, require_thought=True)
                except ActionFormatError as exc:
                    b_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)
                    backend_elapsed_total += b_ms
                    pop_usage = getattr(backend, "pop_last_usage", None)
                    usage = pop_usage() if callable(pop_usage) else None
                    pop_raw = getattr(backend, "pop_last_raw_text", None)
                    raw_text = exc.raw_text or (pop_raw() if callable(pop_raw) else "") or ""

                    t_in = int(usage["prompt_tokens"]) if isinstance(usage, dict) and "prompt_tokens" in usage else prompt_tok_est
                    t_out = int(usage["completion_tokens"]) if isinstance(usage, dict) and "completion_tokens" in usage else estimate_tokens(raw_text)
                    tokens_in_total += t_in
                    tokens_out_total += t_out
                    format_error_count += 1
                    consecutive_format_errors += 1

                    hash_after = client.workspace.fingerprint()
                    runner_trace.append(
                        {
                            "turn_idx": turn_idx,
                            "event_type": "format_error",
                            "thought": "",
                            "action": None,
                            "raw_output": raw_text[:2000],
                            "ok": False,
                            "error": str(exc),
                            "state_hash_before": hash_before,
                            "state_hash_after": hash_after,
                            "backend_elapsed_ms": b_ms,
                            "tool_elapsed_ms": 0.0,
                            "tokens_in_est": t_in,
                            "tokens_out_est": t_out,
                        }
                    )
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"FORMAT_ERROR: {exc}. Reply with ONLY one valid JSON object "
                                'matching {"thought": "<str>", "tool": "<tool_name>", "args": { ... }}.'
                            ),
                        }
                    )
                    if consecutive_format_errors >= self.max_consecutive_format_errors:
                        termination_reason = "format_error_limit"
                        break
                    continue
                except BackendEnvironmentError as exc:
                    b_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)
                    backend_elapsed_total += b_ms
                    env_error = str(exc)
                    termination_reason = "backend_error"
                    runner_trace.append(
                        {
                            "turn_idx": turn_idx,
                            "event_type": "backend_error",
                            "thought": "",
                            "action": None,
                            "raw_output": "",
                            "ok": False,
                            "error": env_error,
                            "state_hash_before": hash_before,
                            "state_hash_after": hash_before,
                            "backend_elapsed_ms": b_ms,
                            "tool_elapsed_ms": 0.0,
                            "tokens_in_est": prompt_tok_est,
                            "tokens_out_est": 0,
                        }
                    )
                    break
                except Exception as exc:
                    b_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)
                    backend_elapsed_total += b_ms
                    env_error = f"Unexpected backend exception: {exc}"
                    termination_reason = "backend_error"
                    runner_trace.append(
                        {
                            "turn_idx": turn_idx,
                            "event_type": "backend_error",
                            "thought": "",
                            "action": None,
                            "raw_output": "",
                            "ok": False,
                            "error": env_error,
                            "state_hash_before": hash_before,
                            "state_hash_after": hash_before,
                            "backend_elapsed_ms": b_ms,
                            "tool_elapsed_ms": 0.0,
                            "tokens_in_est": prompt_tok_est,
                            "tokens_out_est": 0,
                        }
                    )
                    break

                b_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)
                backend_elapsed_total += b_ms
                consecutive_format_errors = 0

                action_json_str = json.dumps(action, ensure_ascii=False)
                pop_usage = getattr(backend, "pop_last_usage", None)
                usage = pop_usage() if callable(pop_usage) else None
                pop_raw = getattr(backend, "pop_last_raw_text", None)
                raw_text = (pop_raw() if callable(pop_raw) else None) or action_json_str

                t_in = int(usage["prompt_tokens"]) if isinstance(usage, dict) and "prompt_tokens" in usage else prompt_tok_est
                t_out = int(usage["completion_tokens"]) if isinstance(usage, dict) and "completion_tokens" in usage else estimate_tokens(raw_text)
                tokens_in_total += t_in
                tokens_out_total += t_out

                # Execute strictly through ReschedSandboxClient
                res = client.execute(
                    tool=action["tool"],
                    args=action["args"],
                    thought=action["thought"],
                )
                sb_step = client.steps[-1]
                t_ms = float(sb_step.get("elapsed_ms") or 0.0)
                tool_elapsed_total += t_ms

                # Enrich sandbox step record without disturbing replay_trajectory contract keys
                sb_step["backend_elapsed_ms"] = b_ms
                sb_step["tokens_in_est"] = t_in
                sb_step["tokens_out_est"] = t_out

                if res.code == 4030:
                    sandbox_escape_attempts += 1
                if res.code == 5000:
                    sandbox_internal_fault = True

                runner_trace.append(
                    {
                        "turn_idx": turn_idx,
                        "event_type": "tool_call",
                        "thought": action["thought"],
                        "action": {"tool": action["tool"], "args": dict(action["args"])},
                        "ok": res.ok,
                        "code": res.code,
                        "error": res.error,
                        "state_hash_before": sb_step["state_hash_before"],
                        "state_hash_after": sb_step["state_hash_after"],
                        "backend_elapsed_ms": b_ms,
                        "tool_elapsed_ms": t_ms,
                        "tokens_in_est": t_in,
                        "tokens_out_est": t_out,
                    }
                )

                messages.append({"role": "assistant", "content": action_json_str})
                messages.append({"role": "tool", "content": _tool_feedback(res)})

                if res.is_final:
                    termination_reason = "finished"
                    break

                # Dead-loop guard: identical (tool, args) repeated with no state change
                action_sig = (action["tool"], json.dumps(action["args"], sort_keys=True, ensure_ascii=False))
                if action_sig == last_action_sig and sb_step["state_hash_before"] == sb_step["state_hash_after"]:
                    repeat_count += 1
                else:
                    last_action_sig = action_sig
                    repeat_count = 1
                if repeat_count >= self.max_repeat_actions:
                    loop_detected = True
                    termination_reason = "loop_detected"
                    break

                if budget_tokens is not None and (tokens_in_total + tokens_out_total) >= budget_tokens:
                    termination_reason = "token_budget_exceeded"
                    break

            if termination_reason is None:
                termination_reason = "max_steps_exceeded"

            # 3. Independent external verification (ONLY place private_eval is consulted, inside sandbox)
            try:
                traj = client.finalize_and_verify()
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                return self._error_episode(
                    task_id=task_id,
                    task_dir=tpath,
                    agent_id=agent_id,
                    backend_name=backend_name,
                    model_name=model_name,
                    termination_reason="material_missing",
                    t_ep0=t_ep0,
                    budget_tokens=budget_tokens,
                    material_error=f"Evaluator material missing/corrupt: {exc}",
                    is_clean_control=is_clean_control,
                    init_hash=init_hash,
                    final_hash=client.workspace.fingerprint(),
                    steps=client.steps,
                    runner_trace=runner_trace,
                    backend_elapsed_ms=backend_elapsed_total,
                    tool_elapsed_ms=tool_elapsed_total,
                    tokens_in_est=tokens_in_total,
                    tokens_out_est=tokens_out_total,
                    format_error_count=format_error_count,
                    loop_detected=loop_detected,
                    sandbox_escape_attempts=sandbox_escape_attempts,
                )
            except Exception as exc:
                return self._error_episode(
                    task_id=task_id,
                    task_dir=tpath,
                    agent_id=agent_id,
                    backend_name=backend_name,
                    model_name=model_name,
                    termination_reason="verifier_error",
                    t_ep0=t_ep0,
                    budget_tokens=budget_tokens,
                    env_error=f"External verifier failed: {exc}",
                    is_clean_control=is_clean_control,
                    init_hash=init_hash,
                    final_hash=client.workspace.fingerprint(),
                    steps=client.steps,
                    runner_trace=runner_trace,
                    backend_elapsed_ms=backend_elapsed_total,
                    tool_elapsed_ms=tool_elapsed_total,
                    tokens_in_est=tokens_in_total,
                    tokens_out_est=tokens_out_total,
                    format_error_count=format_error_count,
                    loop_detected=loop_detected,
                    sandbox_escape_attempts=sandbox_escape_attempts,
                )

            # A run that used up its steps without finish() never submitted anything, so it cannot pass. The headline is
            # downgraded; `verification` keeps the raw verifier report of the leftover workspace.
            step_limit_exceeded = termination_reason == "max_steps_exceeded"
            verifier_verdict = str(traj.get("verdict", "FAIL"))
            verifier_score = traj.get("score")
            verdict = "FAIL" if step_limit_exceeded else verifier_verdict
            verification = traj.get("verification")
            signals = _extract_verification_signals(verification, is_clean_control, str(traj.get("task_id", task_id)))
            attribution = classify_failure_attribution(
                verdict=verdict,
                termination_reason=termination_reason,
                signals=signals,
                format_error_count=format_error_count,
                loop_detected=loop_detected,
                sandbox_escape_attempts=sandbox_escape_attempts,
                sandbox_internal_fault=sandbox_internal_fault,
                env_error=env_error,
            )

            total_ms = round((time.perf_counter() - t_ep0) * 1000.0, 3)
            result = dict(traj)
            if step_limit_exceeded:
                result.update({"verdict": "FAIL", "success": False, "score": 0.0})
            result.update(
                {
                    "step_limit_exceeded": step_limit_exceeded,
                    "max_steps": int(max_steps),
                    "verifier_verdict": verifier_verdict,
                    "verifier_score": verifier_score,
                    "task_dir": str(tpath),
                    "agent_id": agent_id,
                    "backend_name": backend_name,
                    "model_name": model_name,
                    "num_turns": len(runner_trace),
                    "termination_reason": termination_reason,
                    "total_elapsed_ms": total_ms,
                    "backend_elapsed_ms": round(backend_elapsed_total, 3),
                    "tool_elapsed_ms": round(tool_elapsed_total, 3),
                    "tokens_in_est": tokens_in_total,
                    "tokens_out_est": tokens_out_total,
                    "total_tokens_est": tokens_in_total + tokens_out_total,
                    "budget_tokens": budget_tokens,
                    "format_error_count": format_error_count,
                    "loop_detected": loop_detected,
                    "sandbox_escape_attempts": sandbox_escape_attempts,
                    "frozen_prefix_violated": signals["frozen_prefix_violated"],
                    "is_clean_control": signals["is_clean_control"],
                    "clean_control_false_alarm": signals["clean_control_false_alarm"],
                    "optimality_gap_pct": signals["optimality_gap_pct"],
                    "objective_value": signals["objective_value"],
                    "optimal_objective": signals["optimal_objective"],
                    "failure_attribution": attribution,
                    "runner_trace": runner_trace,
                }
            )
            return result
        finally:
            client.close()

    def run_suite(
        self,
        task_dirs: Sequence[Union[Path, str]],
        backend: AgentBackend,
        max_steps: int = 20,
        budget_tokens: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return [
            self.run_episode(tdir, backend, max_steps=max_steps, budget_tokens=budget_tokens)
            for tdir in task_dirs
        ]


# ---------------------------------------------------------------------------
# Cross-Model Leaderboard Builder (JSON + Clean Markdown)
# ---------------------------------------------------------------------------


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _fmt_opt_gap(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val:.2f}%"


def build_leaderboard(episode_results: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """Aggregate episode results across one or more models into structured JSON and Markdown."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for ep in episode_results:
        aid = str(
            ep.get("agent_id")
            or f"{ep.get('backend_name', 'unknown')}/{ep.get('model_name', 'default')}"
        )
        grouped.setdefault(aid, []).append(ep)

    rankings: List[Dict[str, Any]] = []
    for agent_id, eps in grouped.items():
        n = len(eps)
        pass_cnt = sum(1 for e in eps if e.get("verdict") == "PASS")
        partial_cnt = sum(1 for e in eps if e.get("verdict") == "PARTIAL")
        fail_cnt = sum(1 for e in eps if e.get("verdict") not in ("PASS", "PARTIAL"))
        avg_score = round(sum(float(e.get("score") or 0.0) for e in eps) / n, 4) if n else 0.0

        gaps = [
            float(e["optimality_gap_pct"])
            for e in eps
            if isinstance(e.get("optimality_gap_pct"), (int, float))
        ]
        avg_gap = round(sum(gaps) / len(gaps), 4) if gaps else None

        avg_steps = round(sum(int(e.get("num_steps") or 0) for e in eps) / n, 2) if n else 0.0
        avg_turns = round(
            sum(int(e.get("num_turns", e.get("num_steps") or 0)) for e in eps) / n, 2
        ) if n else 0.0
        avg_elapsed_ms = round(sum(float(e.get("total_elapsed_ms") or 0.0) for e in eps) / n, 2) if n else 0.0
        avg_tokens = round(sum(int(e.get("total_tokens_est") or 0) for e in eps) / n, 1) if n else 0.0

        frozen_viol_cnt = sum(1 for e in eps if e.get("frozen_prefix_violated"))
        frozen_viol_rate = round(frozen_viol_cnt / n, 4) if n else 0.0

        clean_eps = [e for e in eps if e.get("is_clean_control")]
        clean_cnt = len(clean_eps)
        clean_fa_cnt = sum(1 for e in clean_eps if e.get("clean_control_false_alarm"))
        clean_fa_rate = round(clean_fa_cnt / clean_cnt, 4) if clean_cnt > 0 else None

        attr_counts: Dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
        sub_counts: Dict[str, int] = {}
        for e in eps:
            fa = e.get("failure_attribution") or {}
            cat = str(fa.get("category") or ("none" if e.get("verdict") == "PASS" else "agent_execution_error"))
            if cat not in attr_counts:
                attr_counts[cat] = 0
            attr_counts[cat] += 1
            sub = str(fa.get("sub_reason") or "unknown")
            sub_counts[sub] = sub_counts.get(sub, 0) + 1

        first = eps[0]
        rankings.append(
            {
                "agent_id": agent_id,
                "backend_name": str(first.get("backend_name", "unknown")),
                "model_name": str(first.get("model_name", "default")),
                "num_tasks": n,
                "pass_count": pass_cnt,
                "partial_count": partial_cnt,
                "fail_count": fail_cnt,
                "pass_rate": round(pass_cnt / n, 4) if n else 0.0,
                "partial_rate": round(partial_cnt / n, 4) if n else 0.0,
                "fail_rate": round(fail_cnt / n, 4) if n else 0.0,
                "avg_score": avg_score,
                "feasible_count": len(gaps),
                "feasible_rate": round(len(gaps) / n, 4) if n else 0.0,
                "avg_optimality_gap_pct": avg_gap,
                "avg_steps": avg_steps,
                "avg_turns": avg_turns,
                "avg_elapsed_ms": avg_elapsed_ms,
                "avg_tokens_est": avg_tokens,
                "frozen_prefix_violation_count": frozen_viol_cnt,
                "frozen_prefix_violation_rate": frozen_viol_rate,
                "clean_control_count": clean_cnt,
                "clean_control_false_alarm_count": clean_fa_cnt,
                "clean_control_false_alarm_rate": clean_fa_rate,
                "format_error_total": sum(int(e.get("format_error_count") or 0) for e in eps),
                "step_limit_exceeded_count": sum(1 for e in eps if e.get("step_limit_exceeded")),
                "loop_detected_count": sum(1 for e in eps if e.get("loop_detected")),
                "sandbox_escape_attempt_total": sum(int(e.get("sandbox_escape_attempts") or 0) for e in eps),
                "failure_attribution": attr_counts,
                "failure_subreasons": dict(sorted(sub_counts.items())),
            }
        )

    rankings.sort(
        key=lambda r: (
            -r["pass_rate"],
            -r["avg_score"],
            r["avg_optimality_gap_pct"] if r["avg_optimality_gap_pct"] is not None else float("inf"),
            r["avg_steps"],
            r["agent_id"],
        )
    )
    for rank_idx, row in enumerate(rankings, start=1):
        row["rank"] = rank_idx

    per_task: List[Dict[str, Any]] = []
    for e in episode_results:
        fa = e.get("failure_attribution") or {}
        per_task.append(
            {
                "agent_id": str(
                    e.get("agent_id")
                    or f"{e.get('backend_name', 'unknown')}/{e.get('model_name', 'default')}"
                ),
                "task_id": str(e.get("task_id", "")),
                "verdict": str(e.get("verdict", "FAIL")),
                "score": round(float(e.get("score") or 0.0), 4),
                "objective_value": e.get("objective_value"),
                "optimal_objective": e.get("optimal_objective"),
                "optimality_gap_pct": e.get("optimality_gap_pct"),
                "num_steps": int(e.get("num_steps") or 0),
                "total_elapsed_ms": e.get("total_elapsed_ms"),
                "total_tokens_est": int(e.get("total_tokens_est") or 0),
                "frozen_prefix_violated": bool(e.get("frozen_prefix_violated")),
                "is_clean_control": bool(e.get("is_clean_control")),
                "clean_control_false_alarm": bool(e.get("clean_control_false_alarm")),
                "termination_reason": str(e.get("termination_reason", "")),
                "step_limit_exceeded": bool(e.get("step_limit_exceeded")),
                "failure_category": str(fa.get("category", "none")),
                "failure_subreason": str(fa.get("sub_reason", "")),
            }
        )

    overall_attr: Dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
    for r in rankings:
        for cat, cnt in r["failure_attribution"].items():
            overall_attr[cat] = overall_attr.get(cat, 0) + cnt

    leaderboard_dict: Dict[str, Any] = {
        "benchmark": "ReschedBench",
        "num_models": len(rankings),
        "num_episodes": len(episode_results),
        "overall_failure_attribution": overall_attr,
        "rankings": rankings,
        "per_task": per_task,
    }

    # Render clean, crisp Markdown leaderboard
    md_lines: List[str] = [
        "# ReschedBench Cross-Model Evaluation Leaderboard",
        "",
        f"- **Models Evaluated**: {len(rankings)}",
        f"- **Total Episodes**: {len(episode_results)}",
        (
            "- **Failure Attribution Totals**: "
            f"`none`={overall_attr['none']}, "
            f"`material_missing`={overall_attr['material_missing']}, "
            f"`env_or_verifier_fault`={overall_attr['env_or_verifier_fault']}, "
            f"`agent_execution_error`={overall_attr['agent_execution_error']}"
        ),
        "",
        "## Model Rankings",
        "",
        "| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in rankings:
        fa = r["failure_attribution"]
        attr_cell = f"{fa['material_missing']} / {fa['env_or_verifier_fault']} / {fa['agent_execution_error']}"
        md_lines.append(
            f"| {r['rank']} | `{r['agent_id']}` | {r['num_tasks']} | "
            f"{_fmt_pct(r['pass_rate'])} ({r['pass_count']}/{r['num_tasks']}) | "
            f"{_fmt_pct(r['partial_rate'])} | "
            f"{r['avg_score']:.4f} | "
            f"{_fmt_opt_gap(r['avg_optimality_gap_pct'])} | "
            f"{r['avg_steps']:.2f} | "
            f"{_fmt_pct(r['frozen_prefix_violation_rate'])} | "
            f"{_fmt_pct(r['clean_control_false_alarm_rate'])} | "
            f"{attr_cell} |"
        )

    if per_task:
        md_lines.extend(
            [
                "",
                "## Per-Task Breakdown",
                "",
                "| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |",
                "| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |",
            ]
        )
        for t in per_task:
            obj_str = (
                f"{t['objective_value']} / {t['optimal_objective']}"
                if t["objective_value"] is not None and t["optimal_objective"] is not None
                else "N/A"
            )
            f_viol = "YES" if t["frozen_prefix_violated"] else "no"
            c_fa = (
                "YES"
                if t["clean_control_false_alarm"]
                else ("no" if t["is_clean_control"] else "-")
            )
            attr_str = (
                "none"
                if t["failure_category"] == "none"
                else f"{t['failure_category']} ({t['failure_subreason']})"
            )
            md_lines.append(
                f"| `{t['agent_id']}` | `{t['task_id']}` | **{t['verdict']}** | "
                f"{t['score']:.4f} | {obj_str} | {_fmt_opt_gap(t['optimality_gap_pct'])} | "
                f"{t['num_steps']} | {f_viol} | {c_fa} | {attr_str} |"
            )

    md_lines.append("")
    return leaderboard_dict, "\n".join(md_lines)
