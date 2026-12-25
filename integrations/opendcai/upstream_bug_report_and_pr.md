# Upstream Bug Report & PR Proposal for `OpenDCAI/DataFlow-Agent`

- **Target Repository**: `https://github.com/OpenDCAI/DataFlow-Agent`
- **Verified Commit (`HEAD`)**: `137ded4fd3dae5eed50fa54b64991c13c677b3e3` (`docs: add team roadmap / TODO for adoption as a shared agentic-data framework`)
- **Patch Artifact**: [`dataflow_agent_fix.patch`](./dataflow_agent_fix.patch)
- **Verification**: `git apply --check` clean against `137ded4`; `python -m py_compile` clean across all 5 modified files; `pytest test/test_agentic_explore.py` **52/52 passed** (46 existing offline tests + 6 new regression tests).

---

## 1. Verified Source-Code Root-Cause Analysis

### Bug 1 (Critical): Cross-Branch Workspace Pollution During Tree Exploration on Stateful Sandboxes

- **Affected Files & Exact Lines (at `137ded4`)**:
  - `dataflow_agent/sandbox/base.py:89-171` (`SandboxClientABC`) — defines `stateful: bool = False` (L109), `create_session` (L134), and `destroy_session` (L144), but provides **no snapshot/rollback/discard lifecycle interface**.
  - `dataflow_agent/sandbox/coding_client.py:53-309` (`CodingSandboxClient`) — sets `stateful: bool = True` (L86), creates one mutable workspace directory `root/<worker_id>/` per worker in `create_session` (L166-177), and removes it in `destroy_session` (L179-185), with **no snapshot/restore support**.
  - `dataflow_agent/generate/agent_explore_tree_generator.py:334-346` (`AgentExploreTreeGenerator.run._one`) — allocates a **single** `worker_id` (L335) and a **single** session via `self.sandbox.create_session(self.domain, worker_id=worker_id)` (L339) for the entire exploration tree of a task.
  - `dataflow_agent/generate/agent_explore_tree_generator.py:175-263` (`AgentExploreTreeGenerator._build_tree`) — inside recursive `expand(history, depth)`, the sibling loop `for act in distinct:` (L204-258) executes every sibling action against the **same `worker_id`** (`self.sandbox.execute(tool, args, worker_id=worker_id)` at L234) and recurses into `expand(child_history, depth + 1)` (L253) with **zero snapshot before branch execution and zero rollback between siblings**.
- **Failure Mechanism**:
  When `AgentExploreTreeGenerator` runs over a stateful sandbox such as `CodingSandboxClient` (or any filesystem/workspace sandbox), sibling branch `A` mutates files or creates new files inside `root/<worker_id>/` during DFS expansion. When DFS backtracks to the parent node to expand sibling branch `B`, branch `B`'s LLM prompt contains only the parent `history`, **not** branch `A`'s actions, yet branch `B` executes against the **already-mutated workspace left behind by branch `A`**.
- **Concrete Impact**:
  1. Sibling branches silently observe each other's file writes, test artifacts, or deleted files, invalidating tree independence.
  2. Flattened trajectories from branches `B, C, ...` are **non-replayable** in a clean sandbox (replaying branch `B`'s tool calls from a clean workspace produces completely different observations and test outcomes).
  3. Blocks sibling preference-pair / DPO data export listed in `docs/ROADMAP_zh.md` (Section 3, `"偏好数据导出"`), which assumes sibling branches diverge from an identical pre-branch state.

---

### Bug 2 (Critical): Premature Unverified `finish` Sets `success=True` Before Teardown (Reward-Hacking & Verifier Blindspot)

- **Affected Files & Exact Lines (at `137ded4`)**:
  - `dataflow_agent/generate/agent_explore_generator.py:275-283` (`AgentExploreGenerator._run_episode`):
    ```python
    if tool == _FINISH_TOOL:
        final_answer = args.get("answer")
        success = True
        steps.append({
            "thought": thought,
            "action": {"tool": tool, "args": args},
            "observation": {"answer": final_answer},
        })
        break
    ```
  - `dataflow_agent/generate/agent_explore_tree_generator.py:211-220` (`AgentExploreTreeGenerator._build_tree`):
    ```python
    if tool == _FINISH_TOOL:
        node["children"].append({
            "action": {"tool": tool, "args": args},
            "thought": thought,
            "observation": {"answer": args.get("answer")},
            "terminal": "finish",
            "success": True,
            "children": [],
        })
        continue
    ```
  - `dataflow_agent/generate/agent_explore_generator.py:323-325` and `dataflow_agent/generate/agent_explore_tree_generator.py:344-346`: both `finally` blocks immediately call `self.sandbox.destroy_session(self.domain, worker_id=worker_id)` (which runs `shutil.rmtree(ws)` in `CodingSandboxClient.destroy_session`, L184) **before** returning the trajectory to the caller.
  - `dataflow_agent/filter/trajectory_filter.py:104-105` (`TrajectoryFilter._reject_reason`): gates rows strictly on `traj.get("success")`.
- **Failure Mechanism**:
  1. Calling `{"tool": "finish", "args": {"answer": "done"}}` short-circuits the exploration loop without invoking `sandbox.execute("finish", ...)` or any artifact/state verifier, unconditionally stamping `success = True`.
  2. In `CodingSandboxClient`, an agent can call `finish` on Step 1 without editing any file or running `run_tests`, receive `success = True`, and pass `TrajectoryFilter(require_success=True)` unmodified.
  3. Because `destroy_session` deletes the workspace inside `finally` before `_run_episode` / `_one` returns, downstream callers cannot inspect final workspace artifacts after `run()` completes. This directly blocks verifiable reward integration listed in `docs/ROADMAP_zh.md` (Section 2, `"可验证 reward 扩展"`).

---

### Bug 3 (High): `ToolResult(ok=False, is_final=True)` Incorrectly Marks `success=True` (and Drops `final_answer`)

- **Affected Files & Exact Lines (at `137ded4`)**:
  - `dataflow_agent/generate/agent_explore_generator.py:320-322`:
    ```python
    if result.is_final:
        success = True
        break
    ```
  - `dataflow_agent/generate/agent_explore_tree_generator.py:250-252`:
    ```python
    if result.is_final:
        child["terminal"] = "is_final"
        child["success"] = True
        child["children"] = []
    ```
- **Failure Mechanism**:
  Neither generator checks `result.ok` when `result.is_final` is `True`. A backend returning `ToolResult(ok=False, error="fatal crash", is_final=True)` is misclassified as `success=True`. Furthermore, in `AgentExploreGenerator`, `final_answer` remains `None` when a backend signals completion via `result.is_final=True` with `observation={"answer": ...}`, causing `TrajectoryFilter(require_nonempty_answer=True)` to reject legitimate terminal tool completions.

---

### Bug 4 (Medium): String-Unaware Brace Scanning in `_extract_json` Breaks `write_file` Payloads Containing Braces

- **Affected File & Exact Lines (at `137ded4`)**:
  - `dataflow_agent/generate/agent_explore_generator.py:152-179` (`AgentExploreGenerator._extract_json`), specifically L158 (`re.search(r"```(?:json)?\s*(\{.*?\})\s*```", ...)`) and L165-173 (`depth += 1` / `depth -= 1`).
- **Failure Mechanism**:
  The character-by-character `{`/`}` counter does not track JSON string literals or escapes. Whenever a coding/workspace agent invokes `write_file` with code or text containing an unbalanced brace inside a string literal (e.g., `{"tool": "write_file", "args": {"path": "a.py", "content": "x = '}'"}}`), `depth` prematurely hits `0` before the closing `}` of the outer action object, `json.loads` fails, and the valid tool call is recorded as `parse_error=True`.
- **Minor Secondary Issue**:
  `AgentExploreTreeGenerator.run` (`agent_explore_tree_generator.py:327-329`) mutates `self.system_prompt` in-place rather than binding a local variable as `AgentExploreGenerator.run` does (L345-347), risking stale `{tool_catalog}` interpolation if an operator instance is reused across sandboxes/domains.

---

## 2. Design of the Minimal, Backward-Compatible Fix (`dataflow_agent_fix.patch`)

All changes preserve 100% backward compatibility with existing `SandboxClientABC` subclasses, `AgentExploreGenerator`, `AgentExploreTreeGenerator`, and all 46 existing offline tests:

1. **`dataflow_agent/sandbox/base.py` (`SandboxClientABC`)**:
   - Adds optional default methods: `snapshot(...) -> Optional[str]` (returns `None`), `restore(...) -> None`, `discard_snapshot(...) -> None`, and `verify(...) -> Optional[Dict[str, Any]]` (returns `None`). Stateless and legacy subclasses require zero edits.
2. **`dataflow_agent/sandbox/coding_client.py` (`CodingSandboxClient`)**:
   - Implements thread-safe filesystem workspace `snapshot`, `restore`, `discard_snapshot`, plus read-only `get_workspace(worker_id)`.
   - Cleans up per-worker snapshots automatically in `destroy_session` and `close`.
3. **`dataflow_agent/generate/agent_explore_generator.py` (`AgentExploreGenerator`)**:
   - Adds optional `verifier: Optional[Callable[..., Any]] = None` and `require_verification: bool = False` constructor arguments.
   - Evaluates `_verify_terminal(...)` on `finish` and `result.is_final` **while the workspace session is still live (before `destroy_session`)**, checking: (i) `tool_ok`, (ii) `self.verifier(...)`, (iii) `self.sandbox.verify(...)`, (iv) `require_verification` fail-closed guard, (v) legacy default (`success=True`).
   - Attaches structured `"verification"` dict to trajectories whenever verification runs; extracts `final_answer` from `result.observation["answer"]` on `result.is_final`.
   - Replaces the naive brace counter in `_extract_json` with `json.JSONDecoder().raw_decode`.
4. **`dataflow_agent/generate/agent_explore_tree_generator.py` (`AgentExploreTreeGenerator`)**:
   - Captures a parent snapshot before expanding executable children on stateful sandboxes, restores the snapshot in `finally` after **each** sibling subtree finishes, and discards the snapshot in the outer `finally` block. Emits a one-time warning (without crashing) if a stateful sandbox does not implement `snapshot()`.
   - Forwards `verifier` and `require_verification` to `self._lin`, verifying each terminal branch (`finish` or `is_final`) against its exact live branch workspace **before** rollback, and propagates `"verification"` + `final_answer` through `_flatten_paths`.
   - Keeps `system_prompt` local in `run()` instead of mutating `self.system_prompt`.
5. **`test/test_agentic_explore.py`**:
   - Adds 6 offline regression tests covering brace-in-string JSON parsing, `CodingSandboxClient` snapshot/restore isolation, sibling-branch isolation in `AgentExploreTreeGenerator`, live pre-teardown verification + `require_verification=True` anti-reward-hacking, independent per-branch verification in trees, and `ToolResult(ok=False, is_final=True)`.

---

## 3. Ready-to-Submit GitHub PR Description

> **Title**: `fix(explore,sandbox): isolate stateful tree branches via snapshot/restore and gate terminal success on live verification`
>
> ### Summary
> Fixes four concrete bugs in the exploration operators and sandbox contract (observed at `137ded4`) that affect stateful workspace/coding trajectory synthesis and verifiable reward pipelines:
>
> 1. **Cross-branch workspace pollution in `AgentExploreTreeGenerator`**: Previously, `_one()` created one stateful session per task (`agent_explore_tree_generator.py:335-342`) and `_build_tree()` expanded all sibling actions sequentially against the same mutable `worker_id` without rollback (`L204-258`). On `CodingSandboxClient`, sibling branch `B` silently saw files written by sibling branch `A`, breaking branch independence, replayability, and sibling DPO pair construction.
>    - **Fix**: Add optional `snapshot` / `restore` / `discard_snapshot` hooks to `SandboxClientABC`, implement filesystem snapshots in `CodingSandboxClient`, and bracket each sibling subtree in `AgentExploreTreeGenerator._build_tree` with snapshot/restore/discard.
> 2. **Premature unverified `finish` setting `success=True` before teardown**: Calling `finish` immediately stamped `success=True` (`agent_explore_generator.py:275-283`, `agent_explore_tree_generator.py:211-220`) and destroyed the workspace in `finally`, letting an agent claim success on step 1 without modifying any artifact and preventing external post-episode workspace checks.
>    - **Fix**: Add optional `SandboxClientABC.verify(...)`, `verifier` callback, and `require_verification=False` flag on both linear and tree generators, invoked **before** `destroy_session` / branch rollback. Backward-compatible by default (`require_verification=False` preserves existing behavior when no verifier is configured).
> 3. **`ToolResult(ok=False, is_final=True)` marked `success=True`**: Both generators set `success=True` whenever `result.is_final` was truthy without checking `result.ok` (`agent_explore_generator.py:320-322`, `agent_explore_tree_generator.py:250-252`).
>    - **Fix**: Gate `is_final` on `result.ok` inside `_verify_terminal` and populate `final_answer` from `result.observation["answer"]` when present.
> 4. **String-unaware brace scanner in `_extract_json` + in-place `self.system_prompt` mutation**: Replaced naive `{`/`}` depth counting (`agent_explore_generator.py:165-173`) with `json.JSONDecoder().raw_decode` so `write_file` payloads containing braces parse cleanly; avoided mutating `self.system_prompt` in `AgentExploreTreeGenerator.run()` (`L327-329`).
>
> ### Backward Compatibility
> - Zero breaking API changes: all new methods on `SandboxClientABC` have safe no-op / `None` defaults, and all new operator kwargs (`verifier=None`, `require_verification=False`) preserve existing defaults.
> - Stateful sandboxes that do not override `snapshot()` continue running with a single warning per tree.
>
> ### Test Plan
> - Ran `pytest test/test_agentic_explore.py -v`: **52 passed** (all 46 existing tests + 6 new offline regression tests covering snapshot/restore, stateful tree branch isolation, live pre-teardown verification, `require_verification=True`, per-branch tree verification, `ok=False & is_final=True`, and braces inside JSON strings).
