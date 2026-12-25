# Upstream PR Ready — `OpenDCAI/DataFlow-Agent`

> **Target**: `OpenDCAI/DataFlow-Agent` (`main` @ `137ded4fd3dae5eed50fa54b64991c13c677b3e3`)
> **Patch File**: `integrations/opendcai/dataflow_agent_fix.patch` (5 files, `+648` / `-102`, net `+546` lines)
> **Suggested PR Title**: `fix(explore,sandbox): isolate stateful tree branches via snapshot/restore and gate terminal success on live verification`

---

<!-- Paste everything below this line directly into the GitHub PR description box -->

## Summary

This PR fixes four verified bugs in `AgentExploreGenerator`, `AgentExploreTreeGenerator`, and the `SandboxClientABC` / `CodingSandboxClient` contract (reproduced against `OpenDCAI/DataFlow-Agent@137ded4`) that affect stateful workspace/coding trajectory generation, verifiable reward integration, and sibling preference-pair (DPO) export:

1. **Cross-branch workspace pollution in `AgentExploreTreeGenerator` (Critical)**
   - **Root cause**: `AgentExploreTreeGenerator.run._one` (`dataflow_agent/generate/agent_explore_tree_generator.py:334-346`) allocates one `worker_id` and one stateful session per task, and `_build_tree` (`L175-263`) expands all sibling branches sequentially against the same mutable workspace with zero rollback between siblings. On `CodingSandboxClient`, sibling branch `B` observes files mutated or created by sibling branch `A`, breaking tree independence, trajectory replayability, and sibling DPO pair construction.
   - **Fix**: Add optional `snapshot()`, `restore()`, and `discard_snapshot()` hooks to `SandboxClientABC` (no-op / `None` defaults), implement thread-safe filesystem workspace snapshots + cleanup (`destroy_session`, `close`, plus `get_workspace`) in `CodingSandboxClient`, and bracket sibling expansion in `AgentExploreTreeGenerator._build_tree` with snapshot/restore/discard (emitting a one-time warning if a stateful sandbox does not implement `snapshot()`).

2. **Premature unverified `finish` unconditionally marking `success=True` before teardown (Critical)**
   - **Root cause**: Calling `{"tool": "finish", ...}` immediately set `success = True` (`agent_explore_generator.py:275-283`, `agent_explore_tree_generator.py:211-220`) and deleted the workspace in `finally: destroy_session(...)` before returning. An agent could call `finish` on turn 1 without modifying any file or running tests and still pass `TrajectoryFilter(require_success=True)`, while external callers could not inspect post-episode artifacts after teardown.
   - **Fix**: Add optional `SandboxClientABC.verify(...)` plus `verifier` callback and `require_verification: bool = False` parameters on both `AgentExploreGenerator` and `AgentExploreTreeGenerator`. Terminal outcomes are evaluated via `_verify_terminal(...)` **while the workspace/branch state is still live** (before `destroy_session` or branch rollback), recording a structured `"verification"` payload on the trajectory/path.

3. **`ToolResult(ok=False, is_final=True)` misclassified as `success=True` and missing `final_answer` (High)**
   - **Root cause**: Neither generator checked `result.ok` when handling `result.is_final` (`agent_explore_generator.py:320-322`, `agent_explore_tree_generator.py:250-252`), marking fatal terminal tool errors as `success=True`. In addition, `AgentExploreGenerator` left `final_answer=None` when a terminal tool returned `observation={"answer": ...}`.
   - **Fix**: Gate `is_final` through `_verify_terminal(..., tool_ok=result.ok)` so failed terminal tools return `success=False` (`reason="terminal_tool_failed"`), and extract `final_answer` from `result.observation["answer"]` when present (preserving `final_answer` in tree path flattening even on failed verification).

4. **String-unaware brace scanner in `_extract_json` + in-place `self.system_prompt` mutation (Medium)**
   - **Root cause**: `AgentExploreGenerator._extract_json` (`agent_explore_generator.py:152-179`) counted raw `{` / `}` characters without tracking JSON string literals, causing valid `write_file` payloads containing unbalanced braces (e.g., `"content": "x = '}'"` ) to truncate prematurely and fail as `parse_error=True`. Separately, `AgentExploreTreeGenerator.run` (`agent_explore_tree_generator.py:327-329`) mutated `self.system_prompt` in-place rather than keeping a local formatted prompt like `AgentExploreGenerator.run`.
   - **Fix**: Replace naive brace depth counting with `json.JSONDecoder().raw_decode` across fenced blocks and bare text, and pass a local `system_prompt` through `_build_tree` / `_sample_actions` without mutating `self.system_prompt`.

---

## Minimal Diff Summary

| File | Diff | Key Changes |
| --- | --- | --- |
| `dataflow_agent/sandbox/base.py` | `+53 / -0` | Optional `snapshot`, `restore`, `discard_snapshot`, `verify` hooks on `SandboxClientABC` (safe `None` / no-op defaults) |
| `dataflow_agent/sandbox/coding_client.py` | `+84 / -6` | Thread-safe workspace `snapshot` / `restore` / `discard_snapshot` / `get_workspace` and automatic snapshot cleanup in `destroy_session` & `close` |
| `dataflow_agent/generate/agent_explore_generator.py` | `+142 / -27` | `json.JSONDecoder().raw_decode` JSON extraction, `_normalize_verdict`, live pre-teardown `_verify_terminal`, `tool_ok` check and `final_answer` extraction on `is_final` |
| `dataflow_agent/generate/agent_explore_tree_generator.py` | `+158 / -69` | Stateful sibling snapshot/restore/discard lifecycle, per-branch live verification before rollback, local `system_prompt` binding, `verification` propagation in `_flatten_paths` |
| `test/test_agentic_explore.py` | `+211 / -0` | 6 offline regression tests covering all four bug classes |
| **Total** | **`+648 / -102`** | **5 files changed, API-compatible with intentional semantic bug fixes** |

---

## Backward Compatibility

- **API-compatible with intentional semantic bug fixes**: All new methods on `SandboxClientABC` default to `None` / no-op, so stateless and existing third-party sandboxes require zero changes; JSON extraction, branch rollback, and `tool_ok` checks intentionally fix silent false-success bugs.
- **Legacy `finish` semantics preserved by default**: `verifier=None` and `require_verification=False` keep existing unverified `finish -> success=True` behavior unless opted in.
- **Graceful degradation**: Stateful sandboxes that do not override `snapshot()` continue executing with a single warning per tree.

---

## Verification Evidence

Verified cleanly against `OpenDCAI/DataFlow-Agent@137ded4fd3dae5eed50fa54b64991c13c677b3e3`:

```bash
git apply --check dataflow_agent_fix.patch
python -m py_compile \
  dataflow_agent/sandbox/base.py \
  dataflow_agent/sandbox/coding_client.py \
  dataflow_agent/generate/agent_explore_generator.py \
  dataflow_agent/generate/agent_explore_tree_generator.py \
  test/test_agentic_explore.py
pytest test/test_agentic_explore.py -v
```

- `git apply --check`: **clean** (zero conflicts, zero fuzz against `137ded4`)
- `python -m py_compile`: **clean** across all 5 modified files
- `pytest test/test_agentic_explore.py -v`: **52/52 passed** (46 existing offline tests + 6 new regression tests):
  - `test_extract_json_handles_braces_in_strings`
  - `test_coding_sandbox_snapshot_restore_isolation`
  - `test_tree_generator_isolates_sibling_branches_on_stateful_sandbox`
  - `test_finish_verified_before_session_teardown`
  - `test_tree_generator_verifies_each_branch_independently`
  - `test_is_final_on_failed_tool_does_not_mark_success`
