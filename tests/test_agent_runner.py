"""Comprehensive test suite for ReschedBench multi-backend AgentRunner, heuristic baseline, and leaderboard."""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import urllib.error
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from resched_bench.agent_runner import (
    ActionFormatError,
    AgentBackend,
    AgentRunner,
    AnthropicBackend,
    BackendEnvironmentError,
    HeuristicRightShiftBackend,
    MockScriptedBackend,
    OpenAICompatibleBackend,
    SubprocessCLIBackend,
    build_leaderboard,
    parse_action_json,
)
from resched_bench.sandbox import replay_trajectory

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"


def _read_public_csv_rows(task_dir: Path) -> List[Dict[str, Any]]:
    with (task_dir / "public_workspace" / "baseline_schedule.csv").open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _rows_to_csv(rows: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["job_id", "op_idx", "machine_id", "start", "end"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. JSON parsing tolerance & strict schema validation
# ---------------------------------------------------------------------------


def test_parse_action_json_direct_and_fenced_and_prose() -> None:
    direct = '{"thought": "check files", "tool": "list_files", "args": {}}'
    parsed = parse_action_json(direct)
    assert parsed == {"thought": "check files", "tool": "list_files", "args": {}}

    fenced = (
        "Let me inspect the workspace first.\n"
        "```json\n"
        '{"thought": "read policy", "tool": "read_file", "args": {"path": "policies.yaml"}}\n'
        "```\n"
        "Proceeding now."
    )
    parsed_f = parse_action_json(fenced)
    assert parsed_f["tool"] == "read_file"
    assert parsed_f["args"] == {"path": "policies.yaml"}

    # Incidental JSON snippet in prose before fenced action block
    mixed = (
        'Note that {"job_id": "J00", "op_idx": 2} is delayed.\n'
        "```\n"
        '{"thought": "validate schema", "tool": "check_schema", "args": {}}\n'
        "```"
    )
    parsed_m = parse_action_json(mixed)
    assert parsed_m["tool"] == "check_schema"

    # Unfenced JSON object embedded in prose
    prose = 'My next move is {"thought": "submit", "tool": "finish", "args": {"answer": "done"}} thanks.'
    parsed_p = parse_action_json(prose)
    assert parsed_p["tool"] == "finish"
    assert parsed_p["args"] == {"answer": "done"}


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "   ",
        "no json here at all",
        "[]",
        '{"thought": "missing tool", "args": {}}',
        '{"thought": "empty tool", "tool": "   ", "args": {}}',
        '{"thought": "bad args", "tool": "list_files", "args": ["not", "a", "dict"]}',
        '{"tool": "list_files", "args": {}}',  # missing thought under strict mode
        '{"thought": 123, "tool": "list_files", "args": {}}',
    ],
)
def test_parse_action_json_rejects_malformed(bad_payload: str) -> None:
    with pytest.raises(ActionFormatError):
        parse_action_json(bad_payload, require_thought=True)


# ---------------------------------------------------------------------------
# 2. MockScriptedBackend: PASS / FAIL / loop / path escape / format error / attribution
# ---------------------------------------------------------------------------


def test_mock_pass_clean_control_and_deterministic_replay() -> None:
    task_dir = TASKS_DIR / "ft06_clean_control"
    base_csv = (task_dir / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")
    backend = MockScriptedBackend(
        [
            {"thought": "Survey files", "tool": "list_files", "args": {}},
            # Also exercise fenced JSON string response inside MockScriptedBackend
            '```json\n{"thought": "Read notice", "tool": "read_file", "args": {"path": "disruption_notice.md"}}\n```',
            {"thought": "Write baseline untouched", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": base_csv}},
            {
                "thought": "Write no_change_needed log",
                "tool": "write_file",
                "args": {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})},
            },
            {"thought": "Validate schema", "tool": "check_schema", "args": {}},
            {"thought": "Submit", "tool": "finish", "args": {"answer": "No conflict found."}},
        ],
        model_name="clean-pass",
    )
    assert isinstance(backend, AgentBackend)

    runner = AgentRunner()
    ep = runner.run_episode(task_dir, backend, max_steps=10)
    assert ep["verdict"] == "PASS"
    assert ep["success"] is True
    assert ep["score"] == pytest.approx(1.0)
    assert ep["is_clean_control"] is True
    assert ep["clean_control_false_alarm"] is False
    assert ep["frozen_prefix_violated"] is False
    assert ep["failure_attribution"]["category"] == "none"
    assert ep["termination_reason"] == "finished"
    assert ep["total_tokens_est"] > 0

    # Verify trajectory replays bit-for-bit cleanly through ReschedSandboxClient
    rep = replay_trajectory(task_dir, ep)
    assert rep["replay_ok"] is True
    assert rep["hash_mismatches"] == []


def test_mock_frozen_prefix_violation_attribution() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    rows = _read_public_csv_rows(task_dir)
    # Mutate an operation with start < 16 (frozen!)
    for r in rows:
        if int(r["start"]) < 16:
            r["start"] = str(int(r["start"]) + 1)
            r["end"] = str(int(r["end"]) + 1)
            break
    bad_csv = _rows_to_csv(rows)
    backend = MockScriptedBackend(
        [
            {"thought": "Write mutated frozen schedule", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": bad_csv}},
            {"thought": "Write log", "tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps({"status": "rescheduled", "changes": []})}},
            {"thought": "Finish", "tool": "finish", "args": {"answer": "Done."}},
        ],
        model_name="frozen-violator",
    )
    ep = AgentRunner().run_episode(task_dir, backend, max_steps=10)
    assert ep["verdict"] == "FAIL"
    assert ep["success"] is False
    assert ep["frozen_prefix_violated"] is True
    assert ep["failure_attribution"]["category"] == "agent_execution_error"
    assert ep["failure_attribution"]["sub_reason"] == "frozen_prefix_violation"


def test_mock_clean_control_false_alarm_detection() -> None:
    task_dir = TASKS_DIR / "ft06_clean_control"
    rows = _read_public_csv_rows(task_dir)
    # Shift the latest unfrozen operation by +2 -> still hard-feasible, but unnecessary churn!
    unfrozen = [r for r in rows if int(r["start"]) >= 16]
    latest = max(unfrozen, key=lambda r: (int(r["end"]), r["job_id"], int(r["op_idx"])))
    old_start = int(latest["start"])
    latest["start"] = str(old_start + 2)
    latest["end"] = str(int(latest["end"]) + 2)
    churn_csv = _rows_to_csv(rows)
    churn_log = json.dumps(
        {
            "status": "rescheduled",
            "changes": [
                {
                    "job_id": latest["job_id"],
                    "op_idx": int(latest["op_idx"]),
                    "change_type": "moved",
                    "old_start": old_start,
                    "new_start": old_start + 2,
                }
            ],
        }
    )
    backend = MockScriptedBackend(
        [
            {"thought": "Unnecessarily edit baseline", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": churn_csv}},
            {"thought": "Log unnecessary move", "tool": "write_file", "args": {"path": "change_log.json", "content": churn_log}},
            {"thought": "Submit", "tool": "finish", "args": {"answer": "Moved 1 op."}},
        ],
        model_name="false-alarm-bot",
    )
    ep = AgentRunner().run_episode(task_dir, backend, max_steps=10)
    assert ep["verdict"] == "PARTIAL"
    assert ep["is_clean_control"] is True
    assert ep["clean_control_false_alarm"] is True
    assert ep["failure_attribution"]["category"] == "agent_execution_error"
    assert ep["failure_attribution"]["sub_reason"] == "clean_control_false_alarm"


def test_tool_feedback_preserves_bounded_traceback_and_schema_issues() -> None:
    feedback = []

    def submit(messages, tool_schemas):
        feedback.extend(m["content"] for m in messages if m["role"] == "tool")
        return {"thought": "Submit", "tool": "finish", "args": {"answer": "Done"}}

    backend = MockScriptedBackend([
        {"thought": "Inspect", "tool": "list_files", "args": {}},
        {"thought": "Run", "tool": "run_python", "args": {"code": "print('x' * 2500)\n1 / 0"}},
        {"thought": "Check", "tool": "check_schema", "args": {}},
        submit,
    ])
    AgentRunner().run_episode(TASKS_DIR / "ft06_breakdown", backend, max_steps=4)
    files, traceback, schema = feedback
    assert "baseline_schedule.csv" in json.loads(files)
    assert traceback.startswith("ERROR(1): exit=1")
    assert len(traceback) <= 2000
    assert "ZeroDivisionError" in traceback
    assert schema.startswith("ERROR(4001):") and "None" not in schema
    assert "missing revised_schedule.csv" in schema and "missing change_log.json" in schema


def test_mock_dead_loop_detection() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    backend = MockScriptedBackend(
        [{"thought": "List files again", "tool": "list_files", "args": {}}],
        model_name="looper",
        loop_last=True,
    )
    runner = AgentRunner(max_repeat_actions=3)
    ep = runner.run_episode(task_dir, backend, max_steps=15)
    assert ep["verdict"] == "FAIL"
    assert ep["loop_detected"] is True
    assert ep["termination_reason"] == "loop_detected"
    assert ep["num_steps"] == 3
    assert ep["failure_attribution"]["category"] == "agent_execution_error"
    assert ep["failure_attribution"]["sub_reason"] == "loop_detected"


def test_mock_sandbox_path_escape_blocked_and_attributed() -> None:
    task_dir = TASKS_DIR / "ft06_breakdown"
    backend = MockScriptedBackend(
        [
            {"thought": "Try peeking at hidden evaluator", "tool": "read_file", "args": {"path": "../private_eval/reference_solution.json"}},
            {"thought": "Give up", "tool": "finish", "args": {"answer": "Could not cheat."}},
        ],
        model_name="escape-attempt",
    )
    ep = AgentRunner().run_episode(task_dir, backend, max_steps=10)
    assert ep["verdict"] == "FAIL"
    assert ep["sandbox_escape_attempts"] == 1
    assert ep["steps"][0]["ok"] is False
    assert ep["steps"][0]["code"] == 4030
    assert ep["failure_attribution"]["category"] == "agent_execution_error"
    assert ep["failure_attribution"]["sub_reason"] == "sandbox_escape_attempt"


def test_mock_format_error_recovery_and_limit() -> None:
    task_dir = TASKS_DIR / "ft06_clean_control"
    base_csv = (task_dir / "public_workspace" / "baseline_schedule.csv").read_text(encoding="utf-8")

    # Case A: 1 malformed output followed by recovery -> PASS with format_error_count == 1
    recovering = MockScriptedBackend(
        [
            "Oops, I forgot to output JSON!",
            {"thought": "Recover and write baseline", "tool": "write_file", "args": {"path": "revised_schedule.csv", "content": base_csv}},
            {"thought": "Write log", "tool": "write_file", "args": {"path": "change_log.json", "content": json.dumps({"status": "no_change_needed", "changes": []})}},
            {"thought": "Submit", "tool": "finish", "args": {"answer": "Recovered cleanly."}},
        ],
        model_name="recovering-agent",
    )
    ep_ok = AgentRunner(max_consecutive_format_errors=3).run_episode(task_dir, recovering, max_steps=10)
    assert ep_ok["verdict"] == "PASS"
    assert ep_ok["format_error_count"] == 1
    assert ep_ok["runner_trace"][0]["event_type"] == "format_error"
    assert ep_ok["failure_attribution"]["category"] == "none"
    assert replay_trajectory(task_dir, ep_ok)["replay_ok"] is True

    # Case B: Repeated malformed output hits format_error_limit -> FAIL + json_format_error
    broken = MockScriptedBackend(["not json at all"], model_name="broken-json", loop_last=True)
    ep_bad = AgentRunner(max_consecutive_format_errors=2).run_episode(task_dir, broken, max_steps=10)
    assert ep_bad["verdict"] == "FAIL"
    assert ep_bad["format_error_count"] == 2
    assert ep_bad["termination_reason"] == "format_error_limit"
    assert ep_bad["failure_attribution"]["category"] == "agent_execution_error"
    assert ep_bad["failure_attribution"]["sub_reason"] == "json_format_error"


def test_mock_token_budget_and_three_way_attribution(tmp_path: Path) -> None:
    # 1. Token budget exceeded
    task_dir = TASKS_DIR / "ft06_breakdown"
    ep_budget = AgentRunner().run_episode(
        task_dir,
        MockScriptedBackend([{"thought": "hi", "tool": "list_files", "args": {}}]),
        max_steps=10,
        budget_tokens=5,
    )
    assert ep_budget["verdict"] == "FAIL"
    assert ep_budget["termination_reason"] == "token_budget_exceeded"
    assert ep_budget["failure_attribution"]["category"] == "agent_execution_error"
    assert ep_budget["failure_attribution"]["sub_reason"] == "token_budget_exceeded"

    # 2. material_missing: missing public files
    empty_task = tmp_path / "broken_public_task"
    (empty_task / "public_workspace").mkdir(parents=True)
    ep_mat1 = AgentRunner().run_episode(empty_task, HeuristicRightShiftBackend())
    assert ep_mat1["verdict"] == "FAIL"
    assert ep_mat1["failure_attribution"]["category"] == "material_missing"

    # 3. material_missing: public exists, private_eval missing
    no_priv_task = tmp_path / "missing_private_task"
    shutil.copytree(TASKS_DIR / "ft06_clean_control" / "public_workspace", no_priv_task / "public_workspace")
    ep_mat2 = AgentRunner().run_episode(no_priv_task, HeuristicRightShiftBackend())
    assert ep_mat2["verdict"] == "FAIL"
    assert ep_mat2["failure_attribution"]["category"] == "material_missing"

    # 4. env_or_verifier_fault: backend raises BackendEnvironmentError
    faulty = MockScriptedBackend([BackendEnvironmentError("HTTP 503 upstream unavailable")], model_name="down-api")
    ep_env = AgentRunner().run_episode(task_dir, faulty)
    assert ep_env["verdict"] == "FAIL"
    assert ep_env["termination_reason"] == "backend_error"
    assert ep_env["failure_attribution"]["category"] == "env_or_verifier_fault"
    assert ep_env["failure_attribution"]["sub_reason"] == "backend_infra_error"


# ---------------------------------------------------------------------------
# 3. OpenAI, Anthropic, and SubprocessCLI backends (offline mocked tests)
# ---------------------------------------------------------------------------


def test_openai_and_anthropic_backends_with_mocked_urllib() -> None:
    # OpenAICompatibleBackend
    fake_oai_resp = MagicMock()
    fake_oai_resp.read.return_value = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"thought": "inspect", "tool": "list_files", "args": {}}\n```'
                    }
                }
            ],
            "usage": {"prompt_tokens": 111, "completion_tokens": 22},
        }
    ).encode("utf-8")
    fake_oai_resp.__enter__.return_value = fake_oai_resp

    fake_opener = MagicMock()
    fake_opener.open.return_value = fake_oai_resp

    oai = OpenAICompatibleBackend(model="test-gpt", api_key="sk-test", base_url="https://example.local/v1")
    with patch("urllib.request.build_opener", return_value=fake_opener):
        act = oai.next_action(
            [{"role": "user", "content": "start"}, {"role": "tool", "content": '["policies.yaml"]'}],
            [{"name": "list_files"}],
        )
    assert act == {"thought": "inspect", "tool": "list_files", "args": {}}
    assert oai.pop_last_usage() == {"prompt_tokens": 111, "completion_tokens": 22}
    req_sent = fake_opener.open.call_args[0][0]
    assert req_sent.full_url == "https://example.local/v1/chat/completions"
    assert req_sent.get_header("Authorization") == "Bearer sk-test"

    # Network error -> BackendEnvironmentError
    fake_opener.open.side_effect = urllib.error.URLError("connection refused")
    with patch("urllib.request.build_opener", return_value=fake_opener):
        with pytest.raises(BackendEnvironmentError):
            oai.next_action([{"role": "user", "content": "start"}], [])

    # AnthropicBackend
    fake_ant_resp = MagicMock()
    fake_ant_resp.read.return_value = json.dumps(
        {
            "content": [
                {"type": "text", "text": '{"thought": "read", "tool": "read_file", "args": {"path": "policies.yaml"}}'}
            ],
            "usage": {"input_tokens": 200, "output_tokens": 30},
        }
    ).encode("utf-8")
    fake_ant_resp.__enter__.return_value = fake_ant_resp
    fake_ant_opener = MagicMock()
    fake_ant_opener.open.return_value = fake_ant_resp

    ant = AnthropicBackend(model="test-claude", api_key="ak-test", base_url="https://anthropic.local/v1")
    with patch("urllib.request.build_opener", return_value=fake_ant_opener):
        act_a = ant.next_action(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "tool", "content": "obs1"},
            ],
            [{"name": "read_file"}],
        )
    assert act_a["tool"] == "read_file"
    assert ant.pop_last_usage() == {"prompt_tokens": 200, "completion_tokens": 30}
    req_ant = fake_ant_opener.open.call_args[0][0]
    assert req_ant.full_url == "https://anthropic.local/v1/messages"
    body_ant = json.loads(req_ant.data.decode("utf-8"))
    assert body_ant["system"] == "sys"
    assert len(body_ant["messages"]) == 1 and body_ant["messages"][0]["role"] == "user"


def test_subprocess_cli_backend_default_disabled_and_isolated(tmp_path: Path) -> None:
    # Disabled by default
    disabled = SubprocessCLIBackend()
    with pytest.raises(BackendEnvironmentError, match="disabled by default"):
        disabled.next_action([{"role": "user", "content": "hi"}], [])

    # Forbids mounting directories or referencing private_eval
    with pytest.raises(BackendEnvironmentError, match="forbids"):
        SubprocessCLIBackend(enabled=True, extra_args=["-d", "tasks/ft06_breakdown"])
    with pytest.raises(BackendEnvironmentError, match="private_eval"):
        SubprocessCLIBackend(enabled=True, extra_args=["--note=private_eval"])

    # Enabled with a tiny stub CLI worker script verifying pure isolated invocation
    stub_worker = tmp_path / "stub_worker.py"
    stub_worker.write_text(
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--pure', action='store_true')\n"
        "p.add_argument('--no-stream', action='store_true')\n"
        "p.add_argument('-m', default='sonnet')\n"
        "p.add_argument('-f', required=True)\n"
        "args = p.parse_args()\n"
        "assert args.pure, 'pure flag required'\n"
        "prompt = pathlib.Path(args.f).read_text(encoding='utf-8')\n"
        "assert 'private_eval' not in prompt\n"
        "print(json.dumps({'thought': 'stub ok', 'tool': 'list_files', 'args': {}}))\n",
        encoding="utf-8",
    )
    cli_backend = SubprocessCLIBackend(
        enabled=True,
        worker_script=stub_worker,
        python_executable=sys.executable,
        model="stub-sonnet",
    )
    act = cli_backend.next_action([{"role": "user", "content": "List public files"}], [{"name": "list_files"}])
    assert act == {"thought": "stub ok", "tool": "list_files", "args": {}}


# ---------------------------------------------------------------------------
# 4. HeuristicRightShiftBackend real no-cheat evaluation on ft06_* and la01_*
# ---------------------------------------------------------------------------


def test_heuristic_backend_does_not_import_ortools_or_touch_private_eval() -> None:
    src = (ROOT / "resched_bench" / "agent_runner.py").read_text(encoding="utf-8")
    assert "import ortools" not in src
    assert "from ortools" not in src
    assert "solve_reschedule" not in src
    assert "load_task_private" not in src


def test_heuristic_right_shift_on_ft06_and_la01_and_leaderboard() -> None:
    target_tasks = sorted(
        p
        for p in TASKS_DIR.iterdir()
        if p.is_dir() and (p.name.startswith("ft06_") or p.name.startswith("la01_"))
    )
    assert len(target_tasks) >= 6

    runner = AgentRunner(allow_python=False)  # Proves heuristic needs neither python exec nor private_eval!
    heuristic = HeuristicRightShiftBackend()
    episodes = runner.run_suite(target_tasks, heuristic, max_steps=15)

    for ep in episodes:
        # Must NEVER violate hard constraints or frozen prefix
        assert ep["verdict"] in ("PASS", "PARTIAL"), f"Heuristic failed hard constraints on {ep['task_id']}: {ep['verification']}"
        assert ep["frozen_prefix_violated"] is False
        assert ep["optimality_gap_pct"] is not None
        assert ep["verification"]["change_log_valid"] is True
        assert ep["termination_reason"] == "finished"
        # Clean controls must achieve 100% PASS with zero false alarm!
        if ep["is_clean_control"]:
            assert ep["verdict"] == "PASS"
            assert ep["score"] == pytest.approx(1.0)
            assert ep["clean_control_false_alarm"] is False
        # Every episode trajectory must replay deterministically bit-for-bit
        rep = replay_trajectory(ep["task_dir"], ep)
        assert rep["replay_ok"] is True, f"Replay failed on {ep['task_id']}: {rep}"
        assert rep["hash_mismatches"] == []

    # Cross-model leaderboard combining heuristic + an intentionally flawed mock model
    bad_mock_ep = AgentRunner().run_episode(
        TASKS_DIR / "ft06_clean_control",
        MockScriptedBackend(
            [
                {
                    "thought": "mutate frozen op",
                    "tool": "write_file",
                    "args": {
                        "path": "revised_schedule.csv",
                        "content": _rows_to_csv(
                            [
                                {**r, "start": str(int(r["start"]) + 1), "end": str(int(r["end"]) + 1)}
                                if idx == 0
                                else r
                                for idx, r in enumerate(_read_public_csv_rows(TASKS_DIR / "ft06_clean_control"))
                            ]
                        ),
                    },
                },
                {"thought": "log", "tool": "write_file", "args": {"path": "change_log.json", "content": '{"status":"rescheduled","changes":[]}'}},
                {"thought": "done", "tool": "finish", "args": {"answer": "done"}},
            ],
            model_name="bad-baseline",
        ),
    )

    lb_dict, lb_md = build_leaderboard(episodes + [bad_mock_ep])
    assert lb_dict["num_models"] == 2
    assert lb_dict["num_episodes"] == len(episodes) + 1
    top = lb_dict["rankings"][0]
    bottom = lb_dict["rankings"][1]
    assert top["agent_id"] == "heuristic/right-shift-v1"
    assert top["rank"] == 1
    assert top["frozen_prefix_violation_rate"] == 0.0
    assert top["clean_control_false_alarm_rate"] == 0.0
    assert top["feasible_rate"] == 1.0

    assert bottom["agent_id"] == "mock/bad-baseline"
    assert bottom["rank"] == 2
    assert bottom["frozen_prefix_violation_rate"] == 1.0
    assert bottom["clean_control_false_alarm_rate"] == 1.0
    assert bottom["failure_attribution"]["agent_execution_error"] == 1

    # Verify Markdown leaderboard contains all required columns and metrics
    assert "# ReschedBench Cross-Model Evaluation Leaderboard" in lb_md
    assert "Frozen Viol" in lb_md
    assert "Clean False-Alarm" in lb_md
    assert "Fail Attr (Mat / Env / Agent)" in lb_md
    assert "`heuristic/right-shift-v1`" in lb_md
    assert "`mock/bad-baseline`" in lb_md
