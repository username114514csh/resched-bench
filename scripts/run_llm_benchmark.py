"""CLI benchmark runner for ReschedBench multi-backend evaluation and leaderboard generation.

Usage examples:
    python scripts/run_llm_benchmark.py --backend heuristic --tasks-root tasks --out-dir demo_outputs
    python scripts/run_llm_benchmark.py --backend mock --tasks-root tasks --out-dir demo_outputs
    python scripts/run_llm_benchmark.py --backend openai --model gpt-4o-mini --tasks-root tasks --out-dir demo_outputs
    python scripts/run_llm_benchmark.py --backend anthropic --model claude-sonnet-4-20250514 --tasks-root tasks --out-dir demo_outputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from resched_bench.agent_runner import (
    AgentBackend,
    AgentRunner,
    AnthropicBackend,
    HeuristicRightShiftBackend,
    MockScriptedBackend,
    OpenAICompatibleBackend,
    SubprocessCLIBackend,
    build_leaderboard,
)


def _discover_tasks(tasks_root: Path, selected: Optional[List[str]] = None) -> List[Path]:
    if not tasks_root.is_dir():
        raise FileNotFoundError(f"Tasks root directory does not exist: {tasks_root}")
    candidates = sorted(
        p for p in tasks_root.iterdir() if p.is_dir() and (p / "public_workspace").is_dir()
    )
    if selected:
        wanted = set(selected)
        candidates = [p for p in candidates if p.name in wanted]
    return candidates


def _make_smoke_mock_backend(model_name: str = "untouched-baseline-smoke") -> MockScriptedBackend:
    """Deterministic zero-cheat smoke mock that copies baseline_schedule.csv unchanged.

    Naturally achieves PASS on clean-control tasks and FAIL on disrupted tasks,
    useful for end-to-end pipeline verification without API calls.
    """
    state: Dict[str, Any] = {"step": 0, "baseline": ""}

    def _step(messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Reset local state on a new episode (messages only has system + user)
        if len(messages) <= 2:
            state["step"] = 0
            state["baseline"] = ""
        elif messages[-1].get("role") == "tool" and state["step"] == 2:
            state["baseline"] = str(messages[-1].get("content", ""))

        s = state["step"]
        state["step"] += 1
        if s == 0:
            return {"thought": "Inspect workspace files.", "tool": "list_files", "args": {}}
        if s == 1:
            return {"thought": "Read baseline_schedule.csv.", "tool": "read_file", "args": {"path": "baseline_schedule.csv"}}
        if s == 2:
            return {
                "thought": "Write baseline schedule unchanged as smoke-test deliverable.",
                "tool": "write_file",
                "args": {"path": "revised_schedule.csv", "content": state["baseline"]},
            }
        if s == 3:
            return {
                "thought": "Write no_change_needed change_log.json.",
                "tool": "write_file",
                "args": {
                    "path": "change_log.json",
                    "content": json.dumps({"status": "no_change_needed", "changes": []}, indent=2) + "\n",
                },
            }
        if s == 4:
            return {"thought": "Check schema validity.", "tool": "check_schema", "args": {}}
        return {"thought": "Submit smoke-test deliverables.", "tool": "finish", "args": {"answer": "Submitted baseline."}}

    return MockScriptedBackend([_step], model_name=model_name, loop_last=True)


def _build_backend(args: argparse.Namespace) -> AgentBackend:
    if args.backend == "heuristic":
        return HeuristicRightShiftBackend(model_name=args.model or "right-shift-v1")
    if args.backend == "mock":
        return _make_smoke_mock_backend(model_name=args.model or "untouched-baseline-smoke")
    if args.backend == "openai":
        return OpenAICompatibleBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            timeout_s=args.timeout_s,
            proxy_url=args.proxy,
        )
    if args.backend == "anthropic":
        return AnthropicBackend(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            timeout_s=args.timeout_s,
            proxy_url=args.proxy,
        )
    if args.backend == "subprocess":
        return SubprocessCLIBackend(
            enabled=args.enable_subprocess,
            worker_script=args.worker_script,
            model=args.model or "sonnet",
            effort=args.effort,
            timeout_s=args.timeout_s,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ReschedBench multi-backend evaluation and generate cross-model leaderboards."
    )
    parser.add_argument(
        "--backend",
        choices=["heuristic", "mock", "openai", "anthropic", "subprocess"],
        default="heuristic",
        help="Agent backend to evaluate (default: heuristic).",
    )
    parser.add_argument(
        "--tasks-root",
        default="tasks",
        help="Directory containing ReschedBench task packs (default: tasks).",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task directory names to evaluate.",
    )
    parser.add_argument(
        "--out-dir",
        default="demo_outputs",
        help="Directory where leaderboard JSON/Markdown artifacts are written (default: demo_outputs).",
    )
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum turns per episode.")
    parser.add_argument("--budget-tokens", type=int, default=None, help="Optional per-episode token cap.")
    parser.add_argument("--model", default=None, help="Override model label / API model name.")
    parser.add_argument("--base-url", default=None, help="Optional custom OpenAI/Anthropic base URL.")
    parser.add_argument("--api-key", default=None, help="Optional API key (defaults to env vars).")
    parser.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS proxy URL.")
    parser.add_argument("--timeout-s", type=float, default=60.0, help="Backend request timeout in seconds.")
    parser.add_argument("--no-python", action="store_true", help="Disable run_python tool inside sandbox.")
    parser.add_argument(
        "--enable-subprocess",
        action="store_true",
        help="Explicitly opt in to SubprocessCLIBackend (disabled by default).",
    )
    parser.add_argument("--worker-script", default=None, help="Optional custom CLI worker script path.")
    parser.add_argument("--effort", default=None, help="Optional reasoning effort flag for CLI worker.")
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional output tag inserted into filename (e.g. --tag v03 -> benchmark_<backend>_v03_leaderboard.{json,md}).",
    )
    parser.add_argument(
        "--save-trajectories",
        action="store_true",
        help="Also write full episode trajectories JSON for replay / SFT / DPO export.",
    )

    args = parser.parse_args(argv)
    tasks_root = Path(args.tasks_root)
    if not tasks_root.is_absolute():
        tasks_root = (ROOT / tasks_root).resolve() if not tasks_root.exists() else tasks_root.resolve()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    task_dirs = _discover_tasks(tasks_root, args.tasks)
    if not task_dirs:
        print(f"No valid task packs found under {tasks_root}", file=sys.stderr)
        return 2

    backend = _build_backend(args)
    runner = AgentRunner(allow_python=not args.no_python)
    episodes = runner.run_suite(
        task_dirs,
        backend,
        max_steps=args.max_steps,
        budget_tokens=args.budget_tokens,
    )
    lb_dict, lb_md = build_leaderboard(episodes)

    tag_part = f"_{args.tag.strip()}" if args.tag and args.tag.strip() else ""
    stem = f"benchmark_{args.backend}{tag_part}_leaderboard"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(lb_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(lb_md, encoding="utf-8")

    traj_path: Optional[Path] = None
    if args.save_trajectories:
        traj_path = out_dir / f"benchmark_{args.backend}{tag_part}_trajectories.json"
        traj_path.write_text(json.dumps(episodes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(lb_md)
    print(f"Wrote JSON leaderboard: {json_path}")
    print(f"Wrote Markdown leaderboard: {md_path}")
    if traj_path is not None:
        print(f"Wrote trajectories: {traj_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
