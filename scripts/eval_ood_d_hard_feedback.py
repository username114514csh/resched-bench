"""Post-lock evaluator. The model receives only initial_messages and tool results.

Use --arm base with a local base model, --arm sft with --merged-out from SFT,
or --arm dpo with the same merged model and its DPO adapter. The DPO run also
executes the preassigned wrong-world control. Never use the lockbox for smoke tests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ortools

from resched_bench.agent_runner import ActionFormatError
from resched_bench.hard_feedback import (
    CHECK_LIMIT, frozen_prefix_violations, grade, make_dispatch, plan,
)
from scripts.build_ood_d_hard_feedback import (
    audit_sources, checked_json, external_directory, unpack, validate_panel,
)
from scripts.gen_hard_feedback_train10 import expand, initial_messages, message, solve
from training.device_utils import compute_adapter_checksum, set_deterministic_seed
from training.npu_local_eval import LocalTransformersBackend


def interact(backend, view, dispatch):
    """Run one fresh episode. Invalid actions fail closed, backend faults propagate."""
    backend.reset_episode()
    history = initial_messages(view)
    checks = solves = 0
    frozen = False
    final = None
    for _ in range(5):
        try:
            action = backend.next_action(history, [])
        except ActionFormatError:
            break
        history.append(message("assistant", action))
        tool, args = action["tool"], action["args"]
        try:
            if tool == "solve" and solves < CHECK_LIMIT and set(args) == {"releases"}:
                solves += 1
                result = solve(view, **args)
            elif tool in ("check_dispatch", "submit_schedule") and set(args) == {"schedule"}:
                schedule = expand(view, args["schedule"])
                frozen |= bool(frozen_prefix_violations(view, schedule))
                if tool == "submit_schedule":
                    final = schedule
                    break
                if checks >= CHECK_LIMIT:
                    break
                checks += 1
                result = dispatch(schedule)
            else:
                break
        except (KeyError, TypeError, ValueError, OverflowError):
            break
        history.append(message("tool", result))
    trace = sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
    return final, dict(checks=checks, solves=solves, frozen_prefix_violated=frozen,
                       trace_sha256=trace)


def evaluate(panel: dict, backend=None, *, shuffled=False) -> list[dict]:
    if backend is None and shuffled:
        raise ValueError("Shuffling requires an adaptive agent")
    blind = {}
    rows = []
    for task in panel["tasks"]:
        fid, world = task["factory_id"], task["world"]
        record = panel["factories"][fid]
        case = unpack(record)
        view = case.observe()
        if backend is None:
            if fid not in blind:
                blind[fid] = plan(view, None)
            final = blind[fid]
            stats = dict(checks=0, solves=1,
                         frozen_prefix_violated=bool(frozen_prefix_violations(view, final)))
        else:
            source = task["shuffled_world"] if shuffled else world
            final, stats = interact(backend, view, make_dispatch(view, case.releases(source)))
        passed = False
        if final is not None:
            passed = grade(case, world, final, record["proof"]["optima"][world])["passed"]
        rows.append(dict(task_id=task["task_id"], factory_id=fid, **stats,
                         verdict="PASS" if passed else "FAIL", score=int(passed)))
    return rows


def check_control(panel: dict, real: list, shuffled: list) -> None:
    """The same feedback source must yield identical decisions at matched compute."""
    traces = {(task["factory_id"], task["world"]): row["trace_sha256"]
              for task, row in zip(panel["tasks"], real, strict=True)}
    for task, row in zip(panel["tasks"], shuffled, strict=True):
        source = task["shuffled_world"]
        if source == task["world"] or row["trace_sha256"] != traces[task["factory_id"], source]:
            raise RuntimeError("Unmatched shuffled control. Halt inference and disclose drift.")


def _publish(path: Path, data: bytes) -> None:
    """Only expose complete files in the fresh run directory."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_result(out: Path, arm: str, rows: list, manifest_sha256: str, config: dict) -> None:
    report = dict(arm=arm, per_task=rows, manifest_sha256=manifest_sha256, eval_config=config)
    raw = (json.dumps(report, indent=2) + "\n").encode()
    name = f"{arm}.json"
    _publish(out / name, raw)
    _publish(out / (name + ".sha256"), f"{sha256(raw).hexdigest()}  {name}\n".encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("blind_v4", "base", "sft", "dpo"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-sha256", type=str.lower,
                        help="Required for neural arms. Use aggregate_sha256 from "
                             "python training/device_utils.py --checksum MODEL_DIR")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--device", choices=("cpu", "npu", "cuda"), default="npu")
    args = parser.parse_args()
    if args.arm == "blind_v4":
        if args.model or args.model_sha256:
            parser.error("The CPU solver takes no model weights")
    else:
        if not args.model or not args.model.is_dir() or not args.model_sha256:
            parser.error("Provide a frozen local --model directory and --model-sha256")
        if compute_adapter_checksum(args.model)["aggregate_sha256"] != args.model_sha256:
            raise ValueError("Model digest mismatch")
    if args.arm == "dpo":
        if not args.adapter or not args.adapter_sha256:
            parser.error("DPO requires --adapter and --adapter-sha256")
        if compute_adapter_checksum(args.adapter)["aggregate_sha256"] != args.adapter_sha256:
            raise ValueError("Adapter digest mismatch")
    elif args.adapter or args.adapter_sha256:
        parser.error("Only DPO takes an adapter. Use the merged SFT directory for SFT.")
    panel = checked_json(external_directory(args.manifest), args.expected_sha256)
    validate_panel(panel, audit_sources())
    if panel["ortools"] != ortools.__version__:
        raise ValueError("Use the OR-Tools version recorded at sealing")
    out = external_directory(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    backend = None
    config = dict(seed=42, model="blind_v4", family="CP-SAT", device="cpu", dtype="int64",
                  model_sha256=args.model_sha256, adapter_sha256=args.adapter_sha256)
    if args.arm != "blind_v4":
        set_deterministic_seed(42)
        backend = LocalTransformersBackend(
            str(args.model), adapter_path=str(args.adapter) if args.adapter else None,
            preferred_device=args.device, max_new_tokens=3072, max_ctx=24576,
            enable_thinking=False, temperature=0.0,
        )
        config.update(model=str(args.model.resolve()), family=backend.model.config.model_type,
                      device=str(backend.device), dtype=backend.device_info.dtype)
    real = evaluate(panel, backend)
    save_result(out, args.arm, real, args.expected_sha256, config)
    if args.arm == "dpo":
        control = evaluate(panel, backend, shuffled=True)
        save_result(out, "shuffled_feedback", control, args.expected_sha256, config)
        check_control(panel, real, control)


if __name__ == "__main__":
    main()
