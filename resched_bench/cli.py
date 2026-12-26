from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .exporter import export_dpo_jsonl, export_sft_jsonl, export_split_manifest
from .generator import generate_mvp_suite, generate_v03_suite, swap_material
from .report_html import render_gantt_html
from .sandbox import ReplayRejectedError, replay_trajectory
from .verifier import calibrate_task, verify_workspace
from .workspace import TaskWorkspace


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="resched-bench", description="ReschedBench CLI (Track 8.1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mvp = sub.add_parser("generate-mvp", help="Generate the 6-task Phase 1 MVP pack")
    p_mvp.add_argument("--orlib-dir", default="data/orlib_raw")
    p_mvp.add_argument("--out-dir", default="tasks")

    p_v03 = sub.add_parser("generate-v03", help="Generate the 24-task coupled v0.3 pack (6 scenarios)")
    p_v03.add_argument("--orlib-dir", default="data/orlib_raw")
    p_v03.add_argument("--fjsp-dir", default=None, help="Default: fjsp_raw next to --orlib-dir")
    p_v03.add_argument("--out-dir", default="tasks_v03")
    p_v03.add_argument("--seed", type=int, default=42)
    p_v03.add_argument("--workers", type=int, default=None)

    p_swap = sub.add_parser("swap-material", help="1-command generate & auto-calibrate task on new OR-Library instance")
    p_swap.add_argument("--orlib", required=True)
    p_swap.add_argument("--out", required=True)
    p_swap.add_argument("--scenario", default="machine_breakdown")
    p_swap.add_argument("--seed", type=int, default=42)

    p_reset = sub.add_parser("reset", help="Reset a task workspace and print its SHA-256 fingerprint")
    p_reset.add_argument("--task", required=True)
    p_reset.add_argument("--work-dir", required=True)

    p_ver = sub.add_parser("verify", help="Verify deliverables inside a workspace against private_eval")
    p_ver.add_argument("--task", required=True)
    p_ver.add_argument("--workspace", required=True)

    p_cal = sub.add_parser("calibrate", help="Run 5-fixture calibration on one task or --all directory")
    p_cal.add_argument("--task", default=None)
    p_cal.add_argument("--all", dest="all_dir", default=None)

    p_rep = sub.add_parser("replay", help="Deterministically replay a recorded trajectory")
    p_rep.add_argument("--task", required=True)
    p_rep.add_argument("--trajectory", required=True)
    p_rep.add_argument("--allow-python", action="store_true", help="Execute recorded run_python steps (refused by default)")

    p_gantt = sub.add_parser("render-gantt", help="Render standalone zero-CDN HTML Gantt comparison")
    p_gantt.add_argument("--task", required=True)
    p_gantt.add_argument("--workspace", default=None)
    p_gantt.add_argument("--out", required=True)

    p_exp = sub.add_parser("export", help="Export SFT, DPO, and factory-grouped split manifest")
    p_exp.add_argument("--pass-trajs", required=True)
    p_exp.add_argument("--rej-trajs", default=None)
    p_exp.add_argument("--tasks-root", default="tasks")
    p_exp.add_argument("--heldout", nargs="*", default=["la01"])
    p_exp.add_argument("--out-dir", default="demo_outputs")

    p_explore = sub.add_parser("explore", help="Build replay-verified train-only SFT and DPO datasets")
    p_explore.add_argument("--tasks-root", default="tasks_v03")
    p_explore.add_argument("--manifest", type=Path, help="Defaults to the unified 18-factory split")
    p_explore.add_argument("--out-dir", required=True)
    p_explore.add_argument("--mode", choices=["code", "zerocode"], default="code")
    p_explore.add_argument("--strategies", nargs="+", help="Space- or comma-separated strategy names")
    p_explore.add_argument("--self-repair-ratio", type=float, default=0.25)
    p_explore.add_argument("--no-self-repair", action="store_true")
    p_explore.add_argument("--max-tasks", type=int)
    p_explore.add_argument("--workers", type=int, default=1)
    p_explore.add_argument("--seed", type=int, default=42)
    p_explore.add_argument("--strict-train-only", action="store_true", help="Also require manifest task IDs")

    args = parser.parse_args(argv)

    if args.cmd == "explore":
        from .explorer import DEFAULT_MANIFEST, explore, load_train_only_task_dirs

        manifest = args.manifest or DEFAULT_MANIFEST
        names = [s.strip() for group in args.strategies for s in group.split(",")] if args.strategies else None
        try:
            tasks = load_train_only_task_dirs(manifest, args.tasks_root, strict_train_only=args.strict_train_only)
            stats = explore(
                tasks, args.out_dir, manifest_path=manifest, allow_python=args.mode == "code",
                strategies=names, include_self_repair=not args.no_self_repair,
                self_repair_ratio=args.self_repair_ratio, max_tasks=args.max_tasks,
                workers=args.workers, seed=args.seed, strict_train_only=args.strict_train_only,
            )
        except (ValueError, FileNotFoundError) as exc:
            p_explore.error(str(exc))
        print(json.dumps(stats, indent=2))
    elif args.cmd == "generate-mvp":
        created = generate_mvp_suite(args.orlib_dir, args.out_dir)
        for p in created:
            print(f"GENERATED: {p}")
    elif args.cmd == "generate-v03":
        rows = generate_v03_suite(args.orlib_dir, args.out_dir, fjsp_dir=args.fjsp_dir, seed=args.seed, max_workers=args.workers)
        for r in rows:
            print(
                f"GENERATED: {r['task_id']} factory={r['factory_id']} J*={r['optimal_objective']} "
                f"slot={r['optimal_slot_penalty']} {r['solver_status']} gap={r['proven_gap_pct']}% "
                f"solve={r['solver_wall_s']}s baseline={r['baseline_status']}/{r['baseline_wall_s']}s"
            )
        n_opt = sum(r["solver_status"] == "OPTIMAL" for r in rows)
        print(f"TOTAL: {len(rows)} tasks, {n_opt} proven optimal")
    elif args.cmd == "swap-material":
        tdir, cal = swap_material(args.orlib, args.out, scenario=args.scenario, seed=args.seed)
        print(json.dumps({"task_dir": str(tdir), "calibration": cal}, indent=2, ensure_ascii=False))
        if not cal["all_matched"]:
            sys.exit(1)
    elif args.cmd == "reset":
        ws = TaskWorkspace(args.task, work_root=args.work_dir)
        print(json.dumps({"workspace": str(ws.active_dir), "fingerprint": ws.fingerprint()}, indent=2))
    elif args.cmd == "verify":
        rep = verify_workspace(args.task, args.workspace)
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    elif args.cmd == "calibrate":
        if args.all_dir:
            task_dirs = sorted(p.parent.parent for p in Path(args.all_dir).glob("*/private_eval/task_spec.json"))
        elif args.task:
            task_dirs = [Path(args.task)]
        else:
            print("Provide --task or --all", file=sys.stderr)
            sys.exit(2)
        all_ok = True
        for td in task_dirs:
            cal = calibrate_task(td)
            status = "OK" if cal.all_matched else "FAIL"
            print(f"[{status}] {cal.task_id} ({cal.scenario}): {sum(f.matched for f in cal.fixtures)}/{len(cal.fixtures)} matched")
            for f in cal.fixtures:
                mark = "PASS" if f.matched else "MISMATCH"
                print(f"   - {mark} {f.fixture_name}: expected={f.expected_verdict} actual={f.actual_verdict} score={f.score:.3f}")
            if not cal.all_matched:
                all_ok = False
        if not all_ok:
            sys.exit(1)
    elif args.cmd == "replay":
        try:
            res = replay_trajectory(args.task, args.trajectory, allow_python=args.allow_python)
        except ReplayRejectedError as exc:
            print(f"REJECTED: {exc}", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["replay_ok"]:
            sys.exit(1)
    elif args.cmd == "render-gantt":
        out = render_gantt_html(args.task, args.workspace, args.out)
        print(f"RENDERED: {out}")
    elif args.cmd == "export":
        out_dir = Path(args.out_dir)
        pass_trajs = json.loads(Path(args.pass_trajs).read_text(encoding="utf-8"))
        rej_trajs = json.loads(Path(args.rej_trajs).read_text(encoding="utf-8")) if args.rej_trajs else []
        n_sft = export_sft_jsonl(pass_trajs, out_dir / "sft_dataset.jsonl")
        n_dpo = export_dpo_jsonl(pass_trajs, rej_trajs, out_dir / "dpo_pairs.jsonl")
        manifest = export_split_manifest(args.tasks_root, args.heldout, out_dir / "bench_split_manifest.json")
        print(json.dumps({"sft_rows": n_sft, "dpo_pairs": n_dpo, "train_factories": manifest["train_factories"], "heldout_factories": manifest["heldout_factories"]}, indent=2))


if __name__ == "__main__":
    main()
