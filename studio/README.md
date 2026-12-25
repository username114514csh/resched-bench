# ReschedBench Studio

Interactive workbench for **ModelScope AI Open 2027 · Track 8.1 (DCAI@PKU)**.

Two deployment modes are included:

1. **Offline Zero-CDN HTML Workbench (`static_studio.html`)** — runs directly in any browser with zero external requests and zero `gradio` dependency.
2. **Online Gradio / ModelScope Studio App (`app.py`)** — supports browsing `tasks/` and uploading custom OR-Library JSP instance files to execute `swap_material` live with CP-SAT solving, SVG Gantt rendering, 5-fixture calibration, and ZIP export.

## Build Offline Studio

```bash
python studio/build_static_studio.py
```

Default output: `studio/static_studio.html`.

Capabilities included in the offline HTML workbench:
- Switch across every task pack discovered under `tasks/` (grouped by source factory, labeled `TRAIN` / `HELDOUT` from `demo_outputs/bench_split_manifest.json`).
- Inspect `public_workspace/` file contents, byte sizes, source OR-Library SHA-256 checksum, and disruption notices.
- Simulate mutations and run `Reset Workspace` using a pure-JS SHA-256 implementation matching `resched_bench.workspace.compute_dir_fingerprint` bit-for-bit.
- Step through and auto-play `PASS` vs `FAIL` sibling trajectories with `tool`, `args`, `observation`, and `state_hash_before -> state_hash_after` inspection.
- Synchronized **Baseline vs Revised SVG Gantt** highlighting frozen prefix (`t < t_disrupt`), downtime hatch windows, material delay ETA markers, rush orders, moved/added ops, and verifier violations (click any bar to cross-highlight; click any violation chip to jump to the offending op).
- Full **5-Tier Automatic Calibration Matrix** (`optimal`, `alternative`, `bad_changelog`, `frozen_edit`, `untouched_baseline`) with expandable per-check evidence and one-click projection onto the Revised Gantt.
- Interactive 1-line `swap-material` CLI command builder with export pipeline stats (`sft_dataset.jsonl`, `dpo_pairs.jsonl`, replay gate).

## Run Online Gradio / ModelScope Studio

`gradio` is optional. If not installed, `import studio.app` still succeeds and `python studio/app.py` prints clear install instructions.

Held-out split protection (P0-7): both `static_studio.html` and `studio/app.py` automatically redact `reference_schedule`, `J*`, and oracle-derived calibration/trace details for tasks in `heldout` / `val` / `test` splits (pass `--allow-heldout-oracle` to `studio/app.py` only in local dev mode).

```bash
pip install "gradio>=4.0"
python studio/app.py --host 0.0.0.0 --port 7860
```

Uploading any standard OR-Library JSP instance (such as `data/orlib_raw/la03`) in the **Upload OR-Library Instance** tab executes `resched_bench.generator.swap_material`, renders the Baseline vs Optimal Reference SVG Gantt pair, displays the 5-fixture calibration table, and packages the generated task pack as a downloadable `.zip`.

## Smoke Tests

```bash
pytest tests/test_studio_smoke.py -v
```
