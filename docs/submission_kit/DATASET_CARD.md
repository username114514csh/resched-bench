---
language:
  - en
  - zh
license: apache-2.0
task_categories:
  - other
tags:
  - agentic-data
  - long-horizon-reasoning
  - production-rescheduling
  - job-shop-scheduling
  - flexible-job-shop-scheduling
  - deterministic-verifier
  - clean-control
  - workspace2dataset
  - workspace2bench
  - modelscope-aiht-2027
size_categories:
  - n<1K
pretty_name: ReschedBench
# Factory-grouped train/val/test membership follows the unified 10/2/6 split
# in training/unified_18factory_split_manifest.json:
#   - tasks_v03 (24 tasks): mixed 16 train / 4 val / 4 test
#   - expert_pack/tasks_hard (12 tasks): mixed 5 train / 7 test
#   - tasks (7 legacy MVP tasks): 7 train
configs:
  - config_name: tasks_v03_coupled
    data_files:
      - split: train
        path:
          - tasks_v03/v03_abz5_*/public_workspace/*
          - tasks_v03/v03_ft06_*/public_workspace/*
          - tasks_v03/v03_la01_*/public_workspace/*
          - tasks_v03/v03_la02_*/public_workspace/*
          - tasks_v03/v03_la03_*/public_workspace/*
          - tasks_v03/v03_la04_*/public_workspace/*
      - split: validation
        path:
          - tasks_v03/v03_la06_*/public_workspace/*
          - tasks_v03/v03_orb01_*/public_workspace/*
      - split: test
        path:
          - tasks_v03/v03_ft10_*/public_workspace/*
          - tasks_v03/v03_mk01_*/public_workspace/*
  - config_name: tasks_hard_v04
    data_files:
      - split: train
        path:
          - expert_pack/tasks_hard/v04_la05_*/public_workspace/*
          - expert_pack/tasks_hard/v04_la07_*/public_workspace/*
          - expert_pack/tasks_hard/v04_la08_*/public_workspace/*
          - expert_pack/tasks_hard/v04_la09_*/public_workspace/*
      - split: test
        path:
          - expert_pack/tasks_hard/v04_la10_*/public_workspace/*
          - expert_pack/tasks_hard/v04_mk02_*/public_workspace/*
          - expert_pack/tasks_hard/v04_mk03_*/public_workspace/*
          - expert_pack/tasks_hard/v04_orb02_*/public_workspace/*
  - config_name: tasks_legacy_mvp
    data_files:
      - split: train
        path: tasks/*/public_workspace/*
---

# ReschedBench Dataset Card

**ReschedBench** is an industrial manufacturing production disruption rescheduling benchmark and trajectory-synthesis workspace built for **ModelScope AI Open 2027 · Track 8.1 (DCAI@PKU)** (`Workspace2Dataset` / `Workspace2Bench`).

Each task pairs an unmodified public Job-Shop (OR-Library JSP) or Flexible Job-Shop (Brandimarte FJSP) routing benchmark with programmatically synthesized industrial manufacturing operational data (dispatch windows with flat step penalties, material lot ETAs, maintenance logs, rush orders, order scope changes, and clean no-conflict advisory controls). Every task is:

- **Bit-for-bit resettable and snapshot-forkable** via sorted-path + byte-content SHA-256 `state_fingerprint`.
- **Externally graded** by a deterministic 3-tier verifier (`PASS` / `PARTIAL` / `FAIL`) backed by a hidden OR-Tools CP-SAT optimal reference (`J*`, `S*`).
- **Proven optimal & exact audit**: `31 / 31` standard tasks (`tasks/` + `tasks_v03/`) have solver status `OPTIMAL`; `12` expert-hard tasks (`expert_pack/tasks_hard/`) remain frozen untouched with `11/12 OPTIMAL` + `1/12 FEASIBLE` (`v04_mk03_fjsp_triple_cascade`, `7.67s` `det_time=1.35` frozen ref `J=3178`, `9.82%` MIP gap), while a read-only `10.72s` CP-SAT audit (`seed=2027`, 1 worker) proved the exact optimum **`J* = 3057` (`OPTIMAL`, `0.0%` gap; `-121` / `-3.81%` tighter than the frozen ref)**.
- **Clean-room audited & hardened**: `0` hard public/private leaks, `31 / 31` deterministic reset matches, unified 18-factory strict source-factory group split (`10` train / `2` val / `6` test; `leakage_check_passed=True`), continuous monotonic P0-4 scoring, strict P0-5 `change_log.json` validation, and held-out redaction in both static and Gradio Studio.

> The [master leaderboard](../../demo_outputs/master_cross_vendor_leaderboard.md) records **5,384 primary graded episodes** (**5,528 cumulative** incl. 144 separate [Phase 6A](../../training/npu_results/phase6a/README_PHASE6A.md) reproduction episodes). The 1,310 historical episodes use 36 tasks from the 43-task benchmark, 2,592 Phase 5 episodes use two sealed 72-task panels, and **1,482 Phase 6B episodes** use the sealed 114-task `OOD-C` panel (27 new factories, **77 distinct factories total**). Phase 1 contributed 603 (378 cross-vendor, 180 Ascend A3, 45 NVIDIA A10). Phase 2 added 197 A3 episodes (13 × 15 + a two-task canary). Phases 3, 4 and 4b added 165, 90 and 240 episodes respectively, followed by 15 in v9. The trained v4 checkpoints had 0/15 task differences and 0.0000 score drift across A3 and A10.
>
> [Phase 7](../../training/npu_results/phase7/README_PHASE7.md) adds **624 `OOD-D` episodes outside the master leaderboard**, on 48 sealed tasks from 12 more factories. Combined totals are **6,008 primary** and **6,152 cumulative** episodes, **306 sealed tasks** and **89 distinct factories**. [Phase 8](../../training/npu_results/phase8/README_PHASE8.md) adds **384 post-hoc episodes** on the same 48 tasks, for **6,392 primary** and **6,536 cumulative**.

---

## Dataset Summary

| Metric | Value | Source |
| :--- | ---: | :--- |
| Total benchmark tasks (`tasks/` + `tasks_v03/` + `expert_pack/tasks_hard/`) | **43** (`7` train + `24` mixed `16/4/4` + `12` mixed `5/0/7`) | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md), [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json) |
| Unique source factories instantiated (out of `18` verified raw instances) | **18 / 18** (`15` JSP + `3` FJSP; unified `10/2/6` split) | [DATA_SOURCES.md](../../data/DATA_SOURCES.md), [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json) |
| JSP / FJSP tasks (across all `43` tasks) | **37 / 6** (`29/2` standard + `8/4` hard) | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md), [hard_headroom_report.md](../../expert_pack/outputs/hard_headroom_report.md) |
| Clean-control anti-false-alarm tasks | **8** (`2` legacy + `4` v0.3 + `2` hard decoys) | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md), [hard_headroom_report.md](../../expert_pack/outputs/hard_headroom_report.md) |
| Proven `OPTIMAL` by CP-SAT | **42 / 43** frozen (`31/31` std + `11/12` hard; `v04_mk03_fjsp_triple_cascade` frozen ref `3178` `FEASIBLE`, exact audit **`J*=3057` `OPTIMAL`**) | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md), [master_cross_vendor_leaderboard.md](../../demo_outputs/master_cross_vendor_leaderboard.md) |
| Verified SFT/DPO corpora (`training/real_npu_data_{v2,v3,v4}/`) | **`v4`**: **242** `PASS` SFT (`30.58%` self-correction, `6` canonical assistant-flow templates) + **412** `PASS_vs_FAIL` DPO (`1,066/1,066` replay `PASS`); **`v3`**: `228`/`387` (`1,002/1,002`); **`v2`**: `150`/`269` (`688/688`); all `val=0/test=0`, `leakage_check_passed=True` | [real_npu_data_v4/dataset_stats.json](../../training/real_npu_data_v4/dataset_stats.json), [real_npu_data_v4/split_audit_manifest.json](../../training/real_npu_data_v4/split_audit_manifest.json) |
| Standard `31`-task difficulty score (min / median / mean / max) | **10.3 / 48.2 / 46.6 / 75.1** | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md) |
| `ReschedBench-Hard` `12`-task difficulty score (min / mean / max) | **39.0 / 70.5 / 95.8** (`10` Extreme, `1` Hard) | [hard_headroom_report.md](../../expert_pack/outputs/hard_headroom_report.md) |
| Standard `31`-task difficulty tiers (Easy / Medium / Hard / Extreme) | **7 / 8 / 13 / 3** | [task_difficulty_report.md](../../analysis/outputs/task_difficulty_report.md) |

---

## Task Suites: `tasks/` vs `tasks_v03/` vs `expert_pack/tasks_hard/`

| Aspect | `tasks/` (Legacy MVP, `7` tasks) | `tasks_v03/` (Coupled v0.3, `24` tasks) | `expert_pack/tasks_hard/` (Hard v0.4, `12` tasks) |
| :--- | :--- | :--- | :--- |
| Unified `10/2/6` split membership | **7 train / 0 val / 0 test** (`ft06`, `la01`, `la02`) | **Mixed 16 train / 4 val / 4 test** (NOT a pure `train` split!) | **Mixed 5 train / 0 val / 7 test** (NOT a pure `test` split!) |
| Contents | 6 MVP tasks (`ft06_*`, `la01_*`) + 1 `swap-material` demo (`la02_swap_demo`) | 24 coupled tasks across 10 unique factories (4 tasks per scenario) | 12 stress tasks across 8 disjoint factories (`la05`, `la07`–`la10`, `orb02`, `mk02`, `mk03`) |
| Problem types | JSP only | JSP (`22`) + FJSP (`2` on `mk01`) | JSP (`8`) + FJSP (`4` on `mk02`/`mk03`) |
| Workspace files (`public_workspace/`) | 6 files (`orders.csv`, `operations.csv`, `machines.json`, `baseline_schedule.csv`, `disruption_notice.md`, `policies.yaml`) | 9 files (adds `shipping_slots.csv`, `inventory_lots.csv`, `maintenance_log.json`) | 9 files (tight dispatch deadline cliffs, triple cascades, large FJSP contention, decoy clean controls) |
| Objective function | Tardiness + nervousness + fixed shift cost | Adds flat dispatch deadline step penalty (`missed_cutoff_penalty` if `C_j > cutoff_time`) | Same v0.3 objective under high cliff density & compound stress |
| Data precedence traps | Single-notice disruption | Preliminary notice text vs authoritative `maintenance_log.json` (`CONFIRMED` only), `inventory_lots.csv`, and `shipping_slots.csv` | Multi-event distractors & non-binding decoy windows |
| Recommended use | Quick smoke tests, Studio walkthrough, `swap-material` proof | Primary `Workspace2Bench` evaluation and factory-grouped train/val/test evaluation | High-headroom frontier stress evaluation (`+41.7 pp` above SA) |

> **Governance Warning (verbatim from [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md))**: Legacy `tasks/` shares factory IDs `['ft06', 'la01', 'la02']` with `tasks_v03/`. Always enforce factory-grouped splits via [unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json) (never treat `tasks_v03/` as pure `train` or `expert_pack/tasks_hard/` as pure `test`).

---

## Workspace Schema: `public_workspace/` vs `private_eval/`

Every task directory `<suite>/<task_id>/` enforces hard directory isolation:

| Path | Visibility | Files | Purpose |
| :--- | :--- | :--- | :--- |
| `public_workspace/` | Agent-visible | `orders.csv`, `operations.csv`, `machines.json`, `baseline_schedule.csv`, `disruption_notice.md`, `policies.yaml` (+ v0.3: `shipping_slots.csv`, `inventory_lots.csv`, `maintenance_log.json`) | Operational inputs and authoritative policy rules. No optimal objective, solver terms, or oracle paths appear here (verified `0` hard leaks across `31/31` tasks). |
| `private_eval/` | Evaluator-only (NEVER mounted) | `task_spec.json`, `reference_solution.json` | Instance definition, planted disruption spec, provenance SHA-256, frozen baseline, CP-SAT optimal schedule `S*`, objective `J*`, `J_0`, and scoring thresholds. |

**Agent Deliverables** (written inside the active copy of `public_workspace/`):
1. `revised_schedule.csv`: Columns `job_id,op_idx,machine_id,start,end` (integer timestamps; must preserve every frozen op where `start < t_disrupt`).
2. `change_log.json`: `{"status": "rescheduled" | "no_change_needed", "changes": [{"job_id", "op_idx", "change_type": "moved" | "added" | "cancelled", "old_start", "new_start"}]}` — audited strictly against the actual diff versus `baseline_schedule.csv`.

**Objective Function (v0.3)** (`policies.yaml`):

$$J(S) = \sum_j w_j \max(0, C_j - d_j) + \lambda \sum_{op} |\text{start}_{\text{new}} - \text{start}_{\text{old}}| + c_{\text{shift}} \cdot N_{\text{moved}} + \sum_j P_{\text{slot}(j)} \cdot \mathbb{I}[C_j > \text{cutoff}_{\text{slot}(j)}]$$

**Verifier Tiers**:
- Hard checks: `schema_parse`, `completeness_and_durations`, `frozen_prefix_immutability`, `job_precedence`, `machine_no_overlap`, `disruption_constraints`.
- Secondary checks: `change_log_consistency` (strict JSON parser rejecting duplicate keys, booleans as ints, and NaN/Infinity), continuous monotonic `objective_quality` (zero jump at `10%` / `100%` boundaries), and `clean_no_conflict` anti-false-alarm rule (untouched baseline + `status="no_change_needed"` = `PASS` `1.0`; unnecessary edits monotonically penalized into `PARTIAL` / `FAIL`).
- Calling `finish` never sets `success=True`; verdict comes solely from `verify_workspace()`.

---

## Scenarios (6 Total)

| Scenario | Total Tasks (`tasks/` + `tasks_v03/`) | Avg Difficulty Score | Avg Ops | Avg Frozen Ratio | Avg Cliff Density | Avg `J*` | Tiers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `clean_no_conflict` | 6 (`2` + `4`) | 28.9 | 53.7 | 0.39 | 0.34 | 0.0 | Medium:3, Easy:3 |
| `compound_cascade` | 4 (`0` + `4`) | 63.1 | 60.0 | 0.42 | 0.68 | 1930.8 | Extreme:1, Hard:3 |
| `export_rush_order` | 5 (`1` + `4`) | 50.9 | 61.4 | 0.44 | 0.46 | 1215.8 | Extreme:1, Hard:2, Medium:1, Easy:1 |
| `machine_breakdown` | 7 (`3` + `4`) | 47.2 | 59.4 | 0.46 | 0.41 | 1096.9 | Extreme:1, Hard:3, Medium:1, Easy:2 |
| `material_delay` | 5 (`1` + `4`) | 44.8 | 54.4 | 0.42 | 0.34 | 689.4 | Hard:3, Medium:1, Easy:1 |
| `order_scope_change` | 4 (`0` + `4`) | 52.9 | 58.5 | 0.49 | 0.64 | 350.8 | Hard:2, Medium:2 |

Top-3 hardest standard tasks:
1. `v03_orb01_compound_cascade` (JSP, `10×10`, `100` ops, score **75.1**, `Extreme`)
2. `v03_mk01_machine_breakdown` (FJSP, `10×6`, `55` ops, score **67.7**, `Extreme`)
3. `v03_la06_export_rush_order` (JSP, `15×5`, `77` ops, score **66.9**, `Extreme`)

---

## Verified Training Corpora (`training/real_npu_data_{v2,v3,v4}/`) & Unified `10/2/6` Factory Split

The v2–v4 fine-tuning corpora enforce `unified_18factory_strict_source_factory_group_split` ([unified_18factory_split_manifest.json](../../training/unified_18factory_split_manifest.json), SHA-256 `5dcddacb575ec724d4b209e507917fdc660e7a505bf8554e92d26017379eba79`; `leakage_check_passed=True`, exported in `ms_swift`, `llamafactory`, and `trl` formats):

| Split | Factories | Count | Benchmark Tasks (`tasks_v03` + `tasks_hard`) | Exported in `real_npu_data_{v2,v3,v4}` (SFT / DPO) |
| :--- | :--- | ---: | :--- | :--- |
| `train` | `abz5`, `ft06`, `la01`, `la02`, `la03`, `la04`, `la05`, `la07`, `la08`, `la09` | 10 | `16` (`v03`) + `5` (`hard`) + `7` (`tasks/`) | `v2`: `150` / `269`; `v3`: `228` / `387`; **`v4`: `242` / `412`** |
| `val` | `la06`, `orb01` | 2 | `4` (`v03`) | **0 / 0** (strictly held out) |
| `test` | `ft10`, `la10`, `mk01`, `mk02`, `mk03`, `orb02` | 6 | `4` (`v03`) + `7` (`hard`) = **11 Strict Test** (`+ 4 val = 15 Unseen`) | **0 / 0** (strictly held out) |

| Corpus | Verified `PASS` SFT | Verified `PASS_vs_FAIL` DPO | Deterministic Replay | Notes (`val=0, test=0`, `leakage_check_passed=True`) |
| :--- | :---: | :---: | :---: | :--- |
| `real_npu_data_v2/` | `150` (`20.0%` self-corr, `17.33%` clean, `16–20` turns) | `269` (`19.33%` clean, mean margin `0.9966`) | **`688 / 688` PASS** | Single-file inline stdlib solver workflow; `known_tasks=171` (`manifest_v2.json` SHA `86efc62f...`) |
| `real_npu_data_v3/` | `228` (`18.42%` clean, `22–26` turns, max `7,594` tok) | `387` (`18.09%` clean, mean margin `0.9901`) | **`1,002 / 1,002` PASS** | Modular 3-file stdlib solver (`parse_ws.py`, `dec_ws.py`, `solve_ws.py`); `known_tasks=267` (`manifest_v3.json` SHA `e73d89aa...`) |
| **`real_npu_data_v4/`** | **`242`** (`30.58%` [`74/242`] self-corr, `17.36%` clean, `22–26` turns, max `7,729` tok) | **`412`** (`16.99%` clean, `412/412` pos margins, mean `0.9950`, avg `10.31` prefix turns) | **`1,066 / 1,066` PASS** | Enhanced 3-file stdlib SA/VND + cutoff-rescue polish (`6` unique assistant-flow templates incl. self-correction); `known_tasks=267` (`manifest_v4.json` SHA `e73d89aa...`) |

> **Template-Distillation Provenance Disclosure**: In `real_npu_data_{v2,v3,v4}/`, SFT trajectories are distilled from a single canonical pure-stdlib teacher solver workflow (`v4`: `242` tasks across `6` unique assistant-flow templates including self-correction) generated strictly on the `10` Train factories (synthetic train-only tasks extend `unified_18factory_split_manifest.json`'s `66` base tasks to `171`/`267` known tasks in builder manifests `manifest_v{2,3,4}.json` while preserving identical `10/2/6` factory isolation). Fine-tuning on these corpora therefore tests **multi-turn workflow-execution & zero-bug code-synthesis fidelity** up to the teacher solver ceiling, whereas code-free constraint reasoning is measured separately on Axis 3 (`192` Pure-LLM Zero-Code episodes).

---

### Phase 2 training data (`data_v5`)

The open-source [explorer](../../resched_bench/explorer.py) (`resched-bench explore`) runs four strategies on Train-10. They cover node-limited pure-stdlib branch and bound, greedy dispatch with repair, iterative bottleneck search and a no-op audit. The strategy key `cp_sat_exact` refers to the branch-and-bound search. It reached the deterministic node limit on 14/100 code tasks, so optimality is unproven on those tasks. The [build summary](../../training/npu_results/v5_phase2/data_v5_build_summary.json) records seed 42, `val=0`, `test=0`, `leakage_check_passed=True` and `replay_pass_rate=1.0` for each variant. Synthetic training tasks extend the public packs. The repository publishes v5 statistics and evaluations, with the full training rows stored separately.

| Variant | Tasks | SFT | DPO pairs | Strategy entropy (bits) | AST Jaccard | Code structures | Self-repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_no_repair` | 100 | 240 | 452 | 1.774 | 0.638 | 4 | 0 (0.00%) |
| `code_with_repair` | 100 | 240 | 452 | 1.774 | 0.638 | 4 | 71 (29.58%) |
| `zerocode` | 110 | 263 | 497 | 1.776 | — | 0 | 75 (28.52%) |

Both code variants use identical tasks, strategy counts and seed. The Zero-Code build has a different task count, so only the two code variants form the single-factor repair comparison.

## Cross-Vendor Benchmark & Fine-Tuning Ladder

Full 4-axis results live in [master_cross_vendor_leaderboard.md](../../demo_outputs/master_cross_vendor_leaderboard.md) (plus [heuristic_zoo_leaderboard.md](../../analysis/outputs/heuristic_zoo_leaderboard.md) and [hard_headroom_report.md](../../expert_pack/outputs/hard_headroom_report.md)). All classical baselines import zero `ortools` and read strictly from `public_workspace/`. Total cross-vendor LLM evaluations: **`378` episodes = `186` Code-Sandbox (`114` `v0.3` + `72` `Hard v0.4`) + `192` Pure-LLM Zero-Code (`120` `v0.3` + `72` `Hard v0.4`)**.

### Axis 1: Classical Baselines (`31` Standard / `12` Hard)

| Rank | Solver | Std `31` PASS / Score / Gap | Hard `12` All PASS / Disr-10 | Hard Score / Disr Gap | Frozen Viol | Clean FA |
| :---: | :--- | :---: | :---: | :---: | ---: | ---: |
| *Oracle* | `OR-Tools CP-SAT` | — | 100.0% (12/12) / 10/10 | 1.0000 / 0.00% | 0 | 0 |
| 1 | `SimulatedAnnealingBaseline` (`1.5s`, seed `2027`) | 90.3% (28/31) / 0.9698 / 2.54% | 58.3% (7/12) / 5/10 | 0.8228 / 38.16% | 0 | 0/6 |
| 2 | `RightShiftBaseline` | 38.7% (12/31) / 0.6977 / 88.13% | 16.7% (2/12) / 0/10 | 0.4751 / 304.64% | 0 | 0/6 |
| 3 | `EDDDispatchBaseline` | 22.6% (7/31) / 0.4921 / 330.45% | 16.7% (2/12) / 0/10 | 0.4781 / 274.80% | 0 | 0/6 |
| 4 | `SPTBottleneckBaseline` | 19.4% (6/31) / 0.4532 / 415.48% | 16.7% (2/12) / 0/10 | 0.4607 / 261.76% | 0 | 0/6 |

### Axis 2: Code-Sandbox Agents (`186` Episodes, `<=10s` Pure Python stdlib, Zero External Solvers)

- **Axis 2A `ReschedBench v0.3` (`114` episodes, `6` models evaluated)**: `Gemini-4-Neon-High` (`24/24`, `1.0000`), `Gemini-4-Neon-XHigh` (`24/24`, `1.0000`), `Gemini-Helium-XHigh` (`24/24`, `1.0000`), `Claude Opus 5.6 (XHigh)` (**partial coverage `12/24`**, `1.0000`), `GPT-6.3-Astra (High)` (**partial coverage `6/24`**, `1.0000`), and `Gemini-Helium-High` (`24/24`, `0.9998`, `0.01%` gap) — all `100.0%` PASS, `0` frozen viol, `0` clean FA.
- **Axis 2B `ReschedBench-Hard v0.4` (`72` episodes, all `6` cross-vendor models `12/12`; all `100%` Feasible, `0` Frozen Viol, `0/2` Clean FA)**:

| Rank | Model | Vendor | PASS | Avg Score | Feas Avg Gap | `mk03_triple_cascade` J (vs `J*=3057` OPT / `3178` cap) |
| :---: | :--- | :--- | ---: | ---: | ---: | :---: |
| *Opt* | `OR-Tools CP-SAT` (`10.72s` read-only audit) | Google OR-Tools | 100.00% (12/12) | 1.0000 | 0.00% | **`3057`** (`OPTIMAL`, `0.00%`) |
| 1 | **Gemini-4-Neon-High** | Google DeepMind | 100.00% (12/12) | **0.9993** | 0.05% | `3067` (`+0.33%` vs `J*` / `-3.49%` vs cap) |
| 2 | **Gemini-4-Neon-XHigh** | Google DeepMind | 100.00% (12/12) | **0.9990** | 0.06% | `3096` (`+1.28%` vs `J*` / `-2.58%` vs cap) |
| 3 | **Gemini-Helium-High** | Google DeepMind | 100.00% (12/12) | **0.9935** | 0.44% | `3175` (`+3.86%` vs `J*` / `-0.09%` vs cap) |
| 4 | **Gemini-Helium-XHigh** | Google DeepMind | 91.67% (11/12) | **0.9789** | 2.05% | `3163` (`+3.47%` vs `J*` / `-0.47%` vs cap) |
| 5 | **GPT-6.3-Astra (High)** | OpenAI | 83.33% (10/12) | **0.9511** | 4.12% | `3081` (`+0.79%` vs `J*` / `-3.05%` vs cap) |
| 6 | **Claude Opus 5.6 (XHigh)** | Anthropic | 50.00% (6/12) | **0.8631** | 16.13% | `3128` (`+2.32%` vs `J*` / `-1.57%` vs cap) |

> **Exact Optimum Note (`v04_mk03_fjsp_triple_cascade`)**: `expert_pack/tasks_hard/` stays frozen untouched with its `7.67s` (`det_time=1.35`) CP-SAT ref `J=3178` (`FEASIBLE`, `9.82%` MIP gap). The read-only `10.72s` CP-SAT audit (`seed=2027`, 1 worker) proved **`J*=3057` (`OPTIMAL`)**, confirming all `6` agents beat the frozen `3178` cap (`3067–3175`) while remaining strictly above true optimality (`+0.33%` to `+3.86%`).

### Axis 3: Pure-LLM Zero-Code (`192` Episodes, `allow_python=False`) & Track 8.1 Error Taxonomy

- **Axis 3A `v0.3` Zero-Code (`120` episodes, `5` models × `24`; `0` Frozen Viol, `0/4` Clean FA)**: `GPT-6.3-Astra (High)` **95.83% (23/24, 0.9862, 0.95% gap)** → `Gemini-4-Neon-XHigh` **91.67% (22/24, 0.9819)** → `Gemini-4-Neon-High` **87.50% (21/24, 0.9758)** → `Gemini-Helium-High` **83.33% (20/24, 0.9533)** → `Gemini-Helium-XHigh` **70.83% (17/24, 0.8512, 91.67% feas)**. (`Claude Opus 5.6` was evaluated on `Hard v0.4` Zero-Code instead of `v0.3` Zero-Code.)
- **Axis 3B `Hard v0.4` Zero-Code (`72` episodes, all `6` models × `12`; `0` Frozen Viol, `0/2` Clean FA)**:

| Rank | Model | Vendor | PASS | Feasible | Avg Score | Feas Avg Gap | Errors (`Perc`/`Tool`/`Constr`) |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| 1 | **Claude Opus 5.6 (XHigh)** | Anthropic | 100.00% (12/12) | 100.00% | **0.9987** | 0.09% | `0 / 0 / 0` |
| 2 | **Gemini-4-Neon-XHigh** | Google DeepMind | 100.00% (12/12) | 100.00% | **0.9871** | 0.86% | `0 / 0 / 0` |
| 3 | **Gemini-4-Neon-High** | Google DeepMind | 100.00% (12/12) | 100.00% | **0.9746** | 1.70% | `0 / 0 / 0` |
| 4 | **GPT-6.3-Astra (High)** | OpenAI | 91.67% (11/12) | 100.00% | **0.9550** | 3.47% | `0 / 0 / 1` |
| 5 | **Gemini-Helium-XHigh** | Google DeepMind | 50.00% (6/12) | 91.67% | **0.7773** | 23.04% | `0 / 0 / 6` |
| 6 | **Gemini-Helium-High** | Google DeepMind | 58.33% (7/12) | 91.67% | **0.7596** | 28.57% | `0 / 0 / 5` |

- **Combined Track 8.1 Error Taxonomy (`192` Zero-Code episodes, `29` non-PASS = `17` `v0.3` + `12` `Hard v0.4`)**: `perception/parsing = 0 (0.0%)`, `tool/format = 0 (0.0%)`, **`constraint/planning = 29 (100.0%)`**.
- **Overthinking Inversion Matrix (`High` vs `XHigh`)**: `Gemini-Helium` shows persistent PASS inversion (`High > XHigh`) across all 3 regimes (`-8.33 pp` Code-Sandbox Hard v0.4, `-12.50 pp` Zero-Code v0.3, `-8.33 pp` Zero-Code Hard v0.4), whereas `Gemini-4-Neon` reverses into positive `XHigh` scaling under Zero-Code (`+4.17 pp` PASS on v0.3; gap halved `1.70% -> 0.86%` on Hard v0.4).

### Axis 4 · Phase 1 · Real Ascend A3 Multi-Track Fine-Tuning & NVIDIA A10 CUDA Parity (`225` Distinct Unseen-15 Episodes = `180` NPU + `45` CUDA)

| Model / Track | Stage | Unseen-15 (`Val 2 + Test 6`) PASS / Score / Gap | Strict Test-11 (`Test 6`) PASS / Score / Gap | McNemar Exact `p` (U15 / T11 vs Base) | Adapter SHA-256 Prefix |
| :--- | :--- | :---: | :---: | :---: | :--- |
| *Direct Teacher Template `v4`* | *Zero-LLM Ceiling* | **100.0% (15/15) / 0.9921 / 0.52%** | **100.0% (11/11) / 0.9899 / 0.67%** | — | `mk03 = 3063` (`+0.20%` vs `J*`) |
| `Qwen2.5-7B-Instruct` (`v2`) | Base -> SFT-v2 -> DPO-v2 | `6.7% (1/15, 0.1581)` -> `66.7% (10/15, 0.7109)` -> **`80.0% (12/15, 0.7912, 0.73%)`** | `9.1% (1/11, 0.1591)` -> `63.6%` -> **`72.7% (8/11, 0.7160)`** | `0.0010` / `0.0156` (DPO) | SFT `13f522829865` / DPO `bc96c830c37e` |
| `Qwen2.5-7B-Instruct` (`v3`) | SFT-v3 / DPO-v3 *(tie)* | **86.7% (13/15) / 0.9748 / 2.33%** | **81.8% (9/11) / 0.9663 / 3.13%** | `0.0005` / `0.0078` | SFT `f8f59f2e68df` / DPO `5ad2bb285e09` |
| **`Qwen2.5-7B-Instruct` (`v4`)** | **SFT-v4 / DPO-v4 *(tie)*** | **100.0% (15/15) / 0.9921 / 0.52%** | **100.0% (11/11) / 0.9899 / 0.67%** | **`0.0001`** / **`0.0020`** | SFT `1e94680382a3` / DPO `8854ebb2e03f` (`r=16`, `161.5 MB`) |
| **`Qwen2.5-7B-Instruct` (`NVIDIA A10 CUDA parity`)** | **Base -> SFT-v4 / DPO-v4 *(tie, `max_steps=12`)*** | `0.0% (0/15, 0.0500)` -> **100.0% (15/15) / 0.9921 / 0.52%** *(`0/15` diffs vs A3)* | `0.0% (0/11, 0.0682)` -> **100.0% (11/11) / 0.9899 / 0.67%** | **`<0.0001`** / **`0.0010`** | SFT `1e94680382a3` / DPO `8854ebb2e03f` (`training/cuda_parity_results/`) |
| `Qwen2.5-3B-Instruct` (`qwen3b`) | Base -> SFT-v3 / DPO-v3 *(tie)* | `0.0% (0/15, 0.0000)` -> **86.7% (13/15) / 0.9748 / 2.33%** | `0.0% (0/11)` -> **81.8% (9/11) / 0.9663 / 3.13%** | `0.0002` / `0.0039` | SFT `ff3b25206acb` / DPO `cffa2b9c5074` |
| **`Qwen2.5-3B-Instruct` (`qwen3b_v4`)** | **SFT-v4** *(DPO skipped)* | **100.0% (15/15) / 0.9921 / 0.52%** | **100.0% (11/11) / 0.9899 / 0.67%** | **`<0.0001`** / **`0.0010`** | SFT `c3dbb8164985` |
| `Qwen3-8B` (`qwen3_8b`) | *Incomplete Diagnostic* | `Base 0.0% (0/15, 0.0000)`; SFT `0/2` early-halted (DPO skipped) | `Base 0.0% (0/11, 0.0000)` | — | SFT `c8a785ba7131` (diagnostic) |

- Completed Phase 1 SFT/DPO stages achieve **`0.0%` frozen prefix violations** and **`0.0%` clean-control false alarms** (down from `13.3%` frozen violations on `Qwen2.5-7B-Base`). On `v04_mk03_fjsp_triple_cascade`, both `Qwen2.5-7B` (`v4` SFT/DPO) and `Qwen2.5-3B` (`v4` SFT) achieve **`J = 3063`** (`0.00%` gap vs frozen `3178` cap / `-3.62%` signed, **`+0.20%` / `+6` above proven exact `J* = 3057`**).

---

### Axis 4 · Phase 2 · Diverse-Code and Zero-Code

On the same 15 tasks (Val-4 plus Test-11) with `max_steps=18`, Diverse-Code SFT raised PASS from 0/15 to 4/15 for Qwen2.5-7B-Instruct, template-fixed Qwen3-8B and Meta Llama-3.1-8B-Instruct. The respective means were 0.6249, 0.5023 and 0.5878. Qwen2.5 self-repair raised the mean from 0.6136 to 0.6249, with frozen violations falling from 1 to 0. Zero-Code Qwen2.5 achieved 0/15 → 3/15 → 2/15 across Base, SFT and DPO.

Off-policy Tree-DPO matched or improved Val-4 (Llama 0.8846 → 0.9061), yet each Test-11 mean fell by 0.0621–0.0924. Each code model falsely flagged one of two clean controls at SFT and DPO. See the [paired comparisons and full results](../../training/npu_results/v5_phase2/README_PHASE2.md).

### Axis 4 · Phases 3–4b and v9

The [Phase 4b training sets](../../training/npu_results/v8_phase4b/README_PHASE4B.md) cover the same 110 Train-10 tasks. `top1` selects one solution per task and `nondom` retains 204 examples. All eight rollout summaries passed leakage checks. The winning checkpoints had zero failures, frozen violations and clean false alarms on the 15 held-out tasks.

| v8_r32 on-policy DPO | Unseen-15 PASS | Mean score | Mean gap | Val-4 PASS (mean) | Test-11 PASS (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · `top1` and `nondom` | 13/15 (86.7%) | 0.9531 | 3.83% | 4/4 (0.9687) | 9/11 (0.9474) |
| Llama-3.1-8B-Instruct · `nondom` | 13/15 (86.7%) | 0.9514 | 3.83% | 4/4 (0.9687) | 9/11 (0.9451) |
| Qwen3-8B · `nondom` | 12/15 (80.0%) | 0.9483 | 4.65% | 3/4 (0.9507) | 9/11 (0.9474) |

The [v6 comparison](../../training/npu_results/v6_phase3/README_PHASE3.md) started from the same Qwen2.5-7B SFT checkpoint. Off-policy DPO with 623 pairs scored 10/15 (0.7848). On-policy GRPO-DPO with 26 pairs scored 12/15 (0.8848), a gain of 2 PASS and 0.1000.

Against each matching v8_r32 SFT run, on-policy DPO added **+2 PASS** for Qwen2.5-7B on both recipes, **+2 PASS** for Llama `nondom`, **+1 PASS** for Llama `top1` and **+3 PASS** for Qwen3 `top1`. Qwen3 `nondom` tied SFT. The [v9 four-module ablation](../../training/npu_results/v9_ablation/README_V9_ABLATION.md) dropped Qwen2.5 SFT to 7/15 (0.7682) with 6.7% frozen violations.

### Phase 5 & 6B · Sealed out-of-distribution panels (`OOD-A`, `OOD-B`, `OOD-C`)

[Phase 5](../../training/npu_results/phase5/README_PHASE5.md) added 2,592 episodes (2,304 Ascend A3 + 288 CPU) and [Phase 6B](../../training/npu_results/phase6b/README_PHASE6B.md) completed **13/13 OOD-C arms** for 1,482 episodes (1,254 Ascend A3 + 228 CPU) under preregistrations ([Phase 5](preregistration_phase5.md), [Amendment 1](preregistration_phase5_amendment1.md), [Phase 6A](preregistration_phase6.md), [Phase 6B](preregistration_phase6b.md)). The three panels use **59 factories outside the original 18** (**77 distinct factories total**). The sealed tasks and task manifests stay outside this repository. The published per-task results for `OOD-C` omit both reference and submitted objective values.

| Panel | Tasks | Factories | Clean controls | FJSP | Episodes | Manifest SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| OOD-A | 72 | 16 | 12 | 12 | 1,656 | `46db147cd20ea66b7ebf51ecfb2747abb66f54f2a963a53597681d9634da4408` |
| OOD-B | 72 | 16 | 13 | 12 | 936 | `d9cb46924dbadf81e92835f9ce8c7dafbb9818fdcb3e566a4e26594730e9958c` |
| OOD-C | 114 | 27 | 27 | 5 | 1,482 | `f13be238b440af49adb6cb0e26fec76c13451e298803a9f70ac14fbd600b26e6` |

- **Primary H1, not confirmed on A or C.** Qwen2.5-7B on-policy DPO vs SFT: `OOD-A` 60 → 66/72 (`p=0.1094`); `OOD-C` 65 → 67/114 (`p=0.6875`, CI `[-1.72, +5.17] pp`). Continuous score on `OOD-C` rose `+0.0336` (CI `[+0.0119, +0.0599]`), while the mean-gap drop (`59.42% → 47.12%`) depends on one `swv01` task (excluding it flips paired change to `+1.57 pp`).
- **N=39 format-matched contrast — did not replicate on `OOD-C`.** All arms used `--dpo-single-turn` ([Phase 6A](../../training/npu_results/phase6a/README_PHASE6A.md), `0/144` diffs cross-node): `OOD-A` 66 vs 53 (`p=0.00235`, off-policy fell below SFT `60 → 53`), `OOD-B` 62 vs 53 (`p=0.00391`), **`OOD-C` 67 vs 65 (`p=0.7266`, off-policy tied SFT `65 vs 65`)**.
- **Cross-family `Qwen3-8B` on `OOD-C`.** `78 → 83/114` (`72.81%`, `p=0.1797`, `0` froz / `0` cleanFA), beating `Qwen2.5-7B` DPO by `+16` PASS.
- **Aligned seed-42 SFT and DPO runs across A/B/C.** Qwen2.5-7B, Qwen3-8B and Llama-3.1-8B all cover the three panels. Llama passed `67 → 66/72` on A, `62 → 64/72` on B and `84 → 84/114` on C (`4W/4L`, `p=1.0`, zero FAILs). The same `yn2` rush task produced both C gap maxima (1779.66%).
- **Seed spread on OOD-A (descriptive only).** Llama went from 85.19% ± 10.24 to 90.74% ± 1.60 (`s42` mixed-source 9/13 pairs); Qwen2.5 SD widened (6.05 → 6.85) and Qwen3 mean slipped (82.41% → 81.94%).
- **Strong template baseline & `14B` collapse.** Qwen2.5-7B `v4` SFT and DPO matched `direct_v4_teacher` on all 186 tasks evaluated together (`OOD-A` `69/72`, `OOD-C` `108/114`, `177/186` PASS each). The teacher passed `249/258` across A+B+C. Recalibrated `14B c1` fell to `33 → 32/114` (`71/72` SFT FAILs = deliverable/JSON errors; `48/162 = 29.6%` `OOD-C` candidates excluded at 60s proof cap).

### Phase 7 · Sealed hidden-feedback panel (`OOD-D Hard-Feedback`)

[Phase 7](../../training/npu_results/phase7/README_PHASE7.md) ran 13 arms for **624 episodes** (576 Ascend A3 + 48 CPU) under its own [preregistration](preregistration_phase7.md) (`5268e71`). They are not part of the 5,384 in the master leaderboard.

| Panel | Tasks | Factories | Hidden worlds per factory | Episodes | Manifest SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| OOD-D | 48 | 12 (`swv06–swv17`) | 4 | 624 | `c7d4cdf76e2c467c095a2d488c084aae3d8c20c9123f185dba05aad42c931552` |

- **Construction.** Routings and durations come from JSPLIB. Due dates and the two possible material delays per factory are synthetic. The four worlds share one visible workspace, and CP-SAT proved that no schedule passes in two of them, which caps any no-feedback policy at 25%. The [source digests](../../data/phase7_source_sha256.json) have no overlap with the 77 earlier factories.
- **Training data.** Train-10 v2 has 200 SFT rows and 50 DPO pairs from the ten training factories (`val=test=ood=0`). File digests are in the [Phase 7 report](../../training/npu_results/phase7/README_PHASE7.md#design).
- **H1, trained DPO agent vs no-feedback `blind_v4` (12/48).** Supported for Qwen2.5-7B (primary) and Qwen3-8B, both `48/48` (`+75.00 pp`, 12/0 factories, `p=0.000488`). **Failed for Llama-3.1-8B**, whose DPO model passed `0/48` with no check or solve call, while its SFT model passed `48/48`. The cause has not been isolated.
- **Base → SFT → DPO.** Qwen2.5 `4 → 48 → 48`, Qwen3 `22 → 47 → 48`, Llama `1 → 48 → 0`. H1 is not evidence for DPO itself.
- **Limits.** The shuffled-feedback drop (`48 → 0` for both Qwen families) was guaranteed by the design and is not independent causal evidence. The panel has 12 factories from one source family, one training seed and several scores at the ceiling. Published files omit world labels, objective values and raw replies.

### Phase 8 · Post-hoc extensions on `OOD-D`

[Phase 8](../../training/npu_results/phase8/README_PHASE8.md) ran 8 arms for **384 episodes** on the same panel after the Phase 7 scores were known. It adds no tasks or factories, and the Phase 7 results stand.

- **Qwen2.5-14B, same recipe.** Base → SFT → DPO `0 → 48 → 48`, shuffled feedback `0/48`.
- **Llama-3.1-8B DPO fix.** A Train-10 probe traced the collapse to `args` written as a JSON array instead of an object. Two DPO reruns (`lr=5e-6`, `beta=0.2`, 1 epoch, single-turn or full-turn) each passed `48/48`, with shuffled feedback at `0/48`. They match the Llama SFT traces on all 48 tasks, so they show no gain from DPO.

## Provenance & SHA-256 Summary

Full checksums and upstream URLs are recorded in [data/DATA_SOURCES.md](../../data/DATA_SOURCES.md). On `2026-12-24`, all `18 / 18` raw instance files were re-downloaded from their upstream URLs and matched byte-for-byte.

| Source Group | Local Dir | Mirror Repository | Count | Instantiated in `tasks_v03/` (SHA-256 prefix) | Instantiated in `expert_pack/tasks_hard/` |
| :--- | :--- | :--- | ---: | :--- | :--- |
| OR-Library JSP | `data/orlib_raw/` | `tamy0612/JSPLIB` (`master`) | 15 | `abz5` (`bd8afe85d188`), `ft06` (`fee212360082`), `ft10` (`eff0a40841b2`), `la01` (`37a1de180c91`), `la02` (`dc608b07a2ce`), `la03` (`80d0b6b1fd83`), `la04` (`7e012cda44a4`), `la06` (`5b717141d149`), `orb01` (`a8cdf6a75255`) | `la05`, `la07`, `la08`, `la09`, `la10`, `orb02` |
| Brandimarte FJSP | `data/fjsp_raw/` | `SchedulingLab/fjsp-instances` (`main`, MIT) | 3 | `mk01` (`449ada8093e0`) | `mk02`, `mk03` |

---

## Ecosystem Alignment

- **`OpenDCAI/DataFlow-Agent`** (`137ded4`): Duck-typed `SandboxClientABC` adapter plus `integrations/opendcai/dataflow_agent_fix.patch` fixing 4 verified upstream bugs (`52/52` pytest pass; live PR [OpenDCAI/DataFlow-Agent#1](https://github.com/OpenDCAI/DataFlow-Agent/pull/1); see [upstream_bug_report_and_pr.md](../../integrations/opendcai/upstream_bug_report_and_pr.md)).
- **`OpenDCAI/OmniaBench`** (`788fa16`): Stdlib exporter `integrations/opendcai/export_to_omnia_v2.py` mapping tasks to taxonomy `20061` (`Manufacturing > Production Supervisor`, `split="tob"`), rubrics, and Omnia 2.0 clean-control audits (see [omnia_v2_mapping.md](../../integrations/opendcai/omnia_v2_mapping.md)).

---

## Limitations, Methodological Caveats & Licensing Notes

1. **Template-distillation framing (`v2`/`v3`/`v4`)**: SFT corpora distill a canonical pure-stdlib teacher workflow (`v4`: `242` tasks, `6` unique assistant-flow templates including self-correction). Reporting the zero-LLM **Direct Teacher Template `v4` baseline** (`15/15, 0.9921, gap 0.52%`) alongside `3B`/`7B` explicitly separates solver ceiling from LLM multi-turn workflow-execution fidelity (`0%/6.7% -> 100.0%`), while the `192`-episode Zero-Code matrix evaluates code-free reasoning.
2. **`DPO == SFT` zero marginal gain & `v2 -> v3 -> v4` progression caveat**: `v3`, `v4`, and `qwen3b` DPO tie SFT identically at greedy `temperature=0` (`0/15` diffs); `v2` demonstrates `+13.33 pp` DPO lift (`10/15 -> 12/15`) with a `mk03_triple_cascade` regression trade-off (`PARTIAL 3943 -> FAIL`), and `v4` DPO used `lora_r=16` (`161.5 MB` `adapter_model.safetensors`) to fit `64 GB` HBM. Furthermore, `v2 -> v3 -> v4` is an iterative teacher-template and data-scale progression (not an isolated single-factor causal ablation): `Base` ran `max_steps=10` vs `12` for SFT/DPO, and `v4` was designed after inspecting `v3` Unseen-15 diagnostics (zero Train/Val/Test factory overlap, reused dev-eval suite; Strict Test-11 is reported separately).
3. **Qwen3-8B template sensitivity.** The Phase 1 SFT diagnostic stopped at 0/2. After template alignment the 45 full-run Phase 2 episodes showed 0 visible `<think>` leaks and 0 context truncations. DPO traces lack raw generation counters.
4. **Upstream `JSPLIB` license gap**: As documented in [data/DATA_SOURCES.md](../../data/DATA_SOURCES.md), `tamy0612/JSPLIB` has **no `LICENSE` file at its repository root (HTTP 404)**, so no explicit upstream license is recorded for the 15 OR-Library JSP raw files. The `ReschedBench` codebase, verifier, exporters, and scaffolding are released under **Apache-2.0** ([LICENSE](../../LICENSE)); the 3 Brandimarte FJSP files from `SchedulingLab/fjsp-instances` carry the **MIT License** (Copyright (c) 2022 SchedulingLab).
5. **Synthetic operational metadata**: Public instances supply only job routings and durations; due dates, weights, dispatch deadline slots, penalties, inventory lots, maintenance logs, and disruption events are programmatically synthesized.
6. **Frozen benchmark cap vs exact audit (`v04_mk03_fjsp_triple_cascade`) & informational note**: `expert_pack/tasks_hard/` stays frozen with its `7.67s` (`det_time=1.35`) `FEASIBLE` ref `3178` alongside the read-only `10.72s` exact audit `J*=3057` (`OPTIMAL`). On `v03_la01_order_scope_change`, cancelling `J09` leaves the remaining baseline prefix optimal with `0` moved ops (informational note in [cleanroom_audit_report.md](../../analysis/outputs/cleanroom_audit_report.md)).
