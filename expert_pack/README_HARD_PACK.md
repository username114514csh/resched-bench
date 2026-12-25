# ReschedBench-Hard (`Expert-Tier Stress Pack v0.4`)

> **Track 8.1 (`ModelScope AIHT 2027`)** — Strictly isolated under `expert_pack/` | **12 Expert-Tier Tasks** | **8 Unused Raw Factories** | **0% Overlap with `tasks_v03/` & `tasks/`**

## Why `ReschedBench-Hard` Exists

In `analysis/outputs/heuristic_zoo_leaderboard.md`, our non-cheating `SimulatedAnnealingBaseline` (1.5s budget) already achieved **90.3% PASS (28/31, avg gap 2.33%)** across the existing `tasks/` + `tasks_v03/` benchmark — leaving little headroom to distinguish frontier LLMs, SFT/DPO-trained reasoning agents, and lightweight local search. Meanwhile, **8 larger and more flexible raw benchmark instances** sat unused in `data/`: `la05`, `la07`, `la08`, `la09`, `la10`, `orb02`, `mk02`, and `mk03`.

`ReschedBench-Hard` converts those 8 unused instances into **12 genuinely hard industrial rescheduling tasks** (`expert_pack/tasks_hard/`) calibrated on the **exact same `pass_gap_pct = 10.0%` verifier** (`resched_bench.verifier.verify_workspace`), dropping `SimulatedAnnealingBaseline` from **90.3% PASS down to 33.3% PASS (20.0% on disrupted tasks)** — opening **+66.7 pp overall headroom (+80.0 pp disrupted headroom)** below the OR-Tools CP-SAT reference.

## Four Industrial Stress Pillars

1. **Tight Vessel Cut-Off Cliffs (`cliff_cutoff`, 3 tasks)**: Priority LC export orders sit on knife-edge vessel cut-offs with steep nonlinear rollover step penalties; naive right-shift smashes through multiple cliffs while coordinated preemption/left-shifting rescues them.
2. **Double/Triple Compound Cascades (`triple_cascade`, 4 tasks)**: Simultaneous dual machine blackouts (`SUPERSEDED` + `CONFIRMED` logs), 2–3 customs-delayed material lots (`inventory_lots.csv` overrides preliminary notice ETAs), urgent 3-operation `J_RUSH` insertions, and order cancellations with advanced cliffs.
3. **Large FJSP Routing Contention (`fjsp_routing`, 3 tasks)**: Flexible Brandimarte shops (`mk02`: 10×6, 58 ops, avg 4.10 machines/op; `mk03`: 15×8, 150 ops, avg 3.01 machines/op) under dual peak blackouts, rush insertions, and triple cascades where order-preserving right-shift fails catastrophically (`236%–970%` gap).
4. **Hard Clean-Control Decoys (`hard_clean_decoy`, 2 tasks)**: Alarming multi-alert escalation notices featuring `CANCELLED`/`SUPERSEDED`/`ADVISORY` maintenance entries overlapping active ops, an **in-horizon `CONFIRMED` window fitting strictly inside an idle gap**, `DELAYED`-status material lots whose authoritative `eta_time` still meets `baseline_start`, and tight vessel cut-offs — **zero real conflict (`J* = 0`)** once cross-checked against authoritative workspace tables.

## Summary Table of the 12 Expert-Tier Tasks

| Task ID | Factory | Type (J×M, Ops) | Unfrozen | Pillar | Scenario | Diff Score (Tier) | `J*` (Status / Wall) | SA Gap% | RightShift Gap% |
| :--- | :--- | :---: | ---: | :--- | :--- | :---: | :---: | ---: | ---: |
| `v04_la07_cliff_breakdown` | `la07` | JSP (15×5, 75) | 48 | `cliff_cutoff` | `machine_breakdown` | **66.9** (Extreme) | `7585` (OPT / 1.64s) | 3.1% | 129.8% |
| `v04_la08_cliff_rush` | `la08` | JSP (15×5, 75) | 42 | `cliff_cutoff` | `export_rush_order` | **71.1** (Extreme) | `5499` (OPT / 2.21s) | **64.8%** | 407.8% |
| `v04_orb02_cliff_scope_change` | `orb02` | JSP (10×10, 100) | 67 | `cliff_cutoff` | `order_scope_change` | **74.0** (Extreme) | `5368` (OPT / 2.49s) | **40.3%** | 173.2% |
| `v04_la05_triple_cascade` | `la05` | JSP (10×5, 50) | 33 | `triple_cascade` | `compound_cascade` | **69.6** (Extreme) | `9843` (OPT / 3.46s) | 9.2% | 55.3% |
| `v04_la09_material_blackout_cascade` | `la09` | JSP (15×5, 75) | 39 | `triple_cascade` | `material_delay` | **66.7** (Extreme) | `4542` (OPT / 0.97s) | **35.1%** | 352.5% |
| `v04_la10_triple_cascade` | `la10` | JSP (15×5, 75) | 38 | `triple_cascade` | `compound_cascade` | **75.1** (Extreme) | `8850` (OPT / 2.15s) | **16.0%** | 186.0% |
| `v04_orb02_triple_cascade` | `orb02` | JSP (10×10, 100) | 53 | `triple_cascade` | `compound_cascade` | **80.5** (Extreme) | `10526` (OPT / 2.37s) | **20.1%** | 120.3% |
| `v04_mk02_fjsp_cliff_breakdown` | `mk02` | FJSP (10×6, 58) | 38 | `fjsp_routing` | `machine_breakdown` | **74.3** (Extreme) | `324` (OPT / 2.13s) | **21.3%** | 970.4% |
| `v04_mk03_fjsp_routing_rush` | `mk03` | FJSP (15×8, 150) | 64 | `fjsp_routing` | `export_rush_order` | **84.5** (Extreme) | `2469` (OPT / 2.51s) | **21.1%** | 415.3% |
| `v04_mk03_fjsp_triple_cascade` | `mk03` | FJSP (15×8, 150) | 59 | `fjsp_routing` | `compound_cascade` | **95.8** (Extreme) | `3178` (FEAS 9.8% / 7.67s) | **13.8%** | 235.9% |
| `v04_la05_clean_decoy` | `la05` | JSP/CC (10×5, 50) | 32 | `hard_clean_decoy` | `clean_no_conflict` | **39.0** (Medium) | `0` (OPT / 0.02s) | 0.0% | 0.0% |
| `v04_mk02_fjsp_clean_decoy` | `mk02` | FJSP/CC (10×6, 58) | 38 | `hard_clean_decoy` | `clean_no_conflict` | **48.6** (Hard) | `0` (OPT / 0.13s) | 0.0% | 0.0% |

- **Mean structural difficulty**: **70.5** (range `39.0–95.8`; **10 Extreme**, **1 Hard**, **1 Medium** vs `46.6` mean across the existing 31 tasks).
- **Reference quality**: **11/12 proven `OPTIMAL` (`0.0%` gap)**, 1/12 tight `9.8%` proven gap on 150-op FJSP triple cascade (`avg_wall = 2.31s`, `max_wall = 7.67s`, full pack builds deterministically in `54.1s`).
- **Calibration & Clean-Room**: **12/12 pass 5/5 canonical `calibrate_task` fixtures (60/60)**, **0 machine overlaps / 0 precedence violations** in every `baseline_schedule.csv`, and **0 `private_eval` leaks** across all `public_workspace/` files.

## Zero-Overlap Factory Audit vs `tasks_v03/`

| Suite | Source Factories | Count | Overlap with `ReschedBench-Hard` (Factory / SHA-256) |
| :--- | :--- | ---: | :---: |
| `tasks/` (legacy) | `ft06`, `la01`, `la02` | 3 | **0 / 0** |
| `tasks_v03/` (standard) | `abz5`, `ft06`, `ft10`, `la01`, `la02`, `la03`, `la04`, `la06`, `mk01`, `orb01` | 10 | **0 / 0** |
| **`expert_pack/tasks_hard/` (v0.4)** | **`la05`, `la07`, `la08`, `la09`, `la10`, `orb02`, `mk02`, `mk03`** | **8** | **Strictly Disjoint (Held-Out Stress Set)** |

## Headroom Ladder Results (`expert_pack/outputs/hard_headroom_report.md`)

All 4 classical baselines are strictly non-cheating (zero `ortools` imports; read strictly from hermetic `TaskWorkspace` copies of `public_workspace/`; evaluated via `resched_bench.verifier.verify_workspace` post-solve):

| Tier | Solver | Legacy+v0.3 (31) PASS | `ReschedBench-Hard` (12) PASS | Disrupted-10 PASS | Avg Score | Disrupted Avg Gap | Disrupted Med Gap | Clean FA |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Oracle* | `OR-Tools CP-SAT` | 100.0% | **100.0% (12/12)** | **100.0% (10/10)** | **1.0000** | **0.0%** | **0.0%** | 0.0% |
| #1 | `SimulatedAnnealingBaseline` (1.5s) | 90.3% | **33.3% (4/12)** | **20.0% (2/10)** | **0.8282** | **24.5%** | **20.6%** | 0.0% |
| #2 | `EDDDispatchBaseline` | 22.6% | **16.7% (2/12)** | **0.0% (0/10)** | 0.4781 | 274.8% | 227.9% | 0.0% |
| #3 | `RightShiftBaseline` | 38.7% | **16.7% (2/12)** | **0.0% (0/10)** | 0.4751 | 304.6% | 211.0% | 0.0% |
| #4 | `SPTBottleneckBaseline` | 19.4% | **16.7% (2/12)** | **0.0% (0/10)** | 0.4607 | 261.8% | 202.2% | 0.0% |

**Key takeaway**: Clear 3-tier separation is achieved across all disrupted tasks — simple dispatch (`0/10 PASS`, `262%–305%` avg gap, score `~0.47`) << local search SA (`2/10 PASS`, `24.5%` avg gap, score `0.83`) << OR-Tools optimal (`10/10 PASS`, `0.0%` gap, score `1.00`). No classical baseline beats the OR-Tools reference on any task.

## Reproduction Commands

```bash
python expert_pack/build_hard_pack.py
python expert_pack/eval_hard_headroom.py
pytest expert_pack/test_expert_pack.py -v
```
