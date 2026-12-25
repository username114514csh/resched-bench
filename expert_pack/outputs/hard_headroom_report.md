# ReschedBench-Hard (v0.4) Headroom Evaluation Report

> Tasks evaluated: **12** (`expert_pack/tasks_hard/`) | Non-cheating baselines: **4** | SA budget: `1.5s`/task (seed `2027`)
> Mean structural difficulty: **70.5** (range `39.0`–`95.8`, **10 Extreme**, **1 Hard**)
> Headroom above `SimulatedAnnealingBaseline`: **+41.7 pp** overall (**+50.0 pp** on the 10 disrupted tasks)

## Overall Headroom Ladder (Simple Dispatch vs SA vs OR-Tools Oracle)

| Tier / Rank | Solver | All-12 PASS | Disrupted-10 PASS | All Avg Score | Disrupted Avg Score | Disrupted Avg Gap | Disrupted Med Gap | Feasible | Frz Viol | Clean FA | Avg ms |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Oracle* | `OR-Tools CP-SAT (Oracle Reference)` | **100.0% (12/12)** | **100.0% (10/10)** | **1.0000** | **1.0000** | **0.00%** | **0.00%** | 100.0% | 0.0% | 0.0% | 2313 |
| #1 | `SimulatedAnnealingBaseline` | 58.3% (7/12) | 50.0% (5/10) | **0.8228** | 0.7873 | 38.2% | 12.9% | 100.0% | 0.0% | 0.0% | 1256.6 |
| #2 | `EDDDispatchBaseline` | 16.7% (2/12) | 0.0% (0/10) | **0.4781** | 0.3737 | 274.8% | 227.9% | 100.0% | 0.0% | 0.0% | 6.0 |
| #3 | `RightShiftBaseline` | 16.7% (2/12) | 0.0% (0/10) | **0.4751** | 0.3701 | 304.6% | 211.0% | 100.0% | 0.0% | 0.0% | 6.9 |
| #4 | `SPTBottleneckBaseline` | 16.7% (2/12) | 0.0% (0/10) | **0.4607** | 0.3528 | 261.8% | 202.2% | 100.0% | 0.0% | 0.0% | 6.8 |

## Difficulty Progression: Current 31 Tasks vs `ReschedBench-Hard` (12 Tasks)

| Solver | Legacy+v0.3 (31) PASS / Gap | `tasks_v03` (24) PASS / Gap | `ReschedBench-Hard` (12) PASS / Disrupted Gap | Headroom Created |
| :--- | :---: | :---: | :---: | :---: |
| `SimulatedAnnealingBaseline` | 90.3% / 2.5% | 87.5% / 3.2% | **58.3% / 38.2%** | **+32.0 pp harder** |
| `EDDDispatchBaseline` | 22.6% / 330.4% | 16.7% / 294.6% | **16.7% / 274.8%** | **+5.9 pp harder** |
| `RightShiftBaseline` | 38.7% / 88.1% | 37.5% / 79.5% | **16.7% / 304.6%** | **+22.0 pp harder** |
| `SPTBottleneckBaseline` | 19.4% / 415.5% | 16.7% / 386.4% | **16.7% / 261.8%** | **+2.7 pp harder** |

## Stress-Pillar Breakdown (PASS Count / Avg Gap %)

| Stress Pillar | Tasks | `SimulatedAnnealingBaseline` | `EDDDispatchBaseline` | `RightShiftBaseline` | `SPTBottleneckBaseline` |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **Tight Vessel Cut-Off Cliffs** (`cliff_cutoff`) | 3 | 1/3 (34.6%) | 0/3 (241.3%) | 0/3 (236.9%) | 0/3 (317.9%) |
| **Double/Triple Compound Cascades** (`triple_cascade`) | 4 | 3/4 (6.3%) | 0/4 (137.4%) | 0/4 (178.5%) | 0/4 (164.8%) |
| **Large FJSP Routing Contention** (`fjsp_routing`) | 3 | 1/3 (84.3%) | 0/3 (491.4%) | 0/3 (540.5%) | 0/3 (334.9%) |
| **Hard Clean-Control Decoys** (`hard_clean_decoy`) | 2 | 2/2 (0.0%) | 2/2 (0.0%) | 2/2 (0.0%) | 2/2 (0.0%) |

## Per-Task Verdicts (Verdict / J / Gap%)

| Task ID | Fac | Pillar | Diff | J* (Status) | `SimulatedAnnealingBaseline` | `EDDDispatchBaseline` | `RightShiftBaseline` | `SPTBottleneckBaseline` |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| `v04_la05_clean_decoy` | `la05` | `hard_clean_decoy` | 39.0 | 0 (OPT) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v04_la05_triple_cascade` | `la05` | `triple_cascade` | 69.6 | 9843 (OPT) | PARTIAL (11565, 17.5%) | PARTIAL (13933, 41.5%) | PARTIAL (15282, 55.3%) | PARTIAL (20707, 110.4%) |
| `v04_la07_cliff_breakdown` | `la07` | `cliff_cutoff` | 66.9 | 7585 (OPT) | PASS (7818, 3.1%) | PARTIAL (25070, 230.5%) | PARTIAL (17433, 129.8%) | PARTIAL (24902, 228.3%) |
| `v04_la08_cliff_rush` | `la08` | `cliff_cutoff` | 71.1 | 5499 (OPT) | PARTIAL (9805, 78.3%) | PARTIAL (16694, 203.6%) | PARTIAL (27923, 407.8%) | PARTIAL (28848, 424.6%) |
| `v04_la09_material_blackout_cascade` | `la09` | `triple_cascade` | 66.7 | 4542 (OPT) | PASS (4687, 3.2%) | PARTIAL (14770, 225.2%) | PARTIAL (20552, 352.5%) | PARTIAL (17741, 290.6%) |
| `v04_la10_triple_cascade` | `la10` | `triple_cascade` | 75.1 | 8850 (OPT) | PASS (8912, 0.7%) | PARTIAL (19347, 118.6%) | PARTIAL (25314, 186.0%) | PARTIAL (19424, 119.5%) |
| `v04_mk02_fjsp_clean_decoy` | `mk02` | `hard_clean_decoy` | 48.6 | 0 (OPT) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v04_mk02_fjsp_cliff_breakdown` | `mk02` | `fjsp_routing` | 74.3 | 324 (OPT) | PARTIAL (932, 187.7%) | PARTIAL (2799, 763.9%) | PARTIAL (3468, 970.4%) | PARTIAL (2478, 664.8%) |
| `v04_mk03_fjsp_routing_rush` | `mk03` | `fjsp_routing` | 84.5 | 2469 (OPT) | PASS (2672, 8.2%) | PARTIAL (13099, 430.5%) | PARTIAL (12722, 415.3%) | PARTIAL (6818, 176.1%) |
| `v04_mk03_fjsp_triple_cascade` | `mk03` | `fjsp_routing` | 95.8 | 3178 (FEAS 10%) | PARTIAL (4990, 57.0%) | PARTIAL (12072, 279.9%) | PARTIAL (10675, 235.9%) | PARTIAL (8384, 163.8%) |
| `v04_orb02_cliff_scope_change` | `orb02` | `cliff_cutoff` | 74.0 | 5368 (OPT) | PARTIAL (6566, 22.3%) | PARTIAL (20929, 289.9%) | PARTIAL (14666, 173.2%) | PARTIAL (21510, 300.7%) |
| `v04_orb02_triple_cascade` | `orb02` | `triple_cascade` | 80.5 | 10526 (OPT) | PASS (10910, 3.6%) | PARTIAL (27830, 164.4%) | PARTIAL (23187, 120.3%) | PARTIAL (25138, 138.8%) |
