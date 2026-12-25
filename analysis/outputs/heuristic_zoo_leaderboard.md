# ReschedBench Baseline Difficulty Ladder (Non-Cheating Heuristic Zoo)

> Tasks evaluated: **31** (`tasks/` + `tasks_v03/`) | Solvers: **4** | SA budget: `1.5s`/task (seed `2027`)
> Strict isolation: zero `ortools` imports in any solver; every solver reads strictly from a hermetic `TaskWorkspace` copy of `public_workspace/`.

## Overall Leaderboard

| Rank | Solver | PASS | PARTIAL | FAIL | Feasible | Frozen Viol | Clean FA | Avg Score | Avg Gap (%) | Med Gap (%) | Avg Time (ms) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `SimulatedAnnealingBaseline` | 90.3% (28) | 9.7% (3) | 0.0% (0) | 100.0% | 0.0% | 0.0% | **0.9698** | 2.54% | 0.00% | 1214.4 |
| 2 | `RightShiftBaseline` | 38.7% (12) | 61.3% (19) | 0.0% (0) | 100.0% | 0.0% | 0.0% | **0.6977** | 88.13% | 45.44% | 4.8 |
| 3 | `EDDDispatchBaseline` | 22.6% (7) | 77.4% (24) | 0.0% (0) | 100.0% | 0.0% | 0.0% | **0.4921** | 330.45% | 249.83% | 4.3 |
| 4 | `SPTBottleneckBaseline` | 19.4% (6) | 80.7% (25) | 0.0% (0) | 100.0% | 0.0% | 0.0% | **0.4532** | 415.48% | 291.74% | 4.6 |

## Suite Breakdown: `tasks` (7 tasks)

| Solver | PASS | PARTIAL | FAIL | Frozen Viol | Clean FA | Avg Score | Avg Gap (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SimulatedAnnealingBaseline` | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.9977 | 0.15% |
| `RightShiftBaseline` | 42.9% | 57.1% | 0.0% | 0.0% | 0.0% | 0.6512 | 117.87% |
| `EDDDispatchBaseline` | 42.9% | 57.1% | 0.0% | 0.0% | 0.0% | 0.5956 | 453.30% |
| `SPTBottleneckBaseline` | 28.6% | 71.4% | 0.0% | 0.0% | 0.0% | 0.4924 | 515.37% |

## Suite Breakdown: `tasks_v03` (24 tasks)

| Solver | PASS | PARTIAL | FAIL | Frozen Viol | Clean FA | Avg Score | Avg Gap (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SimulatedAnnealingBaseline` | 87.5% | 12.5% | 0.0% | 0.0% | 0.0% | 0.9616 | 3.23% |
| `RightShiftBaseline` | 37.5% | 62.5% | 0.0% | 0.0% | 0.0% | 0.7113 | 79.46% |
| `EDDDispatchBaseline` | 16.7% | 83.3% | 0.0% | 0.0% | 0.0% | 0.4620 | 294.62% |
| `SPTBottleneckBaseline` | 16.7% | 83.3% | 0.0% | 0.0% | 0.0% | 0.4418 | 386.35% |

## Scenario Matrix (PASS Rate / Avg Gap %)

| Scenario | `SimulatedAnnealingBaseline` | `RightShiftBaseline` | `EDDDispatchBaseline` | `SPTBottleneckBaseline` |
| :--- | :---: | :---: | :---: | :---: |
| `clean_no_conflict` | 100% / 0.0% | 100% / 0.0% | 100% / 0.0% | 100% / 0.0% |
| `compound_cascade` | 75% / 3.3% | 0% / 81.3% | 0% / 105.9% | 0% / 190.0% |
| `export_rush_order` | 80% / 6.3% | 20% / 69.9% | 0% / 257.2% | 0% / 320.7% |
| `machine_breakdown` | 100% / 1.3% | 29% / 78.2% | 0% / 532.3% | 0% / 557.8% |
| `material_delay` | 80% / 5.0% | 0% / 299.0% | 20% / 323.7% | 0% / 456.4% |
| `order_scope_change` | 100% / 0.0% | 75% / 3.7% | 0% / 797.4% | 0% / 1082.6% |

## Per-Task Verdicts (Verdict / J / Gap%)

| Task ID | J* | `SimulatedAnnealingBaseline` | `RightShiftBaseline` | `EDDDispatchBaseline` | `SPTBottleneckBaseline` |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `ft06_breakdown` | 29 | PASS (29, 0.0%) | PARTIAL (116, 300.0%) | PARTIAL (266, 817.2%) | PARTIAL (270, 831.0%) |
| `ft06_clean_control` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `ft06_export_rush` | 68 | PASS (68, 0.0%) | PARTIAL (160, 135.3%) | PARTIAL (271, 298.5%) | PARTIAL (330, 385.3%) |
| `ft06_material_delay` | 64 | PASS (64, 0.0%) | PARTIAL (268, 318.8%) | PASS (64, 0.0%) | PARTIAL (265, 314.1%) |
| `la01_breakdown` | 254 | PASS (254, 0.0%) | PARTIAL (423, 66.5%) | PARTIAL (4713, 1755.5%) | PARTIAL (4389, 1628.0%) |
| `la01_clean_control` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `la02_machine_breakdown` | 1044 | PASS (1055, 1.1%) | PASS (1091, 4.5%) | PARTIAL (4195, 301.8%) | PARTIAL (5734, 449.2%) |
| `v03_abz5_export_rush_order` | 2458 | PARTIAL (3014, 22.6%) | PARTIAL (3575, 45.4%) | PARTIAL (8670, 252.7%) | PARTIAL (14586, 493.4%) |
| `v03_abz5_material_delay` | 1539 | PASS (1539, 0.0%) | PARTIAL (9436, 513.1%) | PARTIAL (8196, 432.6%) | PARTIAL (13127, 753.0%) |
| `v03_ft06_clean_no_conflict` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v03_ft06_compound_cascade` | 231 | PASS (231, 0.0%) | PARTIAL (368, 59.3%) | PARTIAL (411, 77.9%) | PARTIAL (453, 96.1%) |
| `v03_ft06_export_rush_order` | 190 | PASS (190, 0.0%) | PASS (190, 0.0%) | PARTIAL (435, 128.9%) | PARTIAL (398, 109.5%) |
| `v03_ft06_material_delay` | 133 | PASS (133, 0.0%) | PARTIAL (278, 109.0%) | PARTIAL (349, 162.4%) | PARTIAL (311, 133.8%) |
| `v03_ft10_clean_no_conflict` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v03_ft10_machine_breakdown` | 2540 | PASS (2742, 8.0%) | PARTIAL (4597, 81.0%) | PARTIAL (10469, 312.2%) | PARTIAL (8038, 216.5%) |
| `v03_la01_compound_cascade` | 2428 | PASS (2428, 0.0%) | PARTIAL (5161, 112.6%) | PARTIAL (5726, 135.8%) | PARTIAL (8182, 237.0%) |
| `v03_la01_machine_breakdown` | 1162 | PASS (1162, 0.0%) | PASS (1162, 0.0%) | PARTIAL (4065, 249.8%) | PARTIAL (5786, 397.9%) |
| `v03_la01_order_scope_change` | 366 | PASS (366, 0.0%) | PASS (366, 0.0%) | PARTIAL (3764, 928.4%) | PARTIAL (4593, 1154.9%) |
| `v03_la02_export_rush_order` | 1312 | PASS (1312, 0.0%) | PARTIAL (2754, 109.9%) | PARTIAL (5483, 317.9%) | PARTIAL (5524, 321.0%) |
| `v03_la02_material_delay` | 561 | PARTIAL (657, 17.1%) | PARTIAL (2205, 293.0%) | PARTIAL (4589, 718.0%) | PARTIAL (4989, 789.3%) |
| `v03_la03_clean_no_conflict` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v03_la03_compound_cascade` | 1851 | PARTIAL (2096, 13.2%) | PARTIAL (2488, 34.4%) | PARTIAL (3367, 81.9%) | PARTIAL (5671, 206.4%) |
| `v03_la04_clean_no_conflict` | 0 | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) | PASS (0, 0.0%) |
| `v03_la04_material_delay` | 1150 | PASS (1241, 7.9%) | PARTIAL (4154, 261.2%) | PARTIAL (4662, 305.4%) | PARTIAL (4505, 291.7%) |
| `v03_la04_order_scope_change` | 435 | PASS (435, 0.0%) | PASS (435, 0.0%) | PARTIAL (2259, 419.3%) | PARTIAL (3309, 660.7%) |
| `v03_la06_export_rush_order` | 2051 | PASS (2230, 8.7%) | PARTIAL (3263, 59.1%) | PARTIAL (7957, 288.0%) | PARTIAL (8085, 294.2%) |
| `v03_la06_machine_breakdown` | 2442 | PASS (2442, 0.0%) | PARTIAL (3952, 61.8%) | PARTIAL (7156, 193.0%) | PARTIAL (9211, 277.2%) |
| `v03_mk01_machine_breakdown` | 207 | PASS (207, 0.0%) | PARTIAL (276, 33.3%) | PARTIAL (407, 96.6%) | PARTIAL (424, 104.8%) |
| `v03_mk01_order_scope_change` | 14 | PASS (14, 0.0%) | PASS (14, 0.0%) | PARTIAL (136, 871.4%) | PARTIAL (250, 1685.7%) |
| `v03_orb01_compound_cascade` | 3213 | PASS (3215, 0.1%) | PARTIAL (7038, 119.0%) | PARTIAL (7327, 128.0%) | PARTIAL (10293, 220.4%) |
| `v03_orb01_order_scope_change` | 588 | PASS (588, 0.0%) | PARTIAL (674, 14.6%) | PARTIAL (6294, 970.4%) | PARTIAL (5462, 828.9%) |
