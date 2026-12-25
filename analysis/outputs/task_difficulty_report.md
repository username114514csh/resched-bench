# ReschedBench Task Difficulty Report

> Formula: `difficulty_score = scale(0..25) + flexibility(0..12) + coupling(0..18) + disruption_complexity(0..25) + tightness_and_churn(0..20); Tiers: Easy < 30, Medium [30, 48), Hard [48, 66), Extreme >= 66.`

## Overview

| Metric | Value |
| :--- | ---: |
| Total tasks profiled | 31 |
| Legacy (`tasks/`) / Coupled (`tasks_v03/`) | 7 / 24 |
| Unique source factories | 10 |
| JSP / FJSP tasks | 29 / 2 |
| Clean-control tasks | 6 |
| Proven optimal (`OPTIMAL`) | 31 / 31 |
| Score (min / med / mean / max) | 10.3 / 48.2 / 46.6 / 75.1 |

## Tier Distribution

| Tier | Count | Share |
| :--- | ---: | ---: |
| Easy | 7 | 22.6% |
| Medium | 8 | 25.8% |
| Hard | 13 | 41.9% |
| Extreme | 3 | 9.7% |

## By Scenario

| Scenario | Tasks | Avg Score | Avg Ops | Avg Frozen | Avg Cliff Density | Avg J* | Tiers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `clean_no_conflict` | 6 | 28.9 | 53.7 | 0.39 | 0.34 | 0.0 | Medium:3, Easy:3 |
| `compound_cascade` | 4 | 63.1 | 60.0 | 0.42 | 0.68 | 1930.8 | Extreme:1, Hard:3 |
| `export_rush_order` | 5 | 50.9 | 61.4 | 0.44 | 0.46 | 1215.8 | Extreme:1, Hard:2, Medium:1, Easy:1 |
| `machine_breakdown` | 7 | 47.2 | 59.4 | 0.46 | 0.41 | 1096.9 | Extreme:1, Hard:3, Medium:1, Easy:2 |
| `material_delay` | 5 | 44.8 | 54.4 | 0.42 | 0.34 | 689.4 | Hard:3, Medium:1, Easy:1 |
| `order_scope_change` | 4 | 52.9 | 58.5 | 0.49 | 0.64 | 350.8 | Hard:2, Medium:2 |

## Per-Task Profile (Sorted by Difficulty Score Descending)

| Task ID | Suite | Fac | Type | Scenario | J×M (Ops) | Frozen | Base J | J* | Δ(J*-Base) | Cliff Dens | Min Slot Slack | Moved/Unfrz | Score | Tier |
| :--- | :--- | :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v03_orb01_compound_cascade` | `tasks_v03` | `orb01` | JSP | `compound_cascade` | 10×10 (100) | 0.51 | 0 | 3213 | +3213 | 0.70 | 10 | 23/49 | **75.1** | **Extreme** |
| `v03_mk01_machine_breakdown` | `tasks_v03` | `mk01` | FJSP | `machine_breakdown` | 10×6 (55) | 0.60 | 0 | 207 | +207 | 0.80 | 1 | 10/22 | **67.7** | **Extreme** |
| `v03_la06_export_rush_order` | `tasks_v03` | `la06` | JSP | `export_rush_order` | 15×5 (77) | 0.55 | 3263 | 2051 | -1212 | 0.56 | 13 | 22/34 | **66.9** | **Extreme** |
| `v03_abz5_export_rush_order` | `tasks_v03` | `abz5` | JSP | `export_rush_order` | 10×10 (102) | 0.51 | 3575 | 2458 | -1117 | 0.55 | 18 | 13/49 | **65.5** | **Hard** |
| `v03_ft10_machine_breakdown` | `tasks_v03` | `ft10` | JSP | `machine_breakdown` | 10×10 (100) | 0.46 | 0 | 2540 | +2540 | 0.50 | 15 | 14/54 | **63.2** | **Hard** |
| `v03_la01_compound_cascade` | `tasks_v03` | `la01` | JSP | `compound_cascade` | 10×5 (52) | 0.40 | 2075 | 2428 | +353 | 0.73 | 12 | 12/30 | **62.6** | **Hard** |
| `v03_la06_machine_breakdown` | `tasks_v03` | `la06` | JSP | `machine_breakdown` | 15×5 (75) | 0.55 | 0 | 2442 | +2442 | 0.73 | 7 | 14/34 | **61.7** | **Hard** |
| `v03_mk01_order_scope_change` | `tasks_v03` | `mk01` | FJSP | `order_scope_change` | 10×6 (51) | 0.60 | 14 | 14 | +0 | 0.89 | -4 | 0/22 | **61.3** | **Hard** |
| `v03_la03_compound_cascade` | `tasks_v03` | `la03` | JSP | `compound_cascade` | 10×5 (52) | 0.42 | 1725 | 1851 | +126 | 0.45 | 8 | 11/29 | **60.8** | **Hard** |
| `v03_abz5_material_delay` | `tasks_v03` | `abz5` | JSP | `material_delay` | 10×10 (100) | 0.51 | 0 | 1539 | +1539 | 0.30 | 16 | 11/49 | **59.6** | **Hard** |
| `v03_orb01_order_scope_change` | `tasks_v03` | `orb01` | JSP | `order_scope_change` | 10×10 (90) | 0.51 | 674 | 588 | -86 | 0.56 | -168 | 1/49 | **58.1** | **Hard** |
| `v03_ft06_compound_cascade` | `tasks_v03` | `ft06` | JSP | `compound_cascade` | 6×6 (36) | 0.33 | 0 | 231 | +231 | 0.83 | 2 | 6/24 | **53.8** | **Hard** |
| `v03_la02_export_rush_order` | `tasks_v03` | `la02` | JSP | `export_rush_order` | 10×5 (52) | 0.48 | 2754 | 1312 | -1442 | 0.64 | 5 | 9/26 | **53.4** | **Hard** |
| `v03_la04_material_delay` | `tasks_v03` | `la04` | JSP | `material_delay` | 10×5 (50) | 0.44 | 0 | 1150 | +1150 | 0.40 | 9 | 13/28 | **50.8** | **Hard** |
| `v03_la01_machine_breakdown` | `tasks_v03` | `la01` | JSP | `machine_breakdown` | 10×5 (50) | 0.40 | 0 | 1162 | +1162 | 0.80 | 10 | 6/30 | **49.8** | **Hard** |
| `v03_la02_material_delay` | `tasks_v03` | `la02` | JSP | `material_delay` | 10×5 (50) | 0.48 | 0 | 561 | +561 | 0.50 | 10 | 10/26 | **48.2** | **Hard** |
| `v03_ft10_clean_no_conflict` | `tasks_v03` | `ft10` | JSP/CC | `clean_no_conflict` | 10×10 (100) | 0.46 | 0 | 0 | +0 | 0.40 | 19 | 0/54 | **47.0** | **Medium** |
| `v03_la01_order_scope_change` | `tasks_v03` | `la01` | JSP | `order_scope_change` | 10×5 (47) | 0.40 | 366 | 366 | +0 | 0.67 | -83 | 0/30 | **46.6** | **Medium** |
| `v03_la04_order_scope_change` | `tasks_v03` | `la04` | JSP | `order_scope_change` | 10×5 (46) | 0.44 | 435 | 435 | +0 | 0.44 | -57 | 0/28 | **45.5** | **Medium** |
| `v03_ft06_material_delay` | `tasks_v03` | `ft06` | JSP | `material_delay` | 6×6 (36) | 0.33 | 0 | 133 | +133 | 0.50 | 1 | 3/24 | **40.2** | **Medium** |
| `v03_ft06_export_rush_order` | `tasks_v03` | `ft06` | JSP | `export_rush_order` | 6×6 (38) | 0.33 | 190 | 190 | +0 | 0.57 | 1 | 0/24 | **40.0** | **Medium** |
| `la02_machine_breakdown` | `tasks` | `la02` | JSP | `machine_breakdown` | 10×5 (50) | 0.48 | 0 | 1044 | +1044 | 0.00 | - | 15/26 | **37.7** | **Medium** |
| `v03_la03_clean_no_conflict` | `tasks_v03` | `la03` | JSP/CC | `clean_no_conflict` | 10×5 (50) | 0.36 | 0 | 0 | +0 | 0.60 | 8 | 0/32 | **35.6** | **Medium** |
| `v03_la04_clean_no_conflict` | `tasks_v03` | `la04` | JSP/CC | `clean_no_conflict` | 10×5 (50) | 0.44 | 0 | 0 | +0 | 0.40 | 10 | 0/28 | **35.1** | **Medium** |
| `v03_ft06_clean_no_conflict` | `tasks_v03` | `ft06` | JSP/CC | `clean_no_conflict` | 6×6 (36) | 0.33 | 0 | 0 | +0 | 0.67 | 1 | 0/24 | **29.0** | **Easy** |
| `ft06_export_rush` | `tasks` | `ft06` | JSP | `export_rush_order` | 6×6 (38) | 0.33 | 160 | 68 | -92 | 0.00 | - | 6/24 | **28.5** | **Easy** |
| `la01_breakdown` | `tasks` | `la01` | JSP | `machine_breakdown` | 10×5 (50) | 0.40 | 0 | 254 | +254 | 0.00 | - | 4/30 | **28.3** | **Easy** |
| `ft06_material_delay` | `tasks` | `ft06` | JSP | `material_delay` | 6×6 (36) | 0.33 | 0 | 64 | +64 | 0.00 | - | 6/24 | **25.3** | **Easy** |
| `ft06_breakdown` | `tasks` | `ft06` | JSP | `machine_breakdown` | 6×6 (36) | 0.33 | 0 | 29 | +29 | 0.00 | - | 3/24 | **22.3** | **Easy** |
| `la01_clean_control` | `tasks` | `la01` | JSP/CC | `clean_no_conflict` | 10×5 (50) | 0.40 | 0 | 0 | +0 | 0.00 | - | 0/30 | **16.0** | **Easy** |
| `ft06_clean_control` | `tasks` | `ft06` | JSP/CC | `clean_no_conflict` | 6×6 (36) | 0.33 | 0 | 0 | +0 | 0.00 | - | 0/24 | **10.3** | **Easy** |

## Notes on Objective Delta & Clean Controls

- On conflict tasks (`machine_breakdown`, `material_delay`, `compound_cascade`) where the ERP baseline violates hard constraints, `baseline_objective` recorded in `reference_solution.json` reflects pre-conflict penalty (`0` if baseline had zero tardiness/nervousness); `Δ(J*-Base) > 0` captures disruption cost above baseline.
- On feasible scope-change/rush tasks (`v03_orb01_order_scope_change`), `baseline_objective=674` vs `optimal_objective=588` yields `Δ=-86`, showing optimization headroom over keeping baseline untouched.
- Shipping cut-off cliff density measures the fraction of active slotted jobs whose baseline slack `cutoff_time - completion` is `<= max(2, round(0.05 * makespan))`.
