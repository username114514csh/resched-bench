# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 24
- **Failure Attribution Totals**: `none`=21, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=3

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `heuristic/right-shift-v1` | 24 | 87.5% (21/24) | 12.5% | 0.9516 | 6.07% | 13.00 | 0.0% | 0.0% | 0 / 0 / 3 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `heuristic/right-shift-v1` | `v03_abz5_export_rush_order` | **PARTIAL** | 0.8160 | 2892 / 2458 | 17.66% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `v03_abz5_material_delay` | **PASS** | 1.0000 | 1539 / 1539 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_ft06_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `heuristic/right-shift-v1` | `v03_ft06_compound_cascade` | **PASS** | 1.0000 | 231 / 231 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_ft06_export_rush_order` | **PASS** | 1.0000 | 190 / 190 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_ft06_material_delay` | **PASS** | 1.0000 | 133 / 133 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `heuristic/right-shift-v1` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la01_compound_cascade` | **PASS** | 0.8585 | 2657 / 2428 | 9.43% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la01_machine_breakdown` | **PASS** | 1.0000 | 1162 / 1162 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la01_order_scope_change` | **PASS** | 1.0000 | 366 / 366 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la02_export_rush_order` | **PASS** | 1.0000 | 1312 / 1312 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la02_material_delay` | **PARTIAL** | 0.7859 | 698 / 561 | 24.42% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `v03_la03_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `heuristic/right-shift-v1` | `v03_la03_compound_cascade` | **PASS** | 1.0000 | 1851 / 1851 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la04_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `heuristic/right-shift-v1` | `v03_la04_material_delay` | **PARTIAL** | 0.5169 | 2127 / 1150 | 84.96% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `v03_la04_order_scope_change` | **PASS** | 1.0000 | 435 / 435 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la06_export_rush_order` | **PASS** | 0.9927 | 2061 / 2051 | 0.49% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_la06_machine_breakdown` | **PASS** | 0.8747 | 2646 / 2442 | 8.35% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_mk01_machine_breakdown` | **PASS** | 0.9928 | 208 / 207 | 0.48% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 13 | no | - | none |
| `heuristic/right-shift-v1` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
