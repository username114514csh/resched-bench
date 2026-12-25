# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 7
- **Failure Attribution Totals**: `none`=4, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=3

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `heuristic/right-shift-v1` | 7 | 57.1% (4/7) | 42.9% | 0.8007 | 52.77% | 9.00 | 0.0% | 0.0% | 0 / 0 / 3 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `heuristic/right-shift-v1` | `ft06_breakdown` | **PARTIAL** | 0.3253 | 106 / 29 | 265.52% | 9 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `ft06_clean_control` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 9 | no | no | none |
| `heuristic/right-shift-v1` | `ft06_export_rush` | **PASS** | 1.0000 | 68 / 68 | 0.00% | 9 | no | - | none |
| `heuristic/right-shift-v1` | `ft06_material_delay` | **PARTIAL** | 0.7486 | 85 / 64 | 32.81% | 9 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `la01_breakdown` | **PARTIAL** | 0.5987 | 423 / 254 | 66.54% | 9 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `heuristic/right-shift-v1` | `la01_clean_control` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 9 | no | no | none |
| `heuristic/right-shift-v1` | `la02_machine_breakdown` | **PASS** | 0.9325 | 1091 / 1044 | 4.50% | 9 | no | - | none |
