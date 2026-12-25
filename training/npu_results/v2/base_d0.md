# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 8
- **Failure Attribution Totals**: `none`=0, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=8

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-Base` | 8 | 0.0% (0/8) | 25.0% | 0.1715 | 7.31% | 8.75 | 25.0% | 0.0% | 0 / 0 / 8 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-Base` | `v03_la06_export_rush_order` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (max_steps_exceeded) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_la06_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_orb01_compound_cascade` | **FAIL** | 0.0000 | N/A | N/A | 8 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_orb01_order_scope_change` | **PARTIAL** | 0.6221 | 674 / 588 | 14.63% | 8 | no | - | agent_execution_error (change_log_mismatch) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_ft10_clean_no_conflict` | **PARTIAL** | 0.7500 | 0 / 0 | 0.00% | 8 | no | no | agent_execution_error (change_log_mismatch) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_ft10_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 8 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_mk01_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 8 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v03_mk01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (hard_constraint_violation) |
