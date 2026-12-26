# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=2, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=13

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | 15 | 13.3% (2/15) | 0.0% | 0.1333 | 0.00% | 12.87 | 26.7% | 0.0% | 0 / 0 / 13 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_la06_export_rush_order` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_la06_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 13 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_orb01_compound_cascade` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_orb01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_ft10_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_mk01_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v03_mk01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_la10_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 13 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 12 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 12 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_orb02_cliff_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-DPO-v5-ZeroCode` | `v04_orb02_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (hard_constraint_violation) |
