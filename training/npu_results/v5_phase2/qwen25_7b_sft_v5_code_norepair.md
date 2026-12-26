# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=4, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=11

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | 15 | 26.7% (4/15) | 60.0% | 0.6136 | 299.33% | 13.00 | 6.7% | 50.0% | 0 / 0 / 11 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_la06_export_rush_order` | **PARTIAL** | 0.8214 | 2388 / 2051 | 16.43% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_la06_machine_breakdown` | **PARTIAL** | 0.8029 | 2945 / 2442 | 20.60% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_mk01_machine_breakdown` | **PARTIAL** | 0.8064 | 248 / 207 | 19.81% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v03_mk01_order_scope_change` | **PARTIAL** | 0.5135 | 26 / 14 | 85.71% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_la10_triple_cascade` | **PARTIAL** | 0.3481 | 26895 / 8850 | 203.90% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_mk02_fjsp_clean_decoy` | **FAIL** | 0.0340 | 142 / 0 | 2840.00% | 13 | no | YES | agent_execution_error (clean_control_false_alarm) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.2765 | 2769 / 324 | 754.63% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 13 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_mk03_fjsp_triple_cascade` | **PARTIAL** | 0.7111 | 4489 / 3178 | 41.25% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.4585 | 10633 / 5368 | 98.08% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v5-Code-NoRepair` | `v04_orb02_triple_cascade` | **PARTIAL** | 0.4315 | 22126 / 10526 | 110.20% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
