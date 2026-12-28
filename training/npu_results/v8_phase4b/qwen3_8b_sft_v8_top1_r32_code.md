# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=5, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=10

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | 15 | 33.3% (5/15) | 33.3% | 0.5633 | 19.70% | 13.80 | 0.0% | 0.0% | 0 / 0 / 10 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_la06_export_rush_order` | **PARTIAL** | 0.8214 | 2388 / 2051 | 16.43% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_la06_machine_breakdown` | **PARTIAL** | 0.8029 | 2945 / 2442 | 20.60% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_orb01_compound_cascade` | **FAIL** | 0.0000 | N/A | N/A | 15 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_orb01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 16 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_ft10_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 15 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_mk01_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v03_mk01_order_scope_change` | **FAIL** | 0.0000 | 14 / 14 | 0.00% | 18 | no | - | agent_execution_error (max_steps_exceeded) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_la10_triple_cascade` | **PASS** | 0.9225 | 9307 / 8850 | 5.16% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 14 | no | no | none |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.4032 | 747 / 324 | 130.56% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_mk03_fjsp_routing_rush` | **PASS** | 0.8682 | 2686 / 2469 | 8.79% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_mk03_fjsp_triple_cascade` | **PARTIAL** | 0.8317 | 3627 / 3178 | 14.13% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.8014 | 6492 / 5368 | 20.94% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v8-Top1-r32-Code` | `v04_orb02_triple_cascade` | **PASS** | 0.9980 | 10540 / 10526 | 0.13% | 13 | no | - | none |
