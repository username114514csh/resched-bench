# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=7, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=8

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-SFT-v9-Code` | 15 | 46.7% (7/15) | 46.7% | 0.7682 | 26.64% | 13.47 | 6.7% | 0.0% | 0 / 0 / 8 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_la06_export_rush_order` | **PARTIAL** | 0.8214 | 2388 / 2051 | 16.43% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_la06_machine_breakdown` | **PARTIAL** | 0.8029 | 2945 / 2442 | 20.60% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_orb01_compound_cascade` | **PARTIAL** | 0.7500 | 3213 / 3213 | 0.00% | 16 | no | - | agent_execution_error (change_log_mismatch) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 14 | no | no | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_mk01_machine_breakdown` | **PASS** | 0.9638 | 212 / 207 | 2.42% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_la10_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 14 | YES | - | agent_execution_error (frozen_prefix_violation) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.4032 | 747 / 324 | 130.56% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_mk03_fjsp_routing_rush` | **PASS** | 0.9253 | 2592 / 2469 | 4.98% | 14 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_mk03_fjsp_triple_cascade` | **PARTIAL** | 0.6364 | 5023 / 3178 | 58.06% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.8014 | 6492 / 5368 | 20.94% | 14 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v9-Code` | `v04_orb02_triple_cascade` | **PARTIAL** | 0.4181 | 23049 / 10526 | 118.97% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
