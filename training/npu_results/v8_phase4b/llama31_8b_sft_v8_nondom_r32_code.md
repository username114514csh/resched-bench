# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=11, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=4

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | 15 | 73.3% (11/15) | 20.0% | 0.8809 | 4.83% | 12.93 | 0.0% | 0.0% | 0 / 0 / 4 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_la06_export_rush_order` | **PARTIAL** | 0.8214 | 2388 / 2051 | 16.43% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_la06_machine_breakdown` | **PASS** | 0.8747 | 2646 / 2442 | 8.35% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_mk01_machine_breakdown` | **PASS** | 0.9638 | 212 / 207 | 2.42% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_la10_triple_cascade` | **PASS** | 0.9225 | 9307 / 8850 | 5.16% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PASS** | 1.0000 | 324 / 324 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_mk03_fjsp_triple_cascade` | **PARTIAL** | 0.8317 | 3627 / 3178 | 14.13% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.8014 | 6492 / 5368 | 20.94% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-SFT-v8-NonDom-r32-Code` | `v04_orb02_triple_cascade` | **PASS** | 0.9980 | 10540 / 10526 | 0.13% | 13 | no | - | none |
