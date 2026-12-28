# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=7, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=8

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | 15 | 46.7% (7/15) | 53.3% | 0.8001 | 32.34% | 13.00 | 0.0% | 0.0% | 0 / 0 / 8 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_la06_export_rush_order` | **PASS** | 1.0000 | 2051 / 2051 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_la06_machine_breakdown` | **PARTIAL** | 0.8029 | 2945 / 2442 | 20.60% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_orb01_compound_cascade` | **PARTIAL** | 0.8189 | 3759 / 3213 | 16.99% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_ft10_machine_breakdown` | **PARTIAL** | 0.7861 | 3159 / 2540 | 24.37% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_mk01_machine_breakdown` | **PASS** | 0.9638 | 212 / 207 | 2.42% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_la10_triple_cascade` | **PARTIAL** | 0.5981 | 14751 / 8850 | 66.68% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.4088 | 732 / 324 | 125.93% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_routing_rush` | **PARTIAL** | 0.8080 | 2949 / 2469 | 19.44% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_triple_cascade` | **PASS** | 0.9174 | 3353 / 3178 | 5.51% | 13 | no | - | none |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.4414 | 10976 / 5368 | 104.47% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Llama-3.1-8B-OnPolicyDPO-v6-Code` | `v04_orb02_triple_cascade` | **PARTIAL** | 0.4557 | 20916 / 10526 | 98.71% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
