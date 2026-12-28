# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=7, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=8

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | 15 | 46.7% (7/15) | 40.0% | 0.6805 | 27.71% | 13.87 | 0.0% | 0.0% | 0 / 0 / 8 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_la06_export_rush_order` | **PARTIAL** | 0.7500 | 2051 / 2051 | 0.00% | 18 | no | - | agent_execution_error (change_log_mismatch) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_la06_machine_breakdown` | **PARTIAL** | 0.8029 | 2945 / 2442 | 20.60% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_orb01_compound_cascade` | **PASS** | 0.8529 | 3528 / 3213 | 9.80% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_ft10_machine_breakdown` | **PARTIAL** | 0.7704 | 3249 / 2540 | 27.91% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_mk01_machine_breakdown` | **PASS** | 0.9130 | 219 / 207 | 5.80% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_la10_triple_cascade` | **PASS** | 0.8661 | 9640 / 8850 | 8.93% | 13 | no | - | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.4088 | 732 / 324 | 125.93% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 18 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 14 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.5299 | 7638 / 5368 | 42.29% | 15 | no | - | agent_execution_error (change_log_mismatch) |
| `hf_npu/Qwen3-8B-OnPolicyDPO-v6-Code` | `v04_orb02_triple_cascade` | **PARTIAL** | 0.3136 | 23049 / 10526 | 118.97% | 13 | no | - | agent_execution_error (change_log_mismatch) |
