# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=10, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=5

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | 15 | 66.7% (10/15) | 20.0% | 0.7848 | 9.52% | 12.87 | 0.0% | 0.0% | 0 / 0 / 5 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_la06_export_rush_order` | **PASS** | 1.0000 | 2051 / 2051 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_la06_machine_breakdown` | **PASS** | 0.8747 | 2646 / 2442 | 8.35% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_orb01_compound_cascade` | **PASS** | 0.8529 | 3528 / 3213 | 9.80% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_ft10_machine_breakdown` | **PARTIAL** | 0.7704 | 3249 / 2540 | 27.91% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_mk01_machine_breakdown` | **PASS** | 1.0000 | 207 / 207 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_la10_triple_cascade` | **PASS** | 0.8661 | 9640 / 8850 | 8.93% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_mk03_fjsp_routing_rush` | **PARTIAL** | 0.8080 | 2949 / 2469 | 19.44% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.7065 | 7638 / 5368 | 42.29% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OffPolicyDPO-v6-Code` | `v04_orb02_triple_cascade` | **PASS** | 0.8935 | 11273 / 10526 | 7.10% | 13 | no | - | none |
