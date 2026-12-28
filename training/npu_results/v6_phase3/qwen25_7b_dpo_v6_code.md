# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=12, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=3

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | 15 | 80.0% (12/15) | 20.0% | 0.8848 | 15.69% | 13.00 | 0.0% | 0.0% | 0 / 0 / 3 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_la06_export_rush_order` | **PASS** | 1.0000 | 2051 / 2051 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_la06_machine_breakdown` | **PASS** | 0.8747 | 2646 / 2442 | 8.35% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_orb01_compound_cascade` | **PASS** | 0.8529 | 3528 / 3213 | 9.80% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_mk01_machine_breakdown` | **PASS** | 0.9638 | 212 / 207 | 2.42% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_la10_triple_cascade` | **PASS** | 0.8661 | 9640 / 8850 | 8.93% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_mk02_fjsp_cliff_breakdown` | **PARTIAL** | 0.4032 | 747 / 324 | 130.56% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_routing_rush` | **PARTIAL** | 0.8080 | 2949 / 2469 | 19.44% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_mk03_fjsp_triple_cascade` | **PASS** | 0.9037 | 3382 / 3178 | 6.42% | 13 | no | - | none |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.7065 | 7638 / 5368 | 42.29% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-OnPolicyDPO-v6-Code` | `v04_orb02_triple_cascade` | **PASS** | 0.8935 | 11273 / 10526 | 7.10% | 13 | no | - | none |
