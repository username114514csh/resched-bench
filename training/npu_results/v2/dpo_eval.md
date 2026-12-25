# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=12, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=3

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-DPO-v2` | 15 | 80.0% (12/15) | 0.0% | 0.7912 | 0.73% | 7.60 | 0.0% | 0.0% | 0 / 0 / 3 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_la06_export_rush_order` | **PASS** | 0.9927 | 2061 / 2051 | 0.49% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_la06_machine_breakdown` | **PASS** | 1.0000 | 2442 / 2442 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 7 | no | no | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_mk01_machine_breakdown` | **PASS** | 1.0000 | 207 / 207 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_la10_triple_cascade` | **PASS** | 0.9769 | 8986 / 8850 | 1.54% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 7 | no | no | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 7 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (max_steps_exceeded) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_orb02_cliff_scope_change` | **PASS** | 0.9315 | 5613 / 5368 | 4.56% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_orb02_triple_cascade` | **PASS** | 0.9674 | 10755 / 10526 | 2.18% | 7 | no | - | none |
