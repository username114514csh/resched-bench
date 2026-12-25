# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 7
- **Failure Attribution Totals**: `none`=4, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=3

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-DPO-v2` | 7 | 57.1% (4/7) | 0.0% | 0.5537 | 2.07% | 8.29 | 0.0% | 0.0% | 0 / 0 / 3 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_la10_triple_cascade` | **PASS** | 0.9769 | 8986 / 8850 | 1.54% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 7 | no | no | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 7 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (max_steps_exceeded) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_orb02_cliff_scope_change` | **PASS** | 0.9315 | 5613 / 5368 | 4.56% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-DPO-v2` | `v04_orb02_triple_cascade` | **PASS** | 0.9674 | 10755 / 10526 | 2.18% | 7 | no | - | none |
