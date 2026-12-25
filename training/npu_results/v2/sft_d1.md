# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 7
- **Failure Attribution Totals**: `none`=3, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=4

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-SFT-v2` | 7 | 42.9% (3/7) | 14.3% | 0.5233 | 8.09% | 8.00 | 0.0% | 0.0% | 0 / 0 / 4 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_la10_triple_cascade` | **PASS** | 0.9769 | 8986 / 8850 | 1.54% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_mk02_fjsp_clean_decoy` | **FAIL** | 0.0000 | N/A | N/A | 9 | no | no | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 8 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_mk03_fjsp_triple_cascade` | **PARTIAL** | 0.7875 | 3943 / 3178 | 24.07% | 7 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_orb02_cliff_scope_change` | **PASS** | 0.9315 | 5613 / 5368 | 4.56% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v04_orb02_triple_cascade` | **PASS** | 0.9674 | 10755 / 10526 | 2.18% | 7 | no | - | none |
