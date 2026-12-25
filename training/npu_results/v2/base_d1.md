# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 7
- **Failure Attribution Totals**: `none`=1, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=6

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-Base` | 7 | 14.3% (1/7) | 0.0% | 0.1429 | 0.00% | 8.43 | 0.0% | 0.0% | 0 / 0 / 6 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-Base` | `v04_la10_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 9 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen2.5-7B-Base` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 10 | no | no | none |
| `hf_npu/Qwen2.5-7B-Base` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 9 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 8 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v04_orb02_cliff_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 8 | no | - | agent_execution_error (hard_constraint_violation) |
| `hf_npu/Qwen2.5-7B-Base` | `v04_orb02_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 5 | no | - | agent_execution_error (json_format_error) |
