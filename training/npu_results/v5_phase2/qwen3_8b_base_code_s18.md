# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=0, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=15

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen3-8B-Base-Code-s18` | 15 | 0.0% (0/15) | 0.0% | 0.0000 | N/A | 10.67 | 0.0% | 0.0% | 0 / 0 / 15 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_la06_export_rush_order` | **FAIL** | 0.0000 | N/A | N/A | 9 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_la06_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_orb01_compound_cascade` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_orb01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 8 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_ft10_clean_no_conflict` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | no | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_ft10_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_mk01_machine_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v03_mk01_order_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_la10_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_mk02_fjsp_clean_decoy` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | no | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_mk02_fjsp_cliff_breakdown` | **FAIL** | 0.0000 | N/A | N/A | 9 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_mk03_fjsp_routing_rush` | **FAIL** | 0.0000 | N/A | N/A | 10 | no | - | agent_execution_error (json_format_error) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_mk03_fjsp_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 13 | no | - | agent_execution_error (missing_or_invalid_deliverable) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_orb02_cliff_scope_change` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (loop_detected) |
| `hf_npu/Qwen3-8B-Base-Code-s18` | `v04_orb02_triple_cascade` | **FAIL** | 0.0000 | N/A | N/A | 11 | no | - | agent_execution_error (loop_detected) |
