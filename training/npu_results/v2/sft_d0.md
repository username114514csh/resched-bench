# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 8
- **Failure Attribution Totals**: `none`=7, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=1

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-7B-SFT-v2` | 8 | 87.5% (7/8) | 0.0% | 0.8750 | 0.00% | 7.62 | 0.0% | 0.0% | 0 / 0 / 1 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_la06_export_rush_order` | **FAIL** | 0.0000 | N/A | N/A | 12 | no | - | agent_execution_error (max_steps_exceeded) |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_la06_machine_breakdown` | **PASS** | 1.0000 | 2442 / 2442 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 7 | no | no | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_mk01_machine_breakdown` | **PASS** | 1.0000 | 207 / 207 | 0.00% | 7 | no | - | none |
| `hf_npu/Qwen2.5-7B-SFT-v2` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 7 | no | - | none |
