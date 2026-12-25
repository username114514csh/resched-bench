# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=13, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=2

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen2.5-3B-SFT-v3` | 15 | 86.7% (13/15) | 13.3% | 0.9748 | 2.33% | 10.00 | 0.0% | 0.0% | 0 / 0 / 2 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_la06_export_rush_order` | **PASS** | 0.9927 | 2061 / 2051 | 0.49% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_la06_machine_breakdown` | **PASS** | 1.0000 | 2442 / 2442 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 10 | no | no | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_mk01_machine_breakdown` | **PASS** | 1.0000 | 207 / 207 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_la10_triple_cascade` | **PARTIAL** | 0.8328 | 10077 / 8850 | 13.86% | 10 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 10 | no | no | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_mk02_fjsp_cliff_breakdown` | **PASS** | 1.0000 | 324 / 324 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_mk03_fjsp_routing_rush` | **PASS** | 1.0000 | 2469 / 2469 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_mk03_fjsp_triple_cascade` | **PASS** | 1.0000 | 3086 / 3178 | 0.00% | 10 | no | - | none |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_orb02_cliff_scope_change` | **PARTIAL** | 0.8055 | 6442 / 5368 | 20.01% | 10 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen2.5-3B-SFT-v3` | `v04_orb02_triple_cascade` | **PASS** | 0.9909 | 10590 / 10526 | 0.61% | 10 | no | - | none |
