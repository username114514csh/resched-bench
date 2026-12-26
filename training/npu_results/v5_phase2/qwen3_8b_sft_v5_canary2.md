# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 2
- **Failure Attribution Totals**: `none`=1, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=1

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_npu/Qwen3-8B-SFT-v5-Canary2` | 2 | 50.0% (1/2) | 50.0% | 0.9107 | 8.22% | 13.00 | 0.0% | 0.0% | 0 / 0 / 1 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_npu/Qwen3-8B-SFT-v5-Canary2` | `v03_la06_export_rush_order` | **PARTIAL** | 0.8214 | 2388 / 2051 | 16.43% | 13 | no | - | agent_execution_error (suboptimal_schedule_gap) |
| `hf_npu/Qwen3-8B-SFT-v5-Canary2` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 13 | no | no | none |
