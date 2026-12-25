# ReschedBench Cross-Model Evaluation Leaderboard

- **Models Evaluated**: 1
- **Total Episodes**: 15
- **Failure Attribution Totals**: `none`=15, `material_missing`=0, `env_or_verifier_fault`=0, `agent_execution_error`=0

## Model Rankings

| Rank | Agent / Model | Tasks | Pass Rate | Partial Rate | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean False-Alarm | Fail Attr (Mat / Env / Agent) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `hf_cuda/Qwen2.5-7B-SFT-CUDA` | 15 | 100.0% (15/15) | 0.0% | 0.9921 | 0.52% | 10.00 | 0.0% | 0.0% | 0 / 0 / 0 |

## Per-Task Breakdown

| Agent / Model | Task ID | Verdict | Score | J / J* | Opt Gap | Steps | Frozen Viol | Clean FA | Attribution |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_la06_export_rush_order` | **PASS** | 0.9927 | 2061 / 2051 | 0.49% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_la06_machine_breakdown` | **PASS** | 1.0000 | 2442 / 2442 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_orb01_compound_cascade` | **PASS** | 1.0000 | 3213 / 3213 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_orb01_order_scope_change` | **PASS** | 1.0000 | 588 / 588 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_ft10_clean_no_conflict` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 10 | no | no | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_ft10_machine_breakdown` | **PASS** | 1.0000 | 2540 / 2540 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_mk01_machine_breakdown` | **PASS** | 1.0000 | 207 / 207 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v03_mk01_order_scope_change` | **PASS** | 1.0000 | 14 / 14 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_la10_triple_cascade` | **PASS** | 0.9486 | 9153 / 8850 | 3.42% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_mk02_fjsp_clean_decoy` | **PASS** | 1.0000 | 0 / 0 | 0.00% | 10 | no | no | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_mk02_fjsp_cliff_breakdown` | **PASS** | 0.9954 | 325 / 324 | 0.31% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_mk03_fjsp_routing_rush` | **PASS** | 1.0000 | 2469 / 2469 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_mk03_fjsp_triple_cascade` | **PASS** | 1.0000 | 3063 / 3178 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_orb02_cliff_scope_change` | **PASS** | 1.0000 | 5368 / 5368 | 0.00% | 10 | no | - | none |
| `hf_cuda/Qwen2.5-7B-SFT-CUDA` | `v04_orb02_triple_cascade` | **PASS** | 0.9453 | 10910 / 10526 | 3.65% | 10 | no | - | none |
