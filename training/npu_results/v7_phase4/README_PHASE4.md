# Phase 4 (`v7`) Ascend A3 Results — Upgraded Train-10 Solver + Reward-Filtered RFT (`code_v7_rft`)

Evaluated on the frozen **Unseen-15** suite (`max_steps=18`, `temperature=0.0`, `repetition_penalty=1.0`, `max_ctx=24576`) across `Node A` and `Node B` using `code_v7_rft` (`218` verified PASS Train-10 rows, `110/120` task coverage, `H=1.743 bits`, `leakage_check_passed=True`, `val=0`, `test=0`).

## Cross-Family Results

| Model Family | Stage | Pass Rate | Partial | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean FA | On-Policy Pairs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Instruct` | SFT-v7 (`Node A`) | 53.3% (8/15) | 7 | 0.8644 | 18.10% | 13.00 | 0.0% | 0.0% | — |
| `Qwen2.5-7B-Instruct` | On-Policy GRPO-DPO-v7 (`Node A`) | 60.0% (9/15) | 5 | 0.8261 | 15.96% | 13.00 | 0.0% | 0.0% | 28 (`62.5%` rollout pass) |
| `Qwen3-8B` | SFT-v7 (`Node B`) | 53.3% (8/15) | 4 | 0.7265 | 6.72% | 13.53 | 0.0% | 0.0% | — |
| **`Qwen3-8B`** | **On-Policy GRPO-DPO-v7 (`Node B`)** | **60.0% (9/15)** | **5** | **0.8210** | **17.24%** | **13.00** | **0.0%** | **0.0%** | **16** (`42.9%` rollout pass) |
| **`Llama-3.1-8B-Instruct`** | **SFT-v7 (`Node B`)** | **60.0% (9/15)** | **5** | **0.7889** | **15.10%** | **13.33** | **0.0%** | **0.0%** | — |
| `Llama-3.1-8B-Instruct` | On-Policy GRPO-DPO-v7 (`Node B`) | 53.3% (8/15) | 6 | 0.7795 | 15.58% | 13.40 | 0.0% | 0.0% | 20 (`54.2%` rollout pass) |

## Key Findings
1. **Cross-family breakthroughs**: `Qwen3-8B` On-Policy DPO-v7 jumped **`+2 PASS / +0.1405`** over `v6` (`7/15, 0.6805 -> 9/15, 0.8210`), and `Llama-3.1-8B` SFT-v7 jumped **`+2 PASS`** over `v6` DPO (`7/15 -> 9/15`, `4/7` Hard v04 PASS [`4/6` disrupted Hard v04; omitted task `v04_mk02_fjsp_clean_decoy` failed]). All 90 episodes had **0.0% frozen violations and 0.0% clean false alarms**.
2. **Root cause behind `Qwen2.5-7B` `v7` pass-rate dip (`8/15`, Avg `0.8644`)**: `code_v7_rft` retained `34` dominated `greedy_dispatch_repair` rows alongside stronger solvers on easy Train-10 tasks, inducing `Qwen2.5-7B` to choose `greedy_dispatch_repair` on 4 disrupted unseen tasks (3 landed at `0.75–0.83` just below the `0.85` PASS line). Removing dominated `greedy` rows via pure Train-10 Pareto filtering in `v8` immediately raised `Qwen2.5-7B` to **`12/15` (`0.8853`, Gap `3.10–4.40%`, `79.2%` Train-10 rollout pass rate)**.
