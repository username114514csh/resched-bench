# Phase 4b · Three-module rescheduling on Ascend A3

Node A and Node B used Ascend A3 (2×64GB HBM). The 16 Code-Sandbox evaluations cover **240 episodes** on the same [Val-4 and Test-11 tasks](../../unified_18factory_split_manifest.json). Each run used `max_steps=18`, `max_ctx=24576`, `max_new_tokens=3072`, `temperature=0` and seed 42.

## Best checkpoints by family

| v8_r32 on-policy DPO | Unseen-15 PASS | Mean score | Mean gap | Val-4 PASS (mean) | Test-11 PASS (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · `top1` and `nondom` | 13/15 (86.7%) | 0.9531 | 3.83% | 4/4 (0.9687) | 9/11 (0.9474) |
| Llama-3.1-8B-Instruct · `nondom` | 13/15 (86.7%) | 0.9514 | 3.83% | 4/4 (0.9687) | 9/11 (0.9451) |
| Qwen3-8B · `nondom` | 12/15 (80.0%) | 0.9483 | 4.65% | 3/4 (0.9507) | 9/11 (0.9474) |

All four DPO checkpoints had **0 FAIL, 0% frozen-prefix violations and 0% clean false alarms** (exact DPO settings in every JSON `eval_config`: `lr=5e-6`, `beta=0.1`, `epochs=1.0`, `rpo_alpha=0.5`, `r=32/α=64`, seed 42; note `Llama nondom` uses `9` on-policy + `13` reference chosen pairs). The same two test tasks were PARTIAL for every winner, `v04_mk03_fjsp_triple_cascade` and `v04_orb02_cliff_scope_change`. Qwen3 also scored PARTIAL on `v03_la06_machine_breakdown` (0.8029). This accounts for the one-PASS difference on validation.

Because all evaluations use a single seed (`n=15`), exact McNemar SFT→DPO `PASS` tests are directional rather than significant at `p<0.05` (`Qwen2.5 r32`: `2/0, p=0.5` each recipe; `Llama nondom`: `2/0, p=0.5`; `Llama top1`: `1/0, p=1.0`; `Qwen3 top1`: `3/0, p=0.25`). As in Phase 1, Phases 3–4b iteratively inspected Unseen-15 diagnostics when designing subsequent Train-10 recipes (no Val/Test tasks ever entered training or rollouts).

## SFT and on-policy GRPO-DPO on Unseen-15

Each stage links to its evaluation. Cells show PASS, mean score, mean optimality gap and FAIL count. The last column subtracts the published SFT ranking from its matching DPO ranking. All 16 runs recorded zero frozen violations and zero clean false alarms.

| Model | Rank | Data | SFT epochs / LR | SFT | DPO | ΔPASS / Δscore |
| --- | ---: | --- | --- | --- | --- | ---: |
| Qwen2.5-7B | 16 | `top1` | 3 / 1e-4 | [12/15, 0.8853, 4.38%, 1](qwen25_7b_sft_v8_top1_code.json) | [12/15, 0.8852, 4.40%, 1](qwen25_7b_dpo_v8_top1_code.json) | +0 / -0.0001 |
| Qwen2.5-7B | 16 | `nondom` | 2 / 1e-4 | [11/15, 0.8698, 3.83%, 1](qwen25_7b_sft_v8_nondom_code.json) | [12/15, 0.8810, 3.10%, 1](qwen25_7b_dpo_v8_nondom_code.json) | +1 / +0.0112 |
| Qwen2.5-7B | 32 | `top1` | 4 / 1e-4 | [11/15, 0.8726, 25.95%, 0](qwen25_7b_sft_v8_top1_r32_code.json) | [13/15, 0.9531, 3.83%, 0](qwen25_7b_dpo_v8_top1_r32_code.json) | +2 / +0.0805 |
| Qwen2.5-7B | 32 | `nondom` | 3 / 8e-5 | [11/15, 0.8995, 15.08%, 0](qwen25_7b_sft_v8_nondom_r32_code.json) | [13/15, 0.9531, 3.83%, 0](qwen25_7b_dpo_v8_nondom_r32_code.json) | +2 / +0.0536 |
| Qwen3-8B | 32 | `top1` | 4 / 1e-4 | [5/15, 0.5633, 19.70%, 5](qwen3_8b_sft_v8_top1_r32_code.json) | [8/15, 0.7340, 6.82%, 3](qwen3_8b_dpo_v8_top1_r32_code.json) | +3 / +0.1707 |
| Qwen3-8B | 32 | `nondom` | 3 / 8e-5 | [12/15, 0.9483, 4.65%, 0](qwen3_8b_sft_v8_nondom_r32_code.json) | [12/15, 0.9483, 4.65%, 0](qwen3_8b_dpo_v8_nondom_r32_code.json) | +0 / +0.0000 |
| Llama-3.1-8B | 32 | `top1` | 4 / 1e-4 | [11/15, 0.8257, 3.97%, 2](llama31_8b_sft_v8_top1_r32_code.json) | [12/15, 0.8924, 3.68%, 1](llama31_8b_dpo_v8_top1_r32_code.json) | +1 / +0.0667 |
| Llama-3.1-8B | 32 | `nondom` | 3 / 8e-5 | [11/15, 0.8809, 4.83%, 1](llama31_8b_sft_v8_nondom_r32_code.json) | [13/15, 0.9514, 3.83%, 0](llama31_8b_dpo_v8_nondom_r32_code.json) | +2 / +0.0705 |

At `r=16, α=32`, Qwen2.5 `top1` SFT copied a single wrong bracket (`k[1)` in `search.py`) on `v04_mk02_fjsp_cliff_breakdown`. The syntax error left no revised schedule. At **`r=32, α=64`** the slip disappeared. Both Qwen2.5 SFT runs returned PARTIAL on that task and both DPO runs passed it. Each recovered two Test-11 passes overall.

The two Qwen2.5 winners have distinct `eval_config.adapter_sha256` prefixes. For `top1`, SFT `8aaf52570c63` led to DPO `68b13e1d144e` with 28 pairs. For `nondom`, SFT `9b00e37e60b7` led to DPO `40762829c14b` with 39 pairs. Matching scores therefore represent separate evaluations.

## Train-10 rollouts

The linked summaries report training pass rates as fractions. The chosen column splits DPO pairs by the origin of the preferred response. Some pairs use a reference response against an on-policy failure.

| Summary | `onpolicy_pass_rate` | `grpo_reward_mean` | `num_pairs` | Chosen on-policy / reference | `leakage_check_passed` |
| --- | ---: | ---: | ---: | ---: | --- |
| [v8_top1](v8_top1_onpolicy_summary.json) | 0.7916666666666666 | 0.8342877798076084 | 20 | 20 / 0 | true |
| [v8_nondom](v8_nondom_onpolicy_summary.json) | 0.5520833333333334 | 0.7504532452953331 | 25 | 25 / 0 | true |
| [v8_r32_top1](v8_r32_top1_onpolicy_summary.json) | 0.4895833333333333 | 0.6003485271272703 | 28 | 28 / 0 | true |
| [v8_r32_nondom](v8_r32_nondom_onpolicy_summary.json) | 0.53125 | 0.703602431283294 | 39 | 39 / 0 | true |
| [v8_r32_qwen3_top1](v8_r32_qwen3_top1_onpolicy_summary.json) | 0.6041666666666666 | 0.7431254300492532 | 17 | 14 / 3 | true |
| [v8_r32_qwen3_nondom](v8_r32_qwen3_nondom_onpolicy_summary.json) | 0.7083333333333334 | 0.8146133861561949 | 13 | 13 / 0 | true |
| [v8_r32_llama_top1](v8_r32_llama_top1_onpolicy_summary.json) | 0.5833333333333334 | 0.7120590844867599 | 20 | 18 / 2 | true |
| [v8_r32_llama_nondom](v8_r32_llama_nondom_onpolicy_summary.json) | 0.5416666666666666 | 0.7160430839916506 | 22 | 9 / 13 | true |

## Why the broader recipe transferred better

Both recipes cover 110 Train-10 tasks with zero validation or test overlap. `top1` keeps one best example per task. `nondom` keeps 204 rows, including all clean controls and multiple near-best solutions within 0.005 of the best score on disrupted tasks, preferring non-greedy strategies. It retains 51 self-repair examples versus 23. At rank 32 the broader set, three epochs and lower learning rate give the model more ways to solve a task with fewer repeats of each example.

On Qwen3, `nondom` SFT had zero failures versus five for `top1`. DPO recovered three passes for `top1` (+0.1707), but the remaining three failures left it four passes behind `nondom`. On Llama, `nondom` DPO recovered the LA06 export rush and MK03 routing rush (+2 PASS, +0.0705). The `top1` gain was confined to LA06 export rush (+1 PASS, +0.0667). Qwen2.5 tied across recipes. The results are consistent with less overfitting to the 110-row set. Data selection, epochs and learning rate changed together, so these runs cannot establish zero overfitting or isolate one cause.

## Earlier phases and the four-module control

- [Phase 3 · v6](../v6_phase3/README_PHASE3.md) compared the same Qwen2.5 SFT checkpoint (11/15, 0.8553) with 623 off-policy pairs (10/15, 0.7848) and 26 on-policy pairs (12/15, 0.8848). The on-policy advantage was +2 PASS and +0.1000.
- [Phase 4 · v7](../v7_phase4/README_PHASE4.md) provides the prior best checkpoints. Qwen3 rose from DPO 9/15, 0.8210 to 12/15, 0.9483 (+3 PASS, +0.1273), already reached at SFT. Llama rose from SFT 9/15, 0.7889 to DPO 13/15, 0.9514 (+4 PASS, +0.1625).
- [v9 negative ablation](../v9_ablation/README_V9_ABLATION.md) added `moves.py` and compressed the four modules. Despite 120/120 offline Train-10 passes, Qwen2.5 SFT fell from v8 rank-16 `top1` 12/15, 0.8853 to **7/15, 0.7682**, with 26.64% gap and 6.7% frozen violations. The denser code was harder to reproduce consistently. The final sweep retained three modules.
