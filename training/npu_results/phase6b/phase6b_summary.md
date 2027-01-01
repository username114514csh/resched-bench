# Phase 6B OOD-C

13 arms on 114 tasks across 27 factories.

## Leaderboard

| Arm | PASS/114 | % | PARTIAL | FAIL | avg_score | mean_gap | median_gap | p90_gap | max_gap | frozen_viol | clean_fa | clean_pass/27 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B v4 DPO | 108/114 | 94.74 | 6 | 0 | 0.9784 | 3.04 | 0.00 | 2.26 | 143.44 | 0 | 0 | 27/27 |
| 7B v4 SFT | 108/114 | 94.74 | 6 | 0 | 0.9784 | 3.04 | 0.00 | 2.26 | 143.44 | 0 | 0 | 27/27 |
| Direct v4 teacher | 108/114 | 94.74 | 6 | 0 | 0.9784 | 3.04 | 0.00 | 2.26 | 143.44 | 0 | 0 | 27/27 |
| Direct ILS | 85/114 | 74.56 | 29 | 0 | 0.8903 | 29.18 | 0.00 | 75.07 | 671.35 | 0 | 0 | 27/27 |
| Llama 3.1 8B SFT | 84/114 | 73.68 | 30 | 0 | 0.8858 | 49.23 | 0.00 | 84.28 | 1779.66 | 0 | 0 | 26/27 |
| Llama 3.1 8B DPO | 84/114 | 73.68 | 30 | 0 | 0.8844 | 43.43 | 0.00 | 78.00 | 1779.66 | 0 | 0 | 26/27 |
| Qwen3 8B DPO | 83/114 | 72.81 | 24 | 7 | 0.8454 | 27.58 | 0.00 | 55.11 | 671.35 | 0 | 0 | 27/27 |
| Qwen3 8B SFT | 78/114 | 68.42 | 25 | 11 | 0.8106 | 28.03 | 0.00 | 59.29 | 671.35 | 0 | 0 | 26/27 |
| 7B v8 DPO | 67/114 | 58.77 | 41 | 6 | 0.8036 | 47.12 | 0.05 | 118.15 | 1024.60 | 0 | 0 | 27/27 |
| 7B N39 ST | 65/114 | 57.02 | 42 | 7 | 0.7809 | 57.68 | 0.10 | 138.28 | 1467.44 | 0 | 0 | 27/27 |
| 7B v8 SFT | 65/114 | 57.02 | 41 | 8 | 0.7700 | 59.42 | 0.16 | 156.83 | 1467.44 | 0 | 0 | 27/27 |
| 14B c1 SFT | 33/114 | 28.95 | 9 | 72 | 0.3396 | 22.52 | 0.00 | 17.20 | 671.35 | 0 | 0 | 15/27 |
| 14B c1 DPO | 32/114 | 28.07 | 8 | 74 | 0.3225 | 25.02 | 0.00 | 44.75 | 671.35 | 0 | 0 | 14/27 |

7B and 14B denote Qwen2.5. N39 ST is the single-turn off-policy DPO control. FAIL scores count as zero. Gap percentages use available PASS and PARTIAL gaps. P90 uses linear interpolation at 0.9 × (n − 1).

## Paired contrasts

Changes are candidate minus baseline. The 95% intervals use 10,000 draws of whole factories with seed 2027. Both p-values are exact and two-sided.

| Baseline → candidate | Wins | Losses | McNemar p | Factory sign p | ΔPASS pp [95% CI] | ΔScore [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [H1 · 7B v8 SFT → 7B v8 DPO](stats/ood_c_qwen25_7b_v8_sft_to_dpo.json) | 4 | 2 | 0.6875 | 0.625 | +1.7544 [-1.7241, +5.1724] | +0.0336 [+0.0119, +0.0599] |
| [7B N39 ST → 7B v8 DPO](stats/ood_c_qwen25_7b_v8_offpolicy_n39_st_to_dpo.json) | 5 | 3 | 0.7265625 | 0.6875 | +1.7544 [-2.4595, +5.9829] | +0.0227 [-0.0109, +0.0573] |
| [7B v8 SFT → 7B N39 ST](stats/ood_c_qwen25_7b_v8_sft_to_offpolicy_n39_st.json) | 2 | 2 | 1 | 1 | +0.0000 [-3.5406, +3.4188] | +0.0109 [-0.0169, +0.0380] |
| [7B v8 SFT → 7B v4 SFT](stats/ood_c_qwen25_7b_v8_sft_to_v4_sft.json) | 43 | 0 | 2.27373675443e-13 | 2.98023223877e-08 | +37.7193 [+31.6239, +43.3333] | +0.2084 [+0.1685, +0.2496] |
| [7B v8 DPO → 7B v4 SFT](stats/ood_c_qwen25_7b_v8_dpo_to_v4_sft.json) | 41 | 0 | 9.09494701773e-13 | 2.98023223877e-08 | +35.9649 [+30.0885, +41.7391] | +0.1749 [+0.1368, +0.2152] |
| [7B v8 SFT → 14B c1 SFT](stats/ood_c_qwen25_7b_v8_sft_to_14b_c1_sft.json) | 7 | 39 | 1.8315432726e-06 | 0.000121116638184 | -28.0702 [-38.2353, -18.3482] | -0.4304 [-0.5154, -0.3449] |
| [7B v8 DPO → 14B c1 DPO](stats/ood_c_qwen25_7b_v8_dpo_to_14b_c1_dpo.json) | 5 | 40 | 7.87838416727e-08 | 9.53674316406e-07 | -30.7018 [-39.6396, -22.4138] | -0.4810 [-0.5642, -0.4007] |
| [14B c1 SFT → 14B c1 DPO](stats/ood_c_qwen25_14b_c1_sft_to_dpo.json) | 6 | 7 | 1 | 1 | -0.8772 [-7.2179, +5.0000] | -0.0171 [-0.0795, +0.0469] |
| [Qwen3 8B SFT → Qwen3 8B DPO](stats/ood_c_qwen3_8b_v8_sft_to_dpo.json) | 7 | 2 | 0.1796875 | 0.453125 | +4.3860 [-1.6532, +11.3043] | +0.0349 [-0.0243, +0.1050] |
| [Direct ILS → 7B v8 DPO](stats/ood_c_direct_ils_to_7b_v8_dpo.json) | 0 | 18 | 7.62939453125e-06 | 0.000244140625 | -15.7895 [-22.7273, -9.1648] | -0.0867 [-0.1283, -0.0498] |
| [Direct v4 teacher → 7B v4 SFT](stats/ood_c_direct_v4_teacher_to_7b_v4_sft.json) | 0 | 0 | 1 | 1 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| [7B v4 SFT → 7B v4 DPO](stats/ood_c_qwen25_7b_v4_sft_to_v4_dpo.json) | 0 | 0 | 1 | 1 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| [Llama 3.1 8B SFT → Llama 3.1 8B DPO](stats/ood_c_llama31_8b_v8_sft_to_dpo.json) | 4 | 4 | 1 | 1 | +0.0000 [-3.4483, +3.5398] | -0.0014 [-0.0168, +0.0115] |
| [7B v8 DPO → Llama 3.1 8B DPO](stats/ood_c_qwen25_7b_v8_dpo_to_llama31_8b_dpo.json) | 19 | 2 | 0.000221252441406 | 0.0018310546875 | +14.9123 [+7.8427, +22.2222] | +0.0808 [+0.0404, +0.1247] |
| [Qwen3 8B DPO → Llama 3.1 8B DPO](stats/ood_c_qwen3_8b_v8_dpo_to_llama31_8b_dpo.json) | 4 | 3 | 1 | 1 | +0.8772 [-2.8302, +4.5872] | +0.0389 [+0.0051, +0.0770] |
| [7B v8 SFT → Llama 3.1 8B SFT](stats/ood_c_qwen25_7b_v8_sft_to_llama31_8b_sft.json) | 22 | 3 | 0.00015652179718 | 0.0009765625 | +16.6667 [+9.4340, +23.6364] | +0.1158 [+0.0711, +0.1626] |

## Scenario PASS counts

| Scenario | Tasks | 7B v4 DPO | 7B v4 SFT | Direct v4 teacher | Direct ILS | Llama 3.1 8B SFT | Llama 3.1 8B DPO | Qwen3 8B DPO | Qwen3 8B SFT | 7B v8 DPO | 7B N39 ST | 7B v8 SFT | 14B c1 SFT | 14B c1 DPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_no_conflict | 27 | 27 | 27 | 27 | 27 | 26 | 26 | 27 | 26 | 27 | 27 | 27 | 15 | 14 |
| export_rush_order | 14 | 13 | 13 | 13 | 6 | 6 | 6 | 6 | 5 | 3 | 3 | 3 | 0 | 0 |
| material_delay | 25 | 23 | 23 | 23 | 15 | 17 | 16 | 16 | 12 | 10 | 11 | 11 | 9 | 8 |
| order_scope_change | 27 | 25 | 25 | 25 | 22 | 22 | 22 | 21 | 21 | 17 | 16 | 17 | 4 | 4 |
| compound_cascade | 8 | 7 | 7 | 7 | 7 | 6 | 7 | 6 | 7 | 4 | 3 | 3 | 3 | 4 |
| machine_breakdown | 13 | 13 | 13 | 13 | 8 | 7 | 7 | 7 | 7 | 6 | 5 | 4 | 2 | 2 |

## Factory group PASS counts

| Factory group | Tasks | 7B v4 DPO | 7B v4 SFT | Direct v4 teacher | Direct ILS | Llama 3.1 8B SFT | Llama 3.1 8B DPO | Qwen3 8B DPO | Qwen3 8B SFT | 7B v8 DPO | 7B N39 ST | 7B v8 SFT | 14B c1 SFT | 14B c1 DPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abz7-9 | 14 | 12 | 12 | 12 | 11 | 11 | 11 | 10 | 11 | 9 | 7 | 8 | 5 | 5 |
| la27-30 | 18 | 18 | 18 | 18 | 14 | 13 | 12 | 14 | 13 | 12 | 11 | 11 | 3 | 4 |
| la31-35 | 14 | 13 | 13 | 13 | 8 | 7 | 8 | 8 | 8 | 6 | 6 | 6 | 4 | 3 |
| la36-40 | 28 | 27 | 27 | 27 | 25 | 25 | 25 | 24 | 24 | 16 | 15 | 15 | 11 | 11 |
| mk10 | 5 | 5 | 5 | 5 | 3 | 3 | 3 | 3 | 2 | 3 | 4 | 3 | 3 | 3 |
| swv01-05 | 17 | 15 | 15 | 15 | 13 | 12 | 13 | 13 | 12 | 10 | 10 | 10 | 3 | 3 |
| yn1-4 | 18 | 18 | 18 | 18 | 11 | 13 | 12 | 11 | 8 | 11 | 12 | 12 | 4 | 3 |
