# Phase 6B · Preregistered Larger-Scale Sealed Lockbox (`OOD-C`)

Preregistered at [`docs/submission_kit/preregistration_phase6b.md`](../../../docs/submission_kit/preregistration_phase6b.md) (`c6d8423`, pushed unsquashed before evaluation) after Phase 5 (`5313631`) and Phase 6A (`98a05f6`). This panel contains **`114` tasks across `27` new factories** (`abz7–9`, `la27–40`, `mk10`, `swv01–05`, `yn1–4`, up to `30×10` and `20×20`), with **zero overlap** against Old-18 (`18`), `OOD-A` (`16`), and `OOD-B` (`16`) — **`77` distinct factories** and **`258` sealed tasks** (`59` new factories) across `OOD-A/B/C`.

- **Manifest SHA-256**: `f13be238b440af49adb6cb0e26fec76c13451e298803a9f70ac14fbd600b26e6` (external; verified `114/114` `CP-SAT OPTIMAL`, `proven_gap_pct=0`, 5-fixture calibrated).
- **13/13 COMPLETE** · The 13 preregistered arms each covered 114 tasks for **1,482 graded episodes** (1,254 Ascend A3 + 228 CPU). Adding 1,310 historical and 2,592 Phase 5 episodes gives **5,384 primary episodes**. The separate 144-episode [Phase 6A](../phase6a/README_PHASE6A.md) cross-node reproduction brings the cumulative count to **5,528**.

## Evaluation provenance

Both final DPO runs used `eval_stacked_lora_p5.py` on Ascend A3 (Base → SFT → DPO, merging SFT first). The following SHA-256 hashes identify adapter directories in the original evaluation metadata.

| DPO run | Tasks | SFT adapter SHA-256 | DPO adapter SHA-256 |
| --- | --- | --- | --- |
| [Llama-3.1-8B `v8_nondom_r32`](ood_c/llama31_8b_dpo_v8_nondom_r32_s42_ood_c.json) | 68 + 46 = 114 | `21b4e4ef886687e7b8ee9e648021f98f2758a87eec11d083c00a705358db5e9c` | `688da8afd8bfbede3b1a3d082dc1a86008f2cb02057a02706c3e315c2c1d9c41` |
| [Qwen2.5-7B `v4`](ood_c/qwen25_7b_v4_dpo_ood_c.json) | 114 | `1e94680382a30bb9a86fe4c5261275396ae33e0cac52de573c0e64583ebdd58e` | `8854ebb2e03f8cb2faa91a8ad11cbc7fb225363c769e71ce5e7a5131b2335b5f` |

Llama shards `part0` and `part1` had identical agent IDs and identical SHA-256 hashes for both adapters. Their task IDs were disjoint and covered the panel exactly once. Only the merged run counts toward the leaderboard. The [Llama SFT run](ood_c/llama31_8b_sft_v8_nondom_r32_s42_ood_c.json) used the same SFT adapter.

## Leaderboard (`OOD-C`, `114` tasks, `27` factories)

All neural runs executed once on Ascend A3 at `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `temperature=0.0`, `seed=42`, `allow_python=True`, `python_timeout_s=15.0`. `FAIL` scores count as `0`. Gap percentages cover feasible (`PASS`/`PARTIAL`) schedules only. Full machine-generated tables live in [`phase6b_summary.md`](phase6b_summary.md) and [`phase6b_summary.json`](phase6b_summary.json).

| Arm | PASS/114 | % | PARTIAL | FAIL | avg_score | mean_gap | median_gap | p90_gap | max_gap | frozen_viol | clean_fa | clean_pass/27 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B `v4` DPO | **108/114** | 94.74 | 6 | 0 | 0.9784 | 3.04% | 0.00% | 2.26% | 143.44% | 0 | 0 | 27/27 |
| Qwen2.5-7B `v4` SFT | **108/114** | 94.74 | 6 | 0 | 0.9784 | 3.04% | 0.00% | 2.26% | 143.44% | 0 | 0 | 27/27 |
| CPU `direct_v4_teacher` | **108/114** | 94.74 | 6 | 0 | 0.9784 | 3.04% | 0.00% | 2.26% | 143.44% | 0 | 0 | 27/27 |
| CPU `direct_ils` | 85/114 | 74.56 | 29 | 0 | 0.8903 | 29.18% | 0.00% | 75.07% | 671.35% | 0 | 0 | 27/27 |
| Llama-3.1-8B `v8_nondom` SFT | 84/114 | 73.68 | 30 | 0 | 0.8858 | 49.23% | 0.00% | 84.28% | 1779.66% | 0 | 0 | 26/27 |
| Llama-3.1-8B `v8_nondom` DPO | 84/114 | 73.68 | 30 | 0 | 0.8844 | 43.43% | 0.00% | 78.00% | 1779.66% | 0 | 0 | 26/27 |
| Qwen3-8B `v8_nondom` DPO | 83/114 | 72.81 | 24 | 7 | 0.8454 | 27.58% | 0.00% | 55.11% | 671.35% | 0 | 0 | 27/27 |
| Qwen3-8B `v8_nondom` SFT | 78/114 | 68.42 | 25 | 11 | 0.8106 | 28.03% | 0.00% | 59.29% | 671.35% | 0 | 0 | 26/27 |
| Qwen2.5-7B `v8_nondom` DPO | 67/114 | 58.77 | 41 | 6 | 0.8036 | 47.12% | 0.05% | 118.15% | 1024.60% | 0 | 0 | 27/27 |
| Qwen2.5-7B `N=39` off-policy ST | 65/114 | 57.02 | 42 | 7 | 0.7809 | 57.68% | 0.10% | 138.28% | 1467.44% | 0 | 0 | 27/27 |
| Qwen2.5-7B `v8_nondom` SFT | 65/114 | 57.02 | 41 | 8 | 0.7700 | 59.42% | 0.16% | 156.83% | 1467.44% | 0 | 0 | 27/27 |
| Qwen2.5-14B `c1` SFT | 33/114 | 28.95 | 9 | 72 | 0.3396 | 22.52% | 0.00% | 17.20% | 671.35% | 0 | 0 | 15/27 |
| Qwen2.5-14B `c1` DPO | 32/114 | 28.07 | 8 | 74 | 0.3225 | 25.02% | 0.00% | 44.75% | 671.35% | 0 | 0 | 14/27 |

## All 16 paired contrasts

Changes are candidate minus baseline on the same 114 tasks. W/L counts PASS gains and losses. Factory W/L counts factories with a net PASS gain or loss. McNemar and factory sign p-values are exact, two-sided and unadjusted. Both 95% CIs use 10,000 whole-factory bootstrap draws (seed `2027`, [script](../../../scripts/phase5_stats.py)). Deltas and intervals are rounded to four decimals. Each row links to the full-precision result.

7B and 14B denote Qwen2.5. Llama and Qwen3 use `v8_nondom`. N39 ST denotes single-turn off-policy DPO. Cross-family comparisons are descriptive.

| Baseline → candidate | W/L | McNemar p | Factory W/L | Factory sign p | ΔPASS pp [95% CI] | ΔScore [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [H1 · 7B v8 SFT → 7B v8 DPO](stats/ood_c_qwen25_7b_v8_sft_to_dpo.json) | 4/2 | 0.6875 | 3/1 | 0.625 | +1.7544 [-1.7241, +5.1724] | +0.0336 [+0.0119, +0.0599] |
| [7B N39 ST → 7B v8 DPO](stats/ood_c_qwen25_7b_v8_offpolicy_n39_st_to_dpo.json) | 5/3 | 0.7265625 | 4/2 | 0.6875 | +1.7544 [-2.4595, +5.9829] | +0.0227 [-0.0109, +0.0573] |
| [7B v8 SFT → 7B N39 ST](stats/ood_c_qwen25_7b_v8_sft_to_offpolicy_n39_st.json) | 2/2 | 1.0 | 2/2 | 1.0 | +0.0000 [-3.5406, +3.4188] | +0.0109 [-0.0169, +0.0380] |
| [7B v8 SFT → 7B v4 SFT](stats/ood_c_qwen25_7b_v8_sft_to_v4_sft.json) | 43/0 | 2.2737367544323206e-13 | 26/0 | 2.9802322387695312e-08 | +37.7193 [+31.6239, +43.3333] | +0.2084 [+0.1685, +0.2496] |
| [7B v8 DPO → 7B v4 SFT](stats/ood_c_qwen25_7b_v8_dpo_to_v4_sft.json) | 41/0 | 9.094947017729282e-13 | 26/0 | 2.9802322387695312e-08 | +35.9649 [+30.0885, +41.7391] | +0.1749 [+0.1368, +0.2152] |
| [7B v8 SFT → 14B c1 SFT](stats/ood_c_qwen25_7b_v8_sft_to_14b_c1_sft.json) | 7/39 | 1.831543272601266e-06 | 2/20 | 0.00012111663818359375 | -28.0702 [-38.2353, -18.3482] | -0.4304 [-0.5154, -0.3449] |
| [7B v8 DPO → 14B c1 DPO](stats/ood_c_qwen25_7b_v8_dpo_to_14b_c1_dpo.json) | 5/40 | 7.878384167270269e-08 | 0/21 | 9.5367431640625e-07 | -30.7018 [-39.6396, -22.4138] | -0.4810 [-0.5642, -0.4007] |
| [14B c1 SFT → 14B c1 DPO](stats/ood_c_qwen25_14b_c1_sft_to_dpo.json) | 6/7 | 1.0 | 5/5 | 1.0 | -0.8772 [-7.2179, +5.0000] | -0.0171 [-0.0795, +0.0469] |
| [Qwen3 8B SFT → Qwen3 8B DPO](stats/ood_c_qwen3_8b_v8_sft_to_dpo.json) | 7/2 | 0.1796875 | 5/2 | 0.453125 | +4.3860 [-1.6532, +11.3043] | +0.0349 [-0.0243, +0.1050] |
| [Direct ILS → 7B v8 DPO](stats/ood_c_direct_ils_to_7b_v8_dpo.json) | 0/18 | 7.62939453125e-06 | 0/13 | 0.000244140625 | -15.7895 [-22.7273, -9.1648] | -0.0867 [-0.1283, -0.0498] |
| [Direct v4 teacher → 7B v4 SFT](stats/ood_c_direct_v4_teacher_to_7b_v4_sft.json) | 0/0 | 1.0 | 0/0 | 1.0 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| [7B v4 SFT → 7B v4 DPO](stats/ood_c_qwen25_7b_v4_sft_to_v4_dpo.json) | 0/0 | 1.0 | 0/0 | 1.0 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| [Llama 3.1 8B SFT → Llama 3.1 8B DPO](stats/ood_c_llama31_8b_v8_sft_to_dpo.json) | 4/4 | 1.0 | 2/2 | 1.0 | +0.0000 [-3.4483, +3.5398] | -0.0014 [-0.0168, +0.0115] |
| [7B v8 DPO → Llama 3.1 8B DPO](stats/ood_c_qwen25_7b_v8_dpo_to_llama31_8b_dpo.json) | 19/2 | 0.00022125244140625 | 13/1 | 0.0018310546875 | +14.9123 [+7.8427, +22.2222] | +0.0808 [+0.0404, +0.1247] |
| [Qwen3 8B DPO → Llama 3.1 8B DPO](stats/ood_c_qwen3_8b_v8_dpo_to_llama31_8b_dpo.json) | 4/3 | 1.0 | 3/2 | 1.0 | +0.8772 [-2.8302, +4.5872] | +0.0389 [+0.0051, +0.0770] |
| [7B v8 SFT → Llama 3.1 8B SFT](stats/ood_c_qwen25_7b_v8_sft_to_llama31_8b_sft.json) | 22/3 | 0.00015652179718017578 | 14/1 | 0.0009765625 | +16.6667 [+9.4340, +23.6364] | +0.1158 [+0.0711, +0.1626] |

## Key findings

1. **Primary H1 — NOT confirmed.** `Qwen2.5-7B` `v8_nondom` on-policy DPO vs SFT: `65 → 67/114` (`4W/2L`, `+1.75 pp`, 95% CI `[-1.72, +5.17] pp`, exact McNemar `p=0.6875`, factory sign `3/1, p=0.625`; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_dpo.json)). Zero frozen violations and `27/27` clean controls passed.
   - **Secondary continuous score**: `ΔScore = +0.0336` (`0.7700 → 0.8036`, 95% CI `[+0.0119, +0.0599]`), with **`75.57%`** of net score gain coming from non-PASS improvements (`FAIL→PARTIAL`: `43.09%`, `PARTIAL→PARTIAL`: `32.47%`).
   - **Outlier caveat on mean gap**: The `59.42% → 47.12%` (`-12.30 pp`) drop is dominated by a single `swv01` material-delay task (`1467.44% → 61.38%`). The paired mean change was `-11.71 pp` on 106 common feasible tasks. Removing that task leaves 105 and flips the change to **`+1.57 pp`**. Across the remaining 113 tasks, **`ΔScore=+0.0307`**.
2. **Triple-lockbox `N=39` format-matched contrast — did NOT replicate on `OOD-C`.** All three panels used `--dpo-single-turn` (`N=39` pairs; [Phase 6A](../phase6a/README_PHASE6A.md) verified `0/144` diffs across nodes). Note: preregistration cites the weights-file SHA-256 (`f1a8895f...`) whereas eval metadata logs the aggregate directory SHA-256 (`30d7e7ca...`).
   - `OOD-A` (`72`): `66 vs 53` (`+18.06 pp`, `p=0.00235`; off-policy degraded SFT `60 → 53`, `7/13` of gap).
   - `OOD-B` (`72`): `62 vs 53` (`+12.50 pp`, `p=0.00391`).
   - `OOD-C` (`114`): **`67 vs 65` (`5W/3L`, `+1.75 pp`, `p=0.7266`; [JSON](stats/ood_c_qwen25_7b_v8_offpolicy_n39_st_to_dpo.json))**; off-policy tied SFT (`65 vs 65, 2W/2L, p=1.0`, `106/114` unchanged scores; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_offpolicy_n39_st.json)).
3. **Cross-family `Qwen3-8B` outperformed `Qwen2.5-7B` on larger-scale factories.** `Qwen3-8B` `v8_nondom` improved from `78 → 83/114` (`7W/2L`, `+4.39 pp`, `p=0.1797`, `ΔScore=+0.0349`, CI `[-0.0243, +0.1050]`; [JSON](stats/ood_c_qwen3_8b_v8_sft_to_dpo.json)), cutting `FAIL` `11 → 7`, recovering clean controls `26/27 → 27/27`, and beating `Qwen2.5-7B` DPO by **`+16` PASS**. Its feasible `mean_gap` (`27.58%`) and `p90_gap` (`55.11%`) were slightly lower than `Direct ILS` (`29.18%`, `75.1%`).
4. **Llama-3.1-8B tied on PASS.** SFT and DPO both passed `84/114` (`4W/4L`, `p=1.0`) with zero FAILs and `26/27` clean passes. Both had exactly one maximum gap of `1779.661%` on the same rush order, `ood_c_yn2_export_rush_order_s70132` (PARTIAL, score `0.2612`). It contributed equally to both gap sums. The mean gap fell from `49.23044035%` to `43.43030088%` (`-661.2159 / 114 ≈ -5.80013947 pp`). Excluding it lowers the means by `15.3135` and `15.3649` pp respectively, leaving `33.9169% → 28.0654%` (`-5.8515 pp`, `n=113`).
   - Llama DPO passed 17 more tasks than Qwen2.5-7B v8 DPO (`19W/2L`) and one more than Qwen3-8B DPO (`4W/3L`, `p=1.0`). The latter score difference was `+0.0389` (95% CI `[+0.0051, +0.0770]`). The frozen Llama seed-42 DPO adapter used 9 on-policy and 13 reference-chosen pairs, as disclosed in [Phase 5](../phase5/README_PHASE5.md).
5. **Recalibrated `Qwen2.5-14B c1` execution collapse.** Despite scoring `51/72` (`70.8%`) on `Train-10` on-policy rollouts, `14B c1 SFT` dropped to **`33/114` (`28.95%`)** (`7W/39L` vs `7B SFT`, **`-28.07 pp, p=1.83e-6`**; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_14b_c1_sft.json)), and `14B c1 DPO` (`17` on-policy pairs, `0` dropped) scored **`32/114` (`28.07%`)** (`6W/7L` vs `14B SFT`, `p=1.0`; `5W/40L` vs `7B DPO`, **`-30.70 pp, p=7.88e-8`**; [JSON](stats/ood_c_qwen25_7b_v8_dpo_to_14b_c1_dpo.json)). Of `14B c1 SFT`'s `72` FAILs, **`43` were `missing_or_invalid_deliverable`, `28` `json_format_error`, `1` `loop_detected`**, and `0` hard-constraint violations (`11/27` clean controls failed outright). Because survival selection leaves only `42/114` feasible schedules, `14B`'s aggregate feasible gap (`22.52%`) is not directly comparable to `7B`.
6. **Strong template baseline.** Qwen2.5-7B `v4` SFT, `v4` DPO and `direct_v4_teacher` each passed **108/114** (94.74%, 0 FAIL). The three matched on verdict, score and gap for every task on A and C (186/186 agreements, 177/186 PASS). Of these three, only the teacher ran on B, bringing its total to 249/258 PASS. On C, `v8_nondom` `7B DPO` trailed `v4 SFT` (`0W/41L`, `-35.96 pp, p=9.09e-13`) and `Direct ILS` (`0W/18L`, `-15.79 pp, p=7.63e-6`).

## Selection Bias, Protocol Deviations & Redaction

- **Target shortfall & proof-cap rejection (`48/162 = 29.63%`)**: Builder targeted `120` tasks and exhausted available candidates at `114` (`91` primary + `23` reserve). All `48` excluded candidates ended `FEASIBLE` (unproven `OPTIMAL`) under the 60s wall / deterministic solver limits: **`clean` `0/27`, `order_scope` `0/27`, `material_delay` `2/27 (7.4%)`, `export_rush` `13/27 (48.1%)`, `machine_breakdown` `14/27 (51.9%)`, `compound_cascade` `19/27 (70.4%)`**. Conclusions apply only to proof-admissible tasks; `mk10` contributed `5` FJSP tasks.
- **Unregistered `c2` early stopping (protocol deviation)**: On internal `Holdout-2` (`la08, la09`, `8` tasks), `c1` (`lr=4e-5, ep=2, r=32`) finished at **`5/8` PASS** (`0%` froz, `0%` cleanFA), while `c2` (`lr=2e-5, ep=2, r=16`) was stopped early at `0/4` without a retained final JSON or stopping record. Raw `c1_holdout2.json` is withheld externally because it contains private paths and reference objectives.
- **Prior Phase 5 `d0` stacking deviation**: Disclosed in [Phase 5 README](../phase5/README_PHASE5.md) (`Base → merge SFT → merge DPO`). All Phase 6B stacked DPO runs used `eval_stacked_lora_p5.py` (merging SFT before DPO).
- **Redaction scope.** All 13 [per-task JSONs](ood_c/) omit reference and submitted objective values, host paths and account identifiers. Omitting both costs prevents reconstruction from the gap. Phase 5 and Phase 6A retain submitted costs only. The [SHA-256 manifest](phase6b_sha256_manifest.json) covers 31 files (13 runs, 16 paired reports and 2 summaries). The directory contains **33 files total**: those 31 hashed files, the manifest, and this README.
- **Power note**: Under Phase 5's `13% / 3%` discordant planning assumption, independent-task exact McNemar power at `n=114` is **`73.18%`** (before factory clustering).
