# Phase 6B · Preregistered Larger-Scale Sealed Lockbox (`OOD-C`)

Preregistered at [`docs/submission_kit/preregistration_phase6b.md`](../../../docs/submission_kit/preregistration_phase6b.md) (`c6d8423`, pushed unsquashed before evaluation) after Phase 5 (`5313631`) and Phase 6A (`98a05f6`). This panel contains **`114` tasks across `27` new factories** (`abz7–9`, `la27–40`, `mk10`, `swv01–05`, `yn1–4`, up to `30×10` and `20×20`), with **zero overlap** against Old-18 (`18`), `OOD-A` (`16`), and `OOD-B` (`16`) — **`77` distinct factories** and **`258` sealed tasks** (`59` new factories) across `OOD-A/B/C`.

- **Manifest SHA-256**: `f13be238b440af49adb6cb0e26fec76c13451e298803a9f70ac14fbd600b26e6` (external; verified `114/114` `CP-SAT OPTIMAL`, `proven_gap_pct=0`, 5-fixture calibrated).
- **Primary counts**: **`10` completed arms × `114` = `1,140` graded episodes** (`912` Ascend A3 + `228` CPU). Combined with historical (`1,310`) and Phase 5 (`2,592`), the primary master leaderboard totals **`5,042` distinct graded episodes** (**`5,186` cumulative** including the separate `144`-episode [Phase 6A](../phase6a/README_PHASE6A.md) reproduction).
- **Preregistered arms not run**: `Llama-3.1-8B-Instruct` (`v8_nondom_r32`) and `Qwen2.5-7B-Instruct v4 DPO` were not evaluated on `OOD-C` and are excluded from all counts.

## Leaderboard (`OOD-C`, `114` tasks, `27` factories)

All neural runs executed once on Ascend A3 at `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `temperature=0.0`, `seed=42`, `allow_python=True`, `python_timeout_s=15.0`. `FAIL` scores count as `0`. Gap percentages cover feasible (`PASS`/`PARTIAL`) schedules only. Full machine-generated tables live in [`phase6b_summary.md`](phase6b_summary.md) and [`phase6b_summary.json`](phase6b_summary.json).

| Arm | PASS/114 | % | PARTIAL | FAIL | avg_score | mean_gap | median_gap | p90_gap | max_gap | frozen_viol | clean_fa | clean_pass/27 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B `v4` SFT | **108/114** | 94.74 | 6 | 0 | 0.9784 | 3.04% | 0.00% | 2.26% | 143.44% | 0 | 0 | 27/27 |
| CPU `direct_v4_teacher` | **108/114** | 94.74 | 6 | 0 | 0.9784 | 3.04% | 0.00% | 2.26% | 143.44% | 0 | 0 | 27/27 |
| CPU `direct_ils` | 85/114 | 74.56 | 29 | 0 | 0.8903 | 29.18% | 0.00% | 75.07% | 671.35% | 0 | 0 | 27/27 |
| **Qwen3-8B `v8_nondom` DPO** | **83/114** | 72.81 | 24 | 7 | 0.8454 | 27.58% | 0.00% | 55.11% | 671.35% | 0 | 0 | 27/27 |
| Qwen3-8B `v8_nondom` SFT | 78/114 | 68.42 | 25 | 11 | 0.8106 | 28.03% | 0.00% | 59.29% | 671.35% | 0 | 0 | 26/27 |
| Qwen2.5-7B `v8_nondom` DPO | 67/114 | 58.77 | 41 | 6 | 0.8036 | 47.12% | 0.05% | 118.15% | 1024.60% | 0 | 0 | 27/27 |
| Qwen2.5-7B `N=39` off-policy ST | 65/114 | 57.02 | 42 | 7 | 0.7809 | 57.68% | 0.10% | 138.28% | 1467.44% | 0 | 0 | 27/27 |
| Qwen2.5-7B `v8_nondom` SFT | 65/114 | 57.02 | 41 | 8 | 0.7700 | 59.42% | 0.16% | 156.83% | 1467.44% | 0 | 0 | 27/27 |
| Qwen2.5-14B `c1` SFT | 33/114 | 28.95 | 9 | 72 | 0.3396 | 22.52% | 0.00% | 17.20% | 671.35% | 0 | 0 | 15/27 |
| Qwen2.5-14B `c1` DPO | 32/114 | 28.07 | 8 | 74 | 0.3225 | 25.02% | 0.00% | 44.75% | 671.35% | 0 | 0 | 14/27 |

## Key Findings & Paired Tests

All p-values are exact, two-sided, and unadjusted (`scripts/phase5_stats.py`, 10,000-draw factory-cluster bootstrap, seed `2027`).

1. **Primary H1 — NOT confirmed.** `Qwen2.5-7B` `v8_nondom` on-policy DPO vs SFT: `65 → 67/114` (`4W/2L`, `+1.75 pp`, 95% CI `[-1.72, +5.17] pp`, exact McNemar `p=0.6875`, factory sign `3/1, p=0.625`; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_dpo.json)). Zero frozen violations and `27/27` clean controls passed.
   - **Secondary continuous score**: `ΔScore = +0.0336` (`0.7700 → 0.8036`, 95% CI `[+0.0119, +0.0599]`), with **`75.57%`** of net score gain coming from non-PASS improvements (`FAIL→PARTIAL`: `43.09%`, `PARTIAL→PARTIAL`: `32.48%`).
   - **Outlier caveat on mean gap**: The `59.42% → 47.12%` (`-12.30 pp`) drop is dominated by a single `swv01` material-delay task (`1467.44% → 61.38%`). Excluding it across the `n=105` common feasible tasks flips the paired mean gap change from `-11.71 pp` to **`+1.57 pp`**, while bounded `ΔScore` remains **`+0.0307`**.
2. **Triple-lockbox `N=39` format-matched contrast — did NOT replicate on `OOD-C`.** All three panels used `--dpo-single-turn` (`N=39` pairs; [Phase 6A](../phase6a/README_PHASE6A.md) verified `0/144` diffs across nodes). Note: preregistration cites the weights-file SHA-256 (`f1a8895f...`) whereas eval metadata logs the aggregate directory SHA-256 (`30d7e7ca...`).
   - `OOD-A` (`72`): `66 vs 53` (`+18.06 pp`, `p=0.00235`; off-policy degraded SFT `60 → 53`, `7/13` of gap).
   - `OOD-B` (`72`): `62 vs 53` (`+12.50 pp`, `p=0.00391`).
   - `OOD-C` (`114`): **`67 vs 65` (`5W/3L`, `+1.75 pp`, `p=0.7266`; [JSON](stats/ood_c_qwen25_7b_v8_offpolicy_n39_st_to_dpo.json))**; off-policy tied SFT (`65 vs 65, 2W/2L, p=1.0`, `106/114` unchanged scores; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_offpolicy_n39_st.json)).
3. **Cross-family `Qwen3-8B` outperformed `Qwen2.5-7B` on larger-scale factories.** `Qwen3-8B` `v8_nondom` improved from `78 → 83/114` (`7W/2L`, `+4.39 pp`, `p=0.1797`, `ΔScore=+0.0349`, CI `[-0.0243, +0.1050]`; [JSON](stats/ood_c_qwen3_8b_v8_sft_to_dpo.json)), cutting `FAIL` `11 → 7`, recovering clean controls `26/27 → 27/27`, and beating `Qwen2.5-7B` DPO by **`+16` PASS**. Its feasible `mean_gap` (`27.58%`) and `p90_gap` (`55.11%`) were slightly lower than `Direct ILS` (`29.18%`, `75.1%`).
4. **Recalibrated `Qwen2.5-14B c1` execution collapse.** Despite scoring `51/72` (`70.8%`) on `Train-10` on-policy rollouts, `14B c1 SFT` dropped to **`33/114` (`28.95%`)** (`7W/39L` vs `7B SFT`, **`-28.07 pp, p=1.83e-6`**; [JSON](stats/ood_c_qwen25_7b_v8_sft_to_14b_c1_sft.json)), and `14B c1 DPO` (`17` on-policy pairs, `0` dropped) scored **`32/114` (`28.07%`)** (`6W/7L` vs `14B SFT`, `p=1.0`; `5W/40L` vs `7B DPO`, **`-30.70 pp, p=7.88e-8`**; [JSON](stats/ood_c_qwen25_7b_v8_dpo_to_14b_c1_dpo.json)). Of `14B c1 SFT`'s `72` FAILs, **`43` were `missing_or_invalid_deliverable`, `28` `json_format_error`, `1` `loop_detected`**, and `0` hard-constraint violations (`11/27` clean controls failed outright). Because survival selection leaves only `42/114` feasible schedules, `14B`'s aggregate feasible gap (`22.52%`) is not directly comparable to `7B`.
5. **Strong template baseline vs open exploration.** `Qwen2.5-7B v4 SFT` achieved **`108/114` (`94.74%`, `0` FAIL)**, matching `direct_v4_teacher` identically (`0W/0L`, `177/186` exact agreement across the two panels where `v4 SFT` was evaluated: `OOD-A` + `OOD-C`; `direct_v4_teacher` across all three panels `A+B+C` = `249/258`). By contrast, `v8_nondom` `7B DPO` trailed `v4 SFT` (`0W/41L`, `-35.96 pp, p=9.09e-13`) and `Direct ILS` (`0W/18L`, `-15.79 pp, p=7.63e-6`).

## Selection Bias, Protocol Deviations & Redaction

- **Target shortfall & proof-cap rejection (`48/162 = 29.63%`)**: Builder targeted `120` tasks and exhausted available candidates at `114` (`91` primary + `23` reserve). All `48` excluded candidates ended `FEASIBLE` (unproven `OPTIMAL`) under the 60s wall / deterministic solver limits: **`clean` `0/27`, `order_scope` `0/27`, `material_delay` `2/27 (7.4%)`, `export_rush` `13/27 (48.2%)`, `machine_breakdown` `14/27 (51.9%)`, `compound_cascade` `19/27 (70.4%)`**. Conclusions apply only to proof-admissible tasks; `mk10` contributed `5` FJSP tasks.
- **Unregistered `c2` early stopping (protocol deviation)**: On internal `Holdout-2` (`la08, la09`, `8` tasks), `c1` (`lr=4e-5, ep=2, r=32`) finished at **`5/8` PASS** (`0%` froz, `0%` cleanFA), while `c2` (`lr=2e-5, ep=2, r=16`) was stopped early at `0/4` without a retained final JSON or stopping record. Raw `c1_holdout2.json` is withheld externally because it contains private paths and reference objectives.
- **Prior Phase 5 `d0` stacking deviation**: Disclosed in [Phase 5 README](../phase5/README_PHASE5.md) (`Base → merge SFT → merge DPO`). All Phase 6B stacked DPO runs used `eval_stacked_lora_p5.py` (merging SFT before DPO).
- **Redaction scope**: All `10` published JSONs in [`ood_c/`](ood_c/) use a strict allowlist that strips **`optimal_objective`**, **`objective_value`** (preventing reference reconstruction via `objective / (1 + gap)`), host paths, and account identifiers (`0` hits verified in [`phase6b_sha256_manifest.json`](phase6b_sha256_manifest.json)). Note: Phase 5 and Phase 6A JSONs still retain `objective_value` (with `optimal_objective` redacted).
- **Power note**: Under Phase 5's `13% / 3%` discordant planning assumption, independent-task exact McNemar power at `n=114` is **`73.18%`** (before factory clustering).
