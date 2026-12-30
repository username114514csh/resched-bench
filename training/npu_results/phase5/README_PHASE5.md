# Phase 5 · Preregistered evaluation on two sealed lockboxes

Phase 5 tested frozen Phase 4b checkpoints, new training seeds, a pair-count-matched DPO control and a 14B scale run on 144 unseen tasks from 32 new factories. The [preregistration](../../../docs/submission_kit/preregistration_phase5.md) was committed at `046415e` before evaluation. [Amendment 1](../../../docs/submission_kit/preregistration_phase5_amendment1.md) was committed at `fd0d11c`, before the off-policy control was run on OOD-B.

The preregistration and Amendment 1 commits carry local timestamps and were kept local pending final push (so both hashes remain intact without squash/rebase/amend).

**The primary hypothesis was not confirmed.** On OOD-A, on-policy DPO raised Qwen2.5-7B from 60/72 to 66/72, with exact McNemar `p = 0.1094`. A secondary contrast against an off-policy pipeline with the same pair count held on both lockboxes.

All model training and evaluation ran on Ascend A3. Every evaluation used `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576` and `temperature=0`; recorded evaluation seeds match each run's training seed (`42`, `101`, or `202` — 12 OOD-A runs record `101` or `202`).

## Lockboxes

| Panel | Tasks | Factories | Clean controls | FJSP | Rejected draws | Manifest SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| OOD-A | 72 | 16 | 12 | 12 | 4/76 | `46db147cd20ea66b7ebf51ecfb2747abb66f54f2a963a53597681d9634da4408` |
| OOD-B | 72 | 16 | 13 | 12 | 5/77 | `d9cb46924dbadf81e92835f9ce8c7dafbb9818fdcb3e566a4e26594730e9958c` |

### Stratum-level proof rejections (external sealed manifests)

All 9 rejected draws were `Reschedule status 'FEASIBLE', OPTIMAL required` (non-optimal CP-SAT proof within the fixed deterministic limit; no reserve factories used).

| Panel | Scenario stratum | Accepted | Rejected | Fraction rejected |
| --- | --- | ---: | ---: | ---: |
| OOD-A | `compound_cascade` | 11 | 2 | 2/13 (15.4%) |
| OOD-A | `export_rush_order` | 13 | 1 | 1/14 (7.1%) |
| OOD-A | `machine_breakdown` | 12 | 1 | 1/13 (7.7%) |
| OOD-A | `clean_no_conflict` / `material_delay` / `order_scope_change` | 12 / 12 / 12 | 0 / 0 / 0 | 0.0% |
| OOD-B | `compound_cascade` | 10 | 3 | 3/13 (23.1%) |
| OOD-B | `export_rush_order` | 13 | 1 | 1/14 (7.1%) |
| OOD-B | `material_delay` | 12 | 1 | 1/13 (7.7%) |
| OOD-B | `clean_no_conflict` / `machine_breakdown` / `order_scope_change` | 13 / 12 / 12 | 0 / 0 / 0 | 0.0% |

The sealed manifests are stored outside this repository. Raw `optimal_objective` fields are redacted from published `ood_a/` and `ood_b/` JSONs; however, post-evaluation feasible `objective_value` and `optimality_gap_pct` remain present for auditability (disclosed here as a deviation from strict non-reconstructibility of `J*`). Task, factory, clean-control and FJSP counts can be checked in any panel JSON linked below.

## Episode ledger

| Block | Ascend A3 arms | CPU arms | Episodes |
| --- | ---: | ---: | ---: |
| OOD-A | 21 | 2 | 1,656 |
| OOD-B | 11 | 2 | 936 |
| **Phase 5** | **32 (2,304 episodes)** | **4 (288 episodes)** | **2,592** |
| Historical (Phases 1–4b and v9) | | | 1,310 |
| **Grand total** | | | **3,902** |

The WP3 CPU gate used another 60 + 59 training-factory tasks. They are reported separately and excluded from these totals.

## Primary result · H1 on OOD-A

H1 compared on-policy DPO with its own SFT checkpoint for Qwen2.5-7B-Instruct, `v8_r32_nondom`, seed 42. Confirmation required `p < 0.05` and a bootstrap lower bound above zero.

| SFT → DPO | Δ PASS | Wins / losses | McNemar p | Factory-clustered 95% CI | Verdict |
| ---: | ---: | ---: | ---: | ---: | --- |
| 60/72 → 66/72 | +8.33 pp | 8 / 2 | [0.1094](stats/ood_a_qwen25_7b_v8_42_sft_to_dpo.json) | [0.00, +17.65] pp | **Not confirmed** |

Both criteria failed. The preregistration estimated roughly 40–49% power for this design, so the result does not establish a zero effect. None of the secondary results below changes the verdict.

## Secondary results

The p-values in this section are raw, with no multiplicity adjustment.

### N=39 pair-count-matched pipeline control

Both arms started from the same Qwen2.5-7B seed 42 SFT checkpoint and used 39 DPO pairs.

| Lockbox | Off-policy → on-policy | Δ PASS | Wins / losses | McNemar p | Factory sign test | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OOD-A | 53/72 → 66/72 | +18.06 pp | 15 / 2 | [0.00235](stats/ood_a_qwen25_7b_v8_42_offpolicy_to_dpo.json) | 10 / 1, p=0.0117 | [+8.00, +28.77] pp |
| OOD-B | 53/72 → 62/72 | +12.50 pp | 9 / 0 | [0.00391](stats/ood_b_qwen25_7b_v8_42_offpolicy_to_dpo.json) | 7 / 0, p=0.0156 | [+5.26, +21.92] pp |

**Format-confound check (Phase 6A, `0/144` diffs).** [Phase 6A](../phase6a/README_PHASE6A.md) (`f32f3ac`) verified that the Phase 5 `offpolicy_dpo_n39` run had **already** passed `--dpo-single-turn` (`training/run_lora_sft_dpo.py:232-238`), so both arms were single-turn forks (`N=39`, `0` dropped pairs). Independent retraining on a separate physical Ascend A3 node reproduced the exact `adapter_model.safetensors` bytes (`f1a8895fec48c31c94b364609ff461136a86bf93b27ef62aae4f371bd9aeabd8`) and **`0/144` exact verdict & score diffs** (`OOD-A` 53/72, `OOD-B` 53/72; 144 replication episodes counted separately from the 3,902 primary total). The contrast therefore compares **format-matched, pair-count-matched** arms differing in **pair origin/distribution** (model-sampled on-policy errors vs static synthetic off-policy pairs).

The off-policy arm also fell below SFT on OOD-A, from 60 to 53 ([0 wins, 7 losses, p=0.0156](stats/ood_a_qwen25_7b_v8_42_sft_to_offpolicy.json)). Part of the OOD-A gap is therefore damage from off-policy DPO. On OOD-B the off-policy arm and SFT were close, at 53 and 54 ([p=1.0](stats/ood_b_qwen25_7b_v8_42_sft_to_offpolicy.json)).

### Three training seeds on OOD-A

These are descriptive means ± sample SD over seeds 42, 101 and 202. No pooled p-value was computed.

| Family | SFT PASS | DPO PASS | SFT mean score | DPO mean score | SD change |
| --- | ---: | ---: | ---: | ---: | --- |
| [Qwen2.5-7B](stats/ood_a_qwen25_7b_v8_multi_seed.json) | 86.11% ± 6.05 | 88.43% ± 6.85 | 0.9466 | 0.9549 | Slightly wider |
| [Llama-3.1-8B](stats/ood_a_llama31_8b_v8_multi_seed.json) | 85.19% ± 10.24 | 90.74% ± 1.60 | 0.9492 | 0.9695 | **6.4× narrower** |
| [Qwen3-8B](stats/ood_a_qwen3_8b_v8_multi_seed.json) | 82.41% ± 11.56 | 81.94% ± 7.22 | 0.9377 | 0.9363 | 1.6× narrower |

| Family | Seed | SFT → DPO | Wins / losses | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 42 | 60 → 66 | 8 / 2 | [0.1094](stats/ood_a_qwen25_7b_v8_42_sft_to_dpo.json) |
| Qwen2.5-7B | 101 | 59 → 58 | 2 / 3 | [1.0](stats/ood_a_qwen25_7b_v8_101_sft_to_dpo.json) |
| Qwen2.5-7B | 202 | 67 → 67 | 0 / 0 | [1.0](stats/ood_a_qwen25_7b_v8_202_sft_to_dpo.json) |
| Llama-3.1-8B | 42 | 67 → 66 | 0 / 1 | [1.0](stats/ood_a_llama31_8b_v8_42_sft_to_dpo.json) |
| Llama-3.1-8B | 101 | 53 → 64 | 12 / 1 | [0.00342](stats/ood_a_llama31_8b_v8_101_sft_to_dpo.json) |
| Llama-3.1-8B | 202 | 64 → 66 | 3 / 1 | [0.625](stats/ood_a_llama31_8b_v8_202_sft_to_dpo.json) |
| Qwen3-8B | 42 | 62 → 62 | 1 / 1 | [1.0](stats/ood_a_qwen3_8b_v8_42_sft_to_dpo.json) |
| Qwen3-8B | 101 | 50 → 53 | 5 / 2 | [0.4531](stats/ood_a_qwen3_8b_v8_101_sft_to_dpo.json) |
| Qwen3-8B | 202 | 66 → 62 | 1 / 5 | [0.2188](stats/ood_a_qwen3_8b_v8_202_sft_to_dpo.json) |

Three seeds give only a rough estimate of spread. The Llama reduction comes mainly from its weakest SFT seed, 101, which recovered 11 tasks. **Llama seed 42 DPO is a mixed-source replication (9 on-policy + 13 reference-chosen pairs).** DPO for Llama and Qwen3 seed 101 ran two epochs, on 10 and 8 pairs. The other new 7B/8B on-policy runs used one epoch.

### Seed 42 on OOD-B

| Family | SFT → DPO | Δ PASS | Wins / losses | McNemar p | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 54/72 → 62/72 | +11.11 pp | 8 / 0 | [0.00781](stats/ood_b_qwen25_7b_v8_42_sft_to_dpo.json) | 0.8957 → 0.9479 |
| Llama-3.1-8B | 62/72 → 64/72 | +2.78 pp | 2 / 0 | [0.5](stats/ood_b_llama31_8b_v8_42_sft_to_dpo.json) | 0.9474 → 0.9647 |
| Qwen3-8B | 63/72 → 64/72 | +1.39 pp | 1 / 0 | [1.0](stats/ood_b_qwen3_8b_v8_42_sft_to_dpo.json) | 0.9689 → 0.9719 |

All three families improved in direction. Only the Qwen2.5-7B difference was significant, and OOD-B was not the preregistered H1 panel.

### The frozen v4 recipe and scripted baselines

| Arm | OOD-A PASS | OOD-A score / gap | OOD-B PASS | OOD-B score / gap |
| --- | ---: | ---: | ---: | ---: |
| `direct_v4_teacher` (CPU script) | [69/72](ood_a/cpu_direct_v4_teacher_ood_a.json) | 0.9848 / 2.32% | [72/72](ood_b/cpu_direct_v4_teacher_ood_b.json) | 0.9988 / 0.08% |
| `direct_ils` (CPU script) | [67/72](ood_a/cpu_direct_ils_ood_a.json) | 0.9760 / 3.26% | [64/72](ood_b/cpu_direct_ils_ood_b.json) | 0.9724 / 3.34% |
| Qwen2.5-7B v4 SFT | [69/72](ood_a/qwen25_7b_sft_v4_s42_ood_a.json) | 0.9848 / 2.32% | Not run | |
| Qwen2.5-7B v4 DPO | [69/72](ood_a/qwen25_7b_dpo_v4_s42_ood_a.json) | 0.9848 / 2.32% | Not run | |

The older v4 template recipe remained the strongest LLM arm on OOD-A. Its SFT checkpoint matched the teacher script on every task verdict and score, and beat `v8_nondom` SFT by 69 to 60 (11 wins, 2 losses, p=0.0225). That comparison is unregistered. We recomputed it from the two panel JSONs, and its factory sign test was 7 / 2 with p=0.1797. **No LLM arm beat the teacher script on either lockbox.**

## Negative results

### WP4 · Qwen2.5-14B on OOD-B

Because H2 was canceled at the CPU gate, OOD-B passed to WP4 unopened per `preregistration_phase5.md` §4. The 14B runs reused the 7B SFT settings (`lr=8e-5`, 3 epochs) without a new search.

| Arm | PASS / PARTIAL / FAIL | Mean score | Mean gap | Median gap | Clean controls passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7B v8 DPO, reference | [62 / 9 / 1](ood_b/qwen25_7b_dpo_v8_nondom_r32_s42_ood_b.json) | 0.9479 | 6.23% | 0.00% | 13/13 |
| 14B three-module SFT | [44 / 14 / 14](ood_b/qwen25_14b_sft_v8_nondom_r32_s42_ood_b.json) | 0.7188 | 30.17% | 0.00% | 12/13 |
| 14B three-module DPO | [45 / 12 / 15](ood_b/qwen25_14b_dpo_v8_nondom_r32_s42_ood_b.json) | 0.7240 | 23.93% | 0.00% | 12/13 |
| 14B four-module SFT | [52 / 9 / 11](ood_b/qwen25_14b_sft_v9_nondom_r32_s42_ood_b.json) | 0.7900 | 431.61% | 0.00% | 11/13 |
| 14B four-module DPO | [55 / 7 / 10](ood_b/qwen25_14b_dpo_v9_nondom_r32_s42_ood_b.json) | 0.8182 | 30.24% | 0.00% | 11/13 |

- The three-module 14B DPO arm lost to 7B three-module DPO on 17 tasks and won none ([p=1.53e-5](stats/ood_b_qwen25_14b_v8_42_scale_dpo.json)). The cross-recipe four-module 14B DPO arm (55/72) trailed 7B three-module DPO (62/72) with 5 wins and 12 losses ([−9.72 pp, 95% CI [−21.62, +1.45] pp, p=0.1435](stats/ood_b_qwen25_14b_v9_42_vs_7b_v8_dpo.json)). Both 14B DPO arms missed the preregistered scale gate and Round 2 was not started.
- Neither 14B DPO run improved significantly on its SFT checkpoint ([p=1.0](stats/ood_b_qwen25_14b_v8_42_sft_to_dpo.json) and [p=0.5488](stats/ood_b_qwen25_14b_v9_42_sft_to_dpo.json)).
- Two outliers skew the four-module 14B mean gaps: SFT `ood_b_mk09_compound_cascade_s60063` returned J=38334 (gap 25456.0%; remaining feasible mean 14.54%), and DPO `ood_b_mk08_machine_breakdown_s60040` returned J=4214 (gap 1514.6%; remaining feasible mean 5.91%).
- Hyperparameter mismatch is one untested explanation. We did not run a 14B hyperparameter search, so these results do not rank 14B against 7B in general.

### WP3 · H2 closed-loop refinement gate

H2 had to pass a CPU gate before using any Ascend A3 time. Both designs missed it, and the 2-Strike rule canceled H2 with **0 NPU hours** spent.

| Design | Tasks | ILS | Refinement | Wins / losses | McNemar p | Gate outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [1 · v0.3 coupled](wp3/design1_summary.json) | 60 | 60/60 | 60/60 | 0 / 0 | 1.0 | No headroom |
| [2 · v0.4 hard tier](wp3/design2_summary.json) | 59 | 51/59 | 53/59 | 3 / 1 | 0.625 | 8/59 = 13.6% headroom (< 15%), net +2 (< +6) |

The preregistered label for this outcome is “equal-time ILS dominates”. It describes the gate decision and does not imply statistical superiority.

**Protocol deviation.** Design 2 planned 60 proven-optimal tasks and used 59. Slot 29 stayed `FEASIBLE` in the optimality proof after at least 15 draws at 60 seconds each, and was excluded without substitution.

## Safety checks

Every Phase 5 arm recorded zero frozen-prefix violations and zero clean false alarms. A clean control can still fail through a missing or malformed deliverable, so PASS counts are shown beside the false-alarm rate. All OOD-A arms passed 12/12 clean controls. On OOD-B, all 7B, 8B and CPU arms passed 13/13, and the 14B arms passed 12/13 (three-module) and 11/13 (four-module). Mean and median gaps cover feasible schedules only and exclude FAILs; exact per-arm `unscheduled_fail_ids` are published in `stats/*.json` and each linked panel JSON.

## Infrastructure record

- **Unstacked LoRA retry (protocol deviation).** The initial evaluation batch (logged as `d0` in Amendment 1) applied frozen stacked DPO adapters (`Qwen2.5-7B s42` primary H1, `Qwen3-8B s42`, `Llama-3.1-8B s42` and `v4`) directly onto unmerged base weights without merging SFT first. Early partial FAIL scores were visible during the one-hour health check that caught the bug. Although a script bug is outside the listed infrastructure faults in `preregistration_phase5.md`, the affected runs were rerun cleanly with Base → merge SFT → merge DPO; later batches used that order from the start.
- **Stacking metadata.** Only the 8 frozen-adapter stacked evals record `stacked_eval: true` in JSON; the remaining 9 DPO runs (`offpolicy_n39` on OOD-A, new seeds `101`/`202`, and `14B`) stacked in memory during training-and-eval and are logged in the external run ledger.
- **Adapters.** All 17 newly trained Phase 5 adapters passed SHA-256 verification (`ok=True`).
- **Compute.** The main pool used about 41.1 h. The secondary pool logged about 52.2 h, which includes concurrent workloads outside Phase 5. All four task-owned nodes were verified STOPPED.

The adapter check, node status, stacking provenance for non-`stacked_eval` runs and pool hours come from the external run ledger. They cannot be recomputed from the JSON files here.

## Reproduce the statistics

From the repository root:

```bash
python scripts/phase5_stats.py compare \
  --baseline training/npu_results/phase5/ood_a/qwen25_7b_sft_v8_nondom_r32_s42_ood_a.json \
  --candidate training/npu_results/phase5/ood_a/qwen25_7b_dpo_v8_nondom_r32_s42_ood_a.json
```

Paired tests use exact McNemar, a factory sign test and 10,000 factory-clustered bootstrap draws with seed 2027. The [master leaderboard](../../../demo_outputs/master_cross_vendor_leaderboard.md) lists every Phase 5 arm.
