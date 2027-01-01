# Phase 8 · Post-hoc Extensions and Diagnostic Ablations on `OOD-D`

**These are post-hoc results. They do not replace or amend the locked, preregistered [Phase 7](../phase7/README_PHASE7.md) results.** All arms were run after the Phase 7 scores were known, on the same panel. The Phase 7 record stands, including the failed Llama-3.1-8B replication (DPO `0/48`).

Phase 8 asks two questions:

1. Does the frozen Phase 7 recipe also work for Qwen2.5-14B-Instruct?
2. Why did Llama-3.1-8B-Instruct collapse after DPO, and does a gentler DPO run avoid it?

- **Panel.** The same 48 `OOD-D` tasks from 12 factories, manifest SHA-256 `c7d4cdf76e2c467c095a2d488c084aae3d8c20c9123f185dba05aad42c931552`. Phase 8 adds no tasks or factories.
- **Episodes.** 8 arms × 48 tasks = **384 post-hoc episodes**, greedy decoding, seed 42, one run per task, on an Ascend NPU.

| Evidence | Status | Primary episodes | Cumulative, incl. 144 Phase 6A |
| --- | --- | ---: | ---: |
| Phases 1–6B ([master leaderboard](../../../demo_outputs/master_cross_vendor_leaderboard.md)) | Unchanged | 5,384 | 5,528 |
| [Phase 7](../phase7/README_PHASE7.md) `OOD-D` | Preregistered | 624 | 624 |
| Phase 8 `OOD-D` (this report) | **Post-hoc** | 384 | 384 |
| **Total** | | **6,392** | **6,536** |

## Results (`OOD-D`, 48 tasks, 12 factories)

No arm had a frozen-prefix violation. The no-feedback baseline `blind_v4` passed 12/48 in Phase 7, which is also its design cap (25%).

| Arm | PASS/48 | % | Mean checks | Mean solves |
| --- | ---: | ---: | ---: | ---: |
| [Qwen2.5-14B Base](ood_d_ext/qwen25_14b_base.json) | 0 | 0.00 | 0.08 | 0.08 |
| [Qwen2.5-14B SFT](ood_d_ext/qwen25_14b_sft.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Qwen2.5-14B DPO](ood_d_ext/qwen25_14b_dpo.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Qwen2.5-14B DPO, shuffled feedback](ood_d_ext/qwen25_14b_shuffled.json) | 0 | 0.00 | 1.75 | 1.00 |
| [Llama-3.1-8B DPO Fix A, single-turn](ood_d_ext/llama31_8b_dpo_fix_lr5e6_b02_ep1_st.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Llama-3.1-8B DPO Fix A, shuffled feedback](ood_d_ext/llama31_8b_dpo_fix_lr5e6_b02_ep1_st_shuffled.json) | 0 | 0.00 | 1.75 | 1.00 |
| [Llama-3.1-8B DPO Fix B, full-turn](ood_d_ext/llama31_8b_dpo_fix_lr5e6_b02_ep1_ft.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Llama-3.1-8B DPO Fix B, shuffled feedback](ood_d_ext/llama31_8b_dpo_fix_lr5e6_b02_ep1_ft_shuffled.json) | 0 | 0.00 | 1.75 | 1.00 |

### Qwen2.5-14B-Instruct

The 14B model used the frozen Phase 7 recipe without changes. PASS went `0 → 48 → 48` across Base, SFT and DPO. DPO beat `blind_v4` by +75.00 pp (12/0 factories, p=0.000488281) but added nothing to SFT. Base made no check or solve call in 44 of the 48 tasks.

This does not reverse the 14B collapse on [`OOD-C`](../phase6b/README_PHASE6B.md) (33 → 32/114). That panel has a different task interface and was not rerun.

## Llama-3.1-8B DPO collapse

### What went wrong

A probe on **Train-10** prompts compared the raw replies of the two Phase 7 models. It used no `OOD-D` prompts or outputs.

| Model | Raw reply |
| --- | --- |
| `SFT_MERGED` | `{"thought":"","tool":"check_dispatch","args":{"schedule":[]}}<\|eot_id\|>` |
| `DPO_COLLAPSED_LR2E5_B01` (Phase 7 DPO) | `{"thought":"","tool":"check_dispatch","args":["schedule"]}<\|eot_id\|>` |

The replies diverge at one JSON token, `{` → `[`, which turns `args` from an object into an array. The [action parser](../../../resched_bench/agent_runner.py) accepts the first string and rejects the second with `Action JSON missing dict field 'args'`. The Phase 7 evaluator ends an episode on any invalid action, so this error on the first reply produces a FAIL with no check or solve call.

The published traces fit this explanation. Phase 7 found that 44 of the 48 Llama DPO traces matched Llama Base, which left the four `swv09` tasks open. Those four match Qwen2.5-14B Base, which also made no call there.

### Two post-hoc fixes

Both fixes start from the same merged SFT model as Phase 7.

| | Phase 7 DPO | Fix A | Fix B |
| --- | ---: | ---: | ---: |
| Learning rate | 2e-5 | 5e-6 | 5e-6 |
| DPO beta | 0.1 | 0.2 | 0.2 |
| Epochs | 1.5 | 1.0 | 1.0 |
| Pair scope | single-turn | single-turn | full-turn |
| Training `logps/chosen` | −4.74 | −0.000527 | not reported |
| `OOD-D` PASS/48 | **0** | **48** | **48** |
| Shuffled feedback PASS/48 | 0 | 0 | 0 |

The low `logps/chosen` in the Phase 7 run means DPO had made even the preferred replies unlikely. Fix A kept them close to certain.

**What is established:** the malformed `args` value explains the immediate failure, and the gentler settings avoid it. **What is not:** learning rate, beta and epochs changed together, so these runs cannot say which one caused the collapse.

## Four models at 48/48

| Model | SFT | DPO | DPO, shuffled | DPO status |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-7B | 48 | 48 | 0 | Phase 7, preregistered |
| Qwen3-8B | 47 | 48 | 0 | Phase 7, preregistered |
| Qwen2.5-14B | 48 | 48 | 0 | Phase 8, post-hoc |
| Llama-3.1-8B, Phase 7 recipe | 48 | **0** | 0 | Phase 7, preregistered, **failed** |
| Llama-3.1-8B, Fix A and Fix B | 48 | 48 | 0 | Phase 8, post-hoc fix |

With the post-hoc Llama fix, all four models reach 48/48 with zero frozen-prefix violations, and all score 0/48 on shuffled feedback. SFT alone had already reached 48/48 for Qwen2.5-7B, Qwen2.5-14B and Llama.

## All 8 paired contrasts

Changes are candidate minus baseline on the same 48 tasks, using the Phase 7 [statistics script](../../../scripts/phase5_stats.py) (10,000 whole-factory bootstrap draws, seed 2027). The p-values are descriptive because none of these contrasts was preregistered, and no multiplicity correction was applied.

| Baseline → candidate | PASS | Factory W/L | Factory sign p | ΔPASS pp [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| [14B · `blind_v4` → DPO](stats/qwen25_14b_blind_to_dpo.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] |
| [14B · shuffled → DPO](stats/qwen25_14b_shuffled_to_dpo.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] |
| [14B · Base → SFT](stats/qwen25_14b_base_to_sft.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] |
| [14B · SFT → DPO](stats/qwen25_14b_sft_to_dpo.json) | 48 → 48 | 0/0 | 1.0 | 0.00 [0.00, 0.00] |
| [Llama Fix A · `blind_v4` → DPO](stats/llama31_8b_fix_st_blind_to_dpo.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] |
| [Llama Fix A · shuffled → DPO](stats/llama31_8b_fix_st_shuffled_to_dpo.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] |
| [Llama Fix B · `blind_v4` → DPO](stats/llama31_8b_fix_ft_blind_to_dpo.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] |
| [Llama Fix B · shuffled → DPO](stats/llama31_8b_fix_ft_shuffled_to_dpo.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] |

## Limits

- **The panel was no longer blind.** The Phase 7 `OOD-D` score prompted the Llama investigation, and the fixes were scored on that same panel. Confirming them would need new factories.
- **The fixes restore SFT behavior and show no gain from DPO.** On all 48 tasks, Fix A, Fix B, 14B SFT and 14B DPO have the same `trace_sha256` as Llama SFT in Phase 7. The models carry out the same learned workflow step for step, so their agreement is not four independent discoveries.
- **The shuffled result was guaranteed.** As in Phase 7, `shuffled PASS <= 48 - real PASS`. Once real PASS is 48, the shuffled score must be 0, so the −100 pp drop is not independent causal evidence.
- **The sample is small.** There are 12 factories from one source family and one training seed. Zero-width intervals mean every factory changed by the same amount and should not be read as high precision.
- **Probe and training logs are not published here.** The raw replies and `logps/chosen` values above are transcribed from those logs and are not covered by the hash manifest.

## Files

The [SHA-256 manifest](phase8_sha256_manifest.json) covers **17 files** (8 runs, 8 paired reports and [`phase8_summary.json`](phase8_summary.json)). With the manifest and this README, the directory holds **19 files**. As in Phase 7, per-task files omit world labels, objective values and raw replies, so they support recomputing the statistics but not regrading the schedules.
