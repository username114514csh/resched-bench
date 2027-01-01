# Phase 7 · Preregistered Hidden-Feedback Lockbox (`OOD-D Hard-Feedback`)

Phase 7 asks whether an agent can use tool feedback that it cannot infer from its workspace. The design was preregistered in [`preregistration_phase7.md`](../../../docs/submission_kit/preregistration_phase7.md) (commit `5268e71`, 2027-01-01 20:18 +0800, pushed before any model was evaluated on `OOD-D`).

- **Panel.** 12 new factories (`swv06–swv17`) × 4 hidden worlds = **48 tasks**. No factory ID or source hash overlaps the 77 earlier factories. All 12 were accepted in the fixed candidate order `swv06–swv20`, with none rejected.
- **Manifest SHA-256.** `c7d4cdf76e2c467c095a2d488c084aae3d8c20c9123f185dba05aad42c931552` (the manifest stays outside the repository).
- **Episodes.** 13 arms × 48 tasks = **624 episodes** (576 Ascend A3 + 48 CPU).

| Evidence | Primary episodes | Cumulative, incl. 144 Phase 6A | Distinct factories | Sealed tasks |
| --- | ---: | ---: | ---: | ---: |
| Phases 1–6B ([master leaderboard](../../../demo_outputs/master_cross_vendor_leaderboard.md)) | 5,384 | 5,528 | 77 | 258 |
| Phase 7 `OOD-D` (this report) | 624 | 624 | 12 | 48 |
| **Total** | **6,008** | **6,152** | **89** | **306** |

The master leaderboard stays at 5,384. `OOD-D` uses a different task interface and a binary score, so its episodes are reported only here.

## Design

Each factory has two material lots that may arrive late. The four worlds (`00`, `01`, `10`, `11`) cover every combination, and all four show the agent an identical workspace. CP-SAT proved each world's optimum and showed that no two worlds in a factory share a passing schedule. One fixed submission can therefore pass at most one world in four, which caps any blind policy at **25%**.

- **Tools.** At most two `check_dispatch` calls, two `solve` calls (a 10-second CP-SAT solve using the release times supplied by the agent) and one final `submit_schedule`, within five turns. A malformed or invalid action ends the episode as a FAIL with no retry.
- **PASS.** The schedule must be feasible, keep the frozen prefix and come within 10% of the proven optimum.
- **Baseline.** `blind_v4` is a CPU solver that sees no feedback. It passes the no-delay world in each factory, for 12/48 (25%).
- **Training.** Each family was trained on Train-10 v2 only (`val=test=ood=0`) with LoRA r=32, alpha=64 and seed 42. DPO used `--dpo-single-turn` on top of the merged SFT model. Evaluation was greedy, with one run per task.

| Train-10 v2 file | Rows | SHA-256 |
| --- | ---: | --- |
| `sft_train.jsonl` | 200 | `1d926cc1664137706a94ebd18da3284fe78fa6b6a4109ea9c1e42eb7b9d09750` |
| `dpo_train.jsonl` | 50 | `d0aefd5f7831d091a6adeefd69c5e9dba729c3c9d67df3f339f37799b1516a4d` |
| `manifest.json` | — | `cc4f4e293cba19b088c4b6c724e7d914cfca267451cc4893488702eeacc2e689` |

## Results (`OOD-D`, 48 tasks, 12 factories)

No arm had a frozen-prefix violation. Model and adapter SHA-256 digests are in the `eval_config` of each linked file.

| Arm | PASS/48 | % | Mean checks | Mean solves |
| --- | ---: | ---: | ---: | ---: |
| [CPU `blind_v4`](ood_d/blind_v4.json) | 12 | 25.00 | 0.00 | 1.00 |
| [Qwen2.5-7B Base](ood_d/qwen25_7b_base.json) | 4 | 8.33 | 1.02 | 0.75 |
| [Qwen2.5-7B SFT](ood_d/qwen25_7b_sft.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Qwen2.5-7B DPO](ood_d/qwen25_7b_dpo.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Qwen2.5-7B DPO, shuffled feedback](ood_d/qwen25_7b_shuffled.json) | 0 | 0.00 | 1.75 | 1.00 |
| [Qwen3-8B Base](ood_d/qwen3_8b_base.json) | 22 | 45.83 | 1.69 | 1.19 |
| [Qwen3-8B SFT](ood_d/qwen3_8b_sft.json) | 47 | 97.92 | 1.71 | 0.98 |
| [Qwen3-8B DPO](ood_d/qwen3_8b_dpo.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Qwen3-8B DPO, shuffled feedback](ood_d/qwen3_8b_shuffled.json) | 0 | 0.00 | 1.75 | 1.00 |
| [Llama-3.1-8B Base](ood_d/llama31_8b_base.json) | 1 | 2.08 | 0.00 | 0.00 |
| [Llama-3.1-8B SFT](ood_d/llama31_8b_sft.json) | **48** | 100.00 | 1.75 | 1.00 |
| [Llama-3.1-8B DPO](ood_d/llama31_8b_dpo.json) | **0** | 0.00 | 0.00 | 0.00 |
| [Llama-3.1-8B DPO, shuffled feedback](ood_d/llama31_8b_shuffled.json) | 0 | 0.00 | 0.00 | 0.00 |

## Hypothesis verdicts

Each family is analyzed separately, with no cross-family pooling. H1 is decided by a two-sided exact sign test over the 12 factories and also requires a positive ΔPASS and a factory-bootstrap 95% CI above zero.

| Hypothesis | Family | PASS/48 | ΔPASS [95% CI for H1] | Factory W/L, sign p | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| **H1 primary.** DPO vs `blind_v4` | Qwen2.5-7B | 12 → 48 | +75.00 pp [+75.00, +75.00] | 12/0, p=0.000488 | **Supported** |
| **H1 replication 1** | Qwen3-8B | 12 → 48 | +75.00 pp [+75.00, +75.00] | 12/0, p=0.000488 | **Supported** |
| **H1 replication 2** | Llama-3.1-8B | 12 → 0 | −25.00 pp [−25.00, −25.00] | 0/12, p=0.000488 | **Failed**, significantly worse than the baseline |
| **H2.** Real vs shuffled feedback, same DPO weights | Qwen2.5-7B | 48 → 0 | −100.00 pp | 0/12, p=0.000488 | Met the 25 pp threshold, but the drop was guaranteed (see below) |
| **H2** | Qwen3-8B | 48 → 0 | −100.00 pp | 0/12, p=0.000488 | Same |
| **H2** | Llama-3.1-8B | 0 → 0 | 0.00 pp | 0/0, p=1.0 | Not met and uninformative |
| **H3, descriptive.** Base < SFT ≤ DPO | Qwen2.5-7B | 4 → 48 → 48 | +91.67, 0.00 pp | | Order holds |
| **H3** | Qwen3-8B | 22 → 47 → 48 | +52.08, +2.08 pp | | Order holds |
| **H3** | Llama-3.1-8B | 1 → 48 → 0 | +97.92, −100.00 pp | | Order broken by DPO |

### Llama-3.1-8B DPO collapse

Llama DPO failed all 48 tasks without making a check or solve call, so every episode ended at its first action. In 44 tasks (11 factories) its `trace_sha256` equals the Llama Base hash for the same task. The evaluator adds only parseable replies to the trace, so the likely explanation is that neither model's first reply could be parsed. For the four `swv09` tasks, the published files cannot separate an unparseable reply from an invalid action or a rejected schedule. The SFT model it was trained from passed **48/48** (vs Base 1/48, 12/0 factories, p=0.000488; vs `blind_v4`, +75.00 pp, 12/0, p=0.000488). The comparison with `blind_v4` is supplementary because H1 was registered for DPO.

The failure appeared after single-turn DPO, but its cause has not been isolated. Both Qwen families used the same DPO recipe and did not collapse. The raw replies are not published.

## All 13 paired contrasts

Changes are candidate minus baseline on the same 48 tasks. CIs use 10,000 whole-factory bootstrap draws (seed 2027, [script](../../../scripts/phase5_stats.py)). McNemar p-values are descriptive only.

| Baseline → candidate | PASS | Factory W/L | Factory sign p | ΔPASS pp [95% CI] | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5 H1 · `blind_v4` → DPO](stats/qwen25_7b_h1_blind_to_dpo.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] | 2.91e-11 |
| [Qwen2.5 H2 · shuffled → DPO](stats/qwen25_7b_h2_shuffled_to_dpo.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] | 7.11e-15 |
| [Qwen2.5 H3 · Base → SFT](stats/qwen25_7b_h3_base_to_sft.json) | 4 → 48 | 12/0 | 0.00048828125 | +91.67 [+85.42, +97.92] | 1.14e-13 |
| [Qwen2.5 H3 · SFT → DPO](stats/qwen25_7b_h3_sft_to_dpo.json) | 48 → 48 | 0/0 | 1.0 | 0.00 [0.00, 0.00] | 1.0 |
| [Qwen3 H1 · `blind_v4` → DPO](stats/qwen3_8b_h1_blind_to_dpo.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] | 2.91e-11 |
| [Qwen3 H2 · shuffled → DPO](stats/qwen3_8b_h2_shuffled_to_dpo.json) | 0 → 48 | 12/0 | 0.00048828125 | +100.00 [+100.00, +100.00] | 7.11e-15 |
| [Qwen3 H3 · Base → SFT](stats/qwen3_8b_h3_base_to_sft.json) | 22 → 47 | 12/0 | 0.00048828125 | +52.08 [+41.67, +62.50] | 5.96e-08 |
| [Qwen3 H3 · SFT → DPO](stats/qwen3_8b_h3_sft_to_dpo.json) | 47 → 48 | 1/0 | 1.0 | +2.08 [0.00, +6.25] | 1.0 |
| [Llama H1 · `blind_v4` → DPO](stats/llama31_8b_h1_blind_to_dpo.json) | 12 → 0 | 0/12 | 0.00048828125 | −25.00 [−25.00, −25.00] | 4.88e-04 |
| [Llama supplementary · `blind_v4` → SFT](stats/llama31_8b_h1_blind_to_sft.json) | 12 → 48 | 12/0 | 0.00048828125 | +75.00 [+75.00, +75.00] | 2.91e-11 |
| [Llama H2 · shuffled → DPO](stats/llama31_8b_h2_shuffled_to_dpo.json) | 0 → 0 | 0/0 | 1.0 | 0.00 [0.00, 0.00] | 1.0 |
| [Llama H3 · Base → SFT](stats/llama31_8b_h3_base_to_sft.json) | 1 → 48 | 12/0 | 0.00048828125 | +97.92 [+93.75, +100.00] | 1.42e-14 |
| [Llama H3 · SFT → DPO](stats/llama31_8b_h3_sft_to_dpo.json) | 48 → 0 | 0/12 | 0.00048828125 | −100.00 [−100.00, −100.00] | 7.11e-15 |

## Limits

- **H1 credits the trained agent, not DPO.** Qwen2.5-7B SFT already passed 48/48, and DPO added 0 tasks for Qwen2.5 and 1 for Qwen3 (p=1.0). With scores at the ceiling, this panel cannot rank the trained models that reached it.
- **The comparison favors feedback by design.** `blind_v4` is capped at 25%, while agents receive feedback and can call CP-SAT. The result shows that the models learned to query, pass on the revealed release times and submit the repair. It does not show scheduling by reasoning alone.
- **H2 adds no independent causal evidence.** As preregistered, `shuffled PASS <= 48 - real PASS`, so a drop of at least 12 tasks is automatic once real PASS reaches 30. With 48/48 on real feedback, a shuffled score of 0 was the only possible result.
- **The sample is small.** There are 12 independent factories from one source family (`swv`) and one training seed. The H1 intervals have zero width because every factory changed by the same amount. They should not be read as high precision.
- **Secrecy was procedural.** The public sources, code and seed are enough to rebuild the panel. The hash proves the content did not change, while blindness relied on not opening or rebuilding it during training. The preregistration file still carries its draft header, and commit `5268e71` is the registration record.

## Files

The [SHA-256 manifest](phase7_sha256_manifest.json) covers **27 files** (13 runs, 13 paired reports and [`phase7_summary.json`](phase7_summary.json)). With the manifest and this README, the directory holds **29 files**. Per-task files omit world labels, objective values and raw replies, so they support recomputing the statistics but not regrading the schedules.
