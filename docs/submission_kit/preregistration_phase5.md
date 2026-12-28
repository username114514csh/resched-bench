# ReschedBench Phase 5 preregistration | 第五阶段预注册

**ModelScope AI Open 2027 · Track 8.1 · WP1**

**Registration date 2026-12-29.** The early screening deadline is **2027-01-04**. We will commit `docs/submission_kit/preregistration_phase5.md` and `scripts/phase5_stats.py` locally and record the commit hash **before generating or evaluating any OOD lockbox**. There is no automatic `git push`.

## Historical baseline | 历史基线

Commit `c430307` records [1,310 distinct episodes](../../demo_outputs/master_cross_vendor_leaderboard.md). Unseen-15 diagnostics informed development. None of these observations enter the blind tests.

| Unseen-15 checkpoint or script | PASS | Mean score |
| --- | ---: | ---: |
| Phase 4b Qwen2.5-7B-Instruct, `v8_r32_nondom` DPO | 13/15 | 0.9531 |
| Phase 4b Llama-3.1-8B-Instruct, `v8_r32_nondom` DPO | 13/15 | 0.9514 |
| Phase 4b Qwen3-8B, `v8_r32_nondom` DPO | 12/15 | 0.9483 |
| Phase 1 Qwen2.5-7B-Instruct, `v4` SFT and DPO (each) | 15/15 | 0.9921 |
| Direct `v4` teacher script, zero LLM | 15/15 | 0.9921 |

The [matched Phase 4b gains](../../training/npu_results/v8_phase4b/README_PHASE4B.md) were +2, +2 and 0 PASS, respectively. Qwen3's +3 belonged to `top1`. The teacher tie motivates reporting CPU script ceilings alongside the model results.

### Frozen adapters | 冻结权重

For seed 42, verify `v8_r32_nondom` against `eval_config.adapter_sha256` and the frozen `v4` control against the SHA-256 of `adapter_model.safetensors`. Keep these digest types distinct.

| Model | Recipe | Arm | SHA-256 |
| --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | `v8_r32_nondom` | SFT | `9b00e37e60b7f24a951b16147d3d35a4143ee923f4a9035a0f5ce4d7dd87b436` |
| Qwen2.5-7B-Instruct | `v8_r32_nondom` | DPO | `40762829c14b7e4c34e73176d5fd77f17d9c5b02dab36472b6e662a4fe34156a` |
| Llama-3.1-8B-Instruct | `v8_r32_nondom` | SFT | `21b4e4ef886687e7b8ee9e648021f98f2758a87eec11d083c00a705358db5e9c` |
| Llama-3.1-8B-Instruct | `v8_r32_nondom` | DPO | `688da8afd8bfbede3b1a3d082dc1a86008f2cb02057a02706c3e315c2c1d9c41` |
| Qwen3-8B | `v8_r32_nondom` | SFT | `2d4ffdd5e8b21257ee65c5a9a61be15c44e29c62fd460de484beb774ddc8b5bf` |
| Qwen3-8B | `v8_r32_nondom` | DPO | `c09c9d139240cc6a4704b3dc3d25d792da228bcb61b2caa54412b6af239841a3` |
| Qwen2.5-7B-Instruct | `v4` | SFT | `50354cdcf8258001eea347ce7fbeebc7452f907c61bd4f0bf762bca94c5b46f1` |
| Qwen2.5-7B-Instruct | `v4` | DPO | `36baf550cf640d193ec6ac36795b472800c1b2c7496784ead27e86d225a267a0` |

**Phase 4b Llama `nondom` DPO used 9 on-policy + 13 reference chosen pairs.** Report it as a mixed-source replication. Qwen2.5 and Qwen3 used 39 and 13 on-policy chosen pairs respectively.

## Factory partitions and proof rule | 工厂隔离与最优性证明

All [Old-18 factories](../../training/unified_18factory_split_manifest.json) are forbidden in every OOD box.

| Partition | Factories in build order |
| --- | --- |
| Train-10 | `abz5, ft06, la01, la02, la03, la04, la05, la07, la08, la09` |
| Old Val-2 | `la06, orb01` |
| Old Test-6 | `ft10, la10, mk01, mk02, mk03, orb02` |
| OOD-A (16 candidates) | `abz6, la11..la18, orb03..orb06, mk04..mk06` |
| OOD-B (16 candidates) | `ft20, la19..la26, orb07..orb10, mk07..mk09` |
| Shared reserve (8, FIFO) | `abz7, abz8, abz9, la27, la28, la29, la30, mk10` |

Each box requires **at least 12 distinct public factories and 60–72 tasks**, stratified across standard, hard, clean-control and cliff-cascade scenarios. Freeze strata, generation seeds and attempt order before generation. Build A then B. Replace proof failures from the shared queue in order, logging assignments and never reusing a reserve. Require zero overlap in `factory_id`, `source_sha256` and `task_id` between boxes and with Old-18, including reserves. Compare IDs case-insensitively for isolation.

1. Run CP-SAT with `workers=1, seed=2027, max_time_s=60.0` per rescheduling task (wall clock). Record the exact OR-Tools version and CPU information in each lockbox manifest. Admit only `OPTIMAL` proofs. Publish attempts, rejection reasons and rejection fractions by stratum and overall. On shortfall, halt and report it without relaxing the cap or proof rule.
2. Before evaluation, seal factory and task lists in external manifests. Record each raw manifest SHA-256 independently. Each `tasks` row contains `task_id`, `factory_id`, `source_sha256`, `solver_status` and `files` mapping every manifest-relative task path to its SHA-256. Put each task in its own `<task_id>/` directory and include the private specification and reference.
3. Run `verify-lockbox` for each box as `--lockbox-manifest` with its own `--expected-manifest-sha256` and `--allowed-factories` (expanded candidate IDs plus only its assigned reserves). Supply Old-18 as `--forbidden-manifest` and check each other built box with `--other-lockbox`. Keep `--min-factories 12 --min-tasks 60`. Block release on any discrepancy.

## Evaluation contract | 评测约定

Run each frozen arm blind once per task with `max_steps=18, temp=0.0, max_ctx=24576, max_new_tokens=3072, python_timeout_s=15.0`. The Python limit is the sandbox wall-clock cap. ILS denotes `resched_bench.explorer.iterative_bottleneck_ls`.

- **Infrastructure faults** include OOM, external timeout, SSH drop, process crash and hash mismatch. Log the fault, restore and verify the identical frozen inputs and settings, then retry once. Never score an infrastructure fault as model `FAIL`. If verification or retry fails, halt and disclose the incomplete panel. Never run with a mismatched hash.
- **Model failures** include a bad schedule, syntax error or timeout inside the 15.0-second sandbox in an otherwise valid completed episode. Record `FAIL` with zero score and no retry.

## H1 · Primary test on OOD-A | 主要假设

**Sole primary comparison.** Pair Qwen2.5-7B-Instruct `v8_r32_nondom` on-policy GRPO-DPO with its own SFT by task, training seed 42. Test PASS versus all other verdicts. Confirm H1 only if DPO improves PASS rate, the two-sided task-level exact McNemar test gives **p < 0.05** and the paired factory-clustered bootstrap **95% CI for the PASS-rate difference lies entirely above 0**. Report the exact factory sign test alongside both measures. It is a sensitivity check.

**Power.** With 13% DPO-only wins and 3% SFT-only wins (net +10 percentage points), the planning estimate is roughly 40–49% power at `n=60–72`. Summing the exact two-sided McNemar rejection probabilities over independent task outcomes gives about 38% at 60 and 47% at 72. Within-factory dependence and the additional CI requirement can further limit detection. A null result leaves substantial uncertainty and cannot establish zero effect.

**Replications and controls on the same sealed panel**

- Repeat the matched comparison separately for Llama-3.1-8B-Instruct and Qwen3-8B. Neither replication enters the primary test.
- For Qwen2.5-7B-Instruct, compare on-policy DPO with an off-policy DPO control initialized from the same SFT. Draw exactly **N=39** pairs without replacement from the existing Train-10 `code_v8_nondom` / `v6` static off-policy pool. Use deterministic sampling (`seed=2027`) stratified to match the 39 `v8_r32_nondom` on-policy pairs' scenario counts. Log sampled IDs and counts. Match both arms at 1 epoch, `lr=5e-6, beta=0.1, rpo_alpha=0.5`, LoRA `r=32/α=64` and training `seed=42`.
- Count the frozen seed 42 once. For each family and each new seed (101, 202), rerun **SFT, Train-10 rollouts, pair-building and DPO** from scratch. Pair counts may vary. Log counts by source and scenario, seed and adapter digests per run. Run `multi-seed` within family, recording `eval_config.seed` or using seed-tagged filenames or `--seeds 42 101 202` in pair order. Report per-seed inference and descriptive mean ± sample SD. Never pool episodes across seeds or families for a p-value.
- Include frozen `v4` SFT and DPO and both zero-LLM CPU script ceilings (ILS and `v4`).

## H2 · Gated refinement on OOD-B | 次要假设

**CPU gate before training (0 NPU h).** Generate 60 new harder Train-10 tasks from seeds `70000+` in ascending order. Require `OPTIMAL` proof under the same CP-SAT cap. Keep these tasks disjoint from Old Val/Test and all OOD panels. With three modules (`inputs/planning/search`), Run 1 executes ILS and prints objective J by component (tardiness, moved operations, shift and slot). Run 2 rewrites only `search.py` to target the observed costs. Accept a feasible replacement only if `J_2 < J_1`. Otherwise retain Run 1.

Give pure ILS the same total wall-clock solver seconds per task as both runs combined and log both times. Advance only if pure ILS misses PASS on **≥15% (≥9/60)** and refinement gains **≥6 net PASS** over equal-time ILS (wins minus losses). If Design 1 fails, freeze Design 2 and draw 60 fresh harder Train-10 tasks from unused seeds under the same proof and gate rules. After two failures cancel H2 A3 training and publish “equal-time ILS dominates” with counts and timings. This gate label alone does not imply statistical superiority.

**If admitted**, build Train-10 trajectories with 40% correct early stops, 40% effective refinements and 20% reverted unhelpful refinements. Use `--single-turn-fork` DPO at the post-J stop/refine decision. Train all three families. Require zero frozen-prefix violations and PASS rate ≥ the matching `v8_r32` on an internal Train-10 check. Only then open OOD-B once for all frozen arms under equal solver budgets.

**Decision rule.** The primary comparison is Qwen2.5-7B-Instruct closed-loop refinement versus equal-time pure ILS. Require a positive PASS-rate difference, two-sided exact McNemar `p < 0.05` (`alpha=0.05`) and a factory-clustered 95% CI entirely above zero. Report the factory sign test. Apply Holm-Bonferroni at familywise `alpha=0.05` to the secondary exact McNemar tests as one family. These comprise Qwen2.5 versus single-shot `v8_r32` and versus a forced second run, plus Llama and Qwen3 replications against all three comparators. Report raw and adjusted p-values and clustered intervals. Secondary results cannot rescue a failed primary test.

## WP4 · Gated scale and Round 2 | 规模与迭代

If resources permit, test Qwen2.5-14B-Instruct and, time permitting, Qwen3-14B. Compare three-module `v8_r32` with four-module `v9`. The [historical 7B SFT ablation](../../training/npu_results/v9_ablation/README_V9_ABLATION.md) compared `v9` (7/15) against `v8` **r=16 top1** (12/15). It did not test `v8_r32`.

Freeze one panel before evaluation. Use **unopened OOD-B** only if H2 releases it unopened. Otherwise build **fresh OOD-C** disjoint from Old-18, A and B under the same proof and sealing rules. Never reuse an opened box. Evaluate 14B and the matching Qwen2.5-7B or Qwen3-8B control on the same tasks. The scale gate requires **≥ +3 percentage points in PASS rate or ≥ 1 percentage point reduction in mean optimality gap** (14B minus control ≤ −1 pp). Use `alpha=0.05` for paired inference and report effect sizes and clustered intervals separately from the gate. Start Round-2 iterative on-policy DPO only if the gate passes and Train-10 cross-validation shows remaining correctable errors. Any subsequent blind evaluation requires a fresh unopened panel.

## Analysis and disclosure | 分析与公开承诺

- Use `compare --manifest` with exactly the same task IDs in both arms and the sealed manifest. Report candidate minus baseline. Draw 10,000 paired factory-cluster bootstrap replicates (seed 2027) for percentile 95% intervals on PASS-rate and mean-score differences. Resample whole factories with replacement and weight each drawn task equally. A single factory yields no interval and cannot satisfy a CI gate.
- Publish each factory's `delta_pass_count` and counts of positive (`b_fac`) and negative (`c_fac`) differences. Exclude ties from the exact two-sided binomial sign test under equal win/loss probability. Report p=1 if all factories tie. Task-level McNemar can be sensitive to within-factory dependence.
- For each arm report frozen-prefix violations/all tasks, false alarms/clean controls, FAIL count and mean optimality gap (%) over feasible PASS/PARTIAL schedules with a recorded gap. Show the denominator and flag every unscheduled FAIL by task ID beside the gap. Its gap is undefined. Include every FAIL as 0.0 in the all-task mean score.
- Freeze checkpoints, prompts, budgets, metrics and thresholds before opening. No retries except the single infrastructure retry above. No post-hoc tuning, training rollouts or model selection on OOD panels. Publish null and negative results verbatim, including failed gates. Keep hidden references and lockboxes outside training and submission artifacts. Use only relative paths and remove personal paths and identifiers from logs, manifests and reports.
