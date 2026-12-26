# Phase 2 · Ascend A3 results

**800 distinct live graded episodes** = 603 from Phase 1 (378 cross-vendor, 180 A3, 45 NVIDIA A10) + **197 new A3 episodes** (13 × 15 + a two-task Qwen3 canary). The [factory split](../../unified_18factory_split_manifest.json) holds out two validation factories (4 tasks) and six test factories (11 tasks). The canary counts toward compute and episode totals only.

## Training data and protocol

The open-source [explorer](../../../resched_bench/explorer.py) (`resched-bench explore`) uses `cp_sat_exact`, `greedy_dispatch_repair`, `iterative_bottleneck_ls` and `fast_noop_audit`. The `cp_sat_exact` strategy uses node-limited pure-stdlib branch and bound. It reached the deterministic node limit on 14/100 code tasks without proving optimality. All three [data_v5 builds](data_v5_build_summary.json) used Train-10 only, seed 42, zero Val/Test overlap, `leakage_check_passed=True` and `replay_pass_rate=1.0`.

| Build | Tasks | SFT | DPO pairs | Strategy H (bits) | AST Jaccard | Code structures | SFT self-repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_no_repair` | 100 | 240 | 452 | 1.774 | 0.638 | 4 | 0 (0.00%) |
| `code_with_repair` | 100 | 240 | 452 | 1.774 | 0.638 | 4 | 71 (29.58%) |
| `zerocode` | 110 | 263 | 497 | 1.776 | — | 0 | 75 (28.52%) |

- **SFT** used bf16 LoRA (rank 16, alpha 32), `assistant_only_loss=True`, learning rate 1e-4 and 2 epochs for Diverse-Code or 3 for Zero-Code. Both stages used gradient accumulation 4, sequence length 12,288 and seed 42.
- **Off-policy Tree-DPO** used single-turn synthetic pairs, one epoch, learning rate 5e-6 for code or 1e-5 for Zero-Code, beta 0.1, RPO alpha 0.5, `sigmoid+sft` and prompt limit 10,240.
- **Evaluation** used `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `repetition_penalty=1.0`, `temperature=0`, `seed=42`, bf16 and `enable_thinking=False`. Zero-Code disabled Python (`allow_python=False`).

### Reproduce stacked DPO evaluation

[`training/npu_local_eval.py`](../../npu_local_eval.py) accepts a single `--adapter`. First merge the matching `sft_lora` into the bf16 base model with `merged_sft = PeftModel.from_pretrained(base, sft).merge_and_unload()`. Qwen2.5-7B Code uses the **with-repair** SFT checkpoint.

- The reported runs loaded `dpo_lora` on top of that model in memory with `PeftModel.from_pretrained(merged_sft, dpo).merge_and_unload()`.
- To use the CLI, save the merged SFT model and tokenizer to `merged_sft/` before applying DPO. Run the [evaluation command](../../../docs/submission_kit/REPRODUCIBILITY_CARD.md#reproduce-stacked-phase-2-dpo-evaluation) with `--model merged_sft --adapter dpo_lora`. Add `--no-python` for Zero-Code.

## Held-out results

Each split shows PASS / n and mean score. Feasibility follows [phase2_summary_metrics.json](phase2_summary_metrics.json) (PASS + PARTIAL), which can differ from the per-run ranking's schedule feasibility. Frozen violations and clean false alarms cover All-15. Clean FA uses the two actual controls from `per_task`, since the summary's `clean_fa` denominator counts every task.

| Model and protocol | Stage | All-15 | Feasible | Val-4 | Test-11 | Frozen | Clean FA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct · Code | [Base](qwen25_7b_base_code_s18.json) | 0/15 (0.0000) | 0.0% | 0/4 (0.0000) | 0/11 (0.0000) | 2 | 0/2 |
| | [SFT, no repair](qwen25_7b_sft_v5_code_norepair.json) | 4/15 (0.6136) | 86.7% | 2/4 (0.9061) | 2/11 (0.5072) | 1 | 1/2 |
| | [SFT, repair](qwen25_7b_sft_v5_code_repair.json) | 4/15 (0.6249) | 86.7% | 2/4 (0.9061) | 2/11 (0.5227) | 0 | 1/2 |
| | [DPO](qwen25_7b_dpo_v5_code_repair.json) | 4/15 (0.5653) | 86.7% | 2/4 (0.9061) | 2/11 (0.4414) | 0 | 1/2 |
| Qwen3-8B · Code | [Base](qwen3_8b_base_code_s18.json) | 0/15 (0.0000) | 0.0% | 0/4 (0.0000) | 0/11 (0.0000) | 0 | 0/2 |
| | [SFT](qwen3_8b_sft_v5_code.json) | 4/15 (0.5023) | 66.7% | 2/4 (0.9061) | 2/11 (0.3555) | 0 | 1/2 |
| | [DPO](qwen3_8b_dpo_v5_code.json) | 4/15 (0.4567) | 60.0% | 2/4 (0.9061) | 2/11 (0.2934) | 0 | 1/2 |
| Meta Llama-3.1-8B-Instruct · Code | [Base](llama31_8b_base_code_s18.json) | 0/15 (0.0500) | 6.7% | 0/4 (0.0000) | 0/11 (0.0682) | 0 | 0/2 |
| | [SFT](llama31_8b_sft_v5_code.json) | 4/15 (0.5878) | 80.0% | 2/4 (0.8846) | 2/11 (0.4798) | 1 | 1/2 |
| | [DPO](llama31_8b_dpo_v5_code.json) | 4/15 (0.5257) | 73.3% | 2/4 (0.9061) | 2/11 (0.3874) | 1 | 1/2 |
| Qwen2.5-7B-Instruct · Zero-Code | [Base](qwen25_7b_base_zerocode_s18.json) | 0/15 (0.0915) | 13.3% | 0/4 (0.1555) | 0/11 (0.0682) | 4 | 0/2 |
| | [SFT](qwen25_7b_sft_v5_zerocode.json) | 3/15 (0.2000) | 20.0% | 0/4 (0.0000) | 3/11 (0.2727) | 4 | 0/2 |
| | [DPO](qwen25_7b_dpo_v5_zerocode.json) | 2/15 (0.1333) | 13.3% | 0/4 (0.0000) | 2/11 (0.1818) | 4 | 0/2 |

The [Qwen3 SFT canary](qwen3_8b_sft_v5_canary2.json) scored 1/2 (0.9107), with 0/1 (0.8214) on validation and 1/1 (1.0000) on test.

### Paired comparisons

Two-sided exact McNemar tests compare PASS on All-15. Wins and losses count changes in PASS status. Score changes average paired task differences before rounding. None of these PASS comparisons reached p < 0.05.

| Protocol | Comparison | Wins / losses | McNemar p | Δ All-15 | Δ Test-11 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 Code | Base → SFT without repair | 4 / 0 | 0.1250 | +0.6136 | +0.5072 |
| Qwen2.5 Code | SFT without → with repair | 0 / 0 | 1.0000 | +0.0113 | +0.0154 |
| Qwen2.5 Code | SFT with repair → DPO | 0 / 0 | 1.0000 | −0.0596 | −0.0813 |
| Qwen3 Code | Base → SFT | 4 / 0 | 0.1250 | +0.5023 | +0.3555 |
| Qwen3 Code | SFT → DPO | 0 / 0 | 1.0000 | −0.0456 | −0.0621 |
| Llama Code | Base → SFT | 4 / 0 | 0.1250 | +0.5378 | +0.4116 |
| Llama Code | SFT → DPO | 0 / 0 | 1.0000 | −0.0620 | −0.0924 |
| Qwen2.5 Zero-Code | Base → SFT | 3 / 0 | 0.2500 | +0.1085 | +0.2045 |
| Qwen2.5 Zero-Code | SFT → DPO | 0 / 1 | 1.0000 | −0.0667 | −0.0909 |

**Self-repair.** Holding tasks, strategy counts, seed and training settings fixed, adding repair reduced frozen violations from 1 to 0 without changing PASS or feasibility. The displayed Test-11 means differ by +0.0155 (0.5227 − 0.5072). The paired difference is +0.015445… before rounding.

**Validation and test diverged.** On Val-4 both Qwen code models tied SFT at 0.9061. Llama improved from 0.8846 to 0.9061 (+0.0857 on `v03_la06_machine_breakdown`). All four DPO runs lost ground on Test-11. All three code models raised a false alarm on `v04_mk02_fjsp_clean_decoy` at both SFT and DPO. Synthetic `near_miss_*` negatives may underrepresent actual rollout failures. A follow-up can test this with [on-policy RFT pairs](../../build_onpolicy_pairs.py) or [GRPO](../../../verl_env/) on Train-10.

### Qwen3 template telemetry

The [template fix](../../tests/test_qwen3_template_parity.py) aligned non-thinking training and inference. The three full runs showed **0 visible `<think>` leaks and 0 context truncations across 45 episodes**. External trajectories recorded 171 Base, 219 SFT and 223 DPO turns. Base and SFT have explicit zero counters in `generation_usage`. DPO lacks those counters. Its saved traces contain no visible tags and peak at 17,081 input tokens, below the 24,576 tokens that [context clipping](../../npu_local_eval.py) would produce. Hidden blocks stripped before logging cannot be ruled out for DPO.

## HiDevLab Ascend A3 ledger

| Node | Remaining hours, before → after | Card-hours used | Recorded state |
| --- | ---: | ---: | --- |
| Ascend A3 Node A | 158.88 → 154.64 | 4.24 h | STOPPED |
| Ascend A3 Node B | 22.54 → 17.51 | 5.03 h | STOPPED |
| **Total** | | **9.27 h** | **STOPPED** |

The operator ledger supplies balances and stop states. Four downloaded SFT adapter bundles passed SHA-256 checks outside the repository. The run JSONs record adapter digests.
