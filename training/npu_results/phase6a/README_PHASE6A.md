# Phase 6A · Single-Turn Format Verification & Bit-Exact Cross-Node Reproduction

Follow-up verification registered at [`docs/submission_kit/preregistration_phase6.md`](../../../docs/submission_kit/preregistration_phase6.md) (`f32f3ac`) after Phase 5 (`5313631`).

## Key finding: zero format confound + bit-exact cross-node reproduction

We sliced the exact 39 Phase 5 off-policy pairs (`offpolicy_dpo_n39.jsonl`) down to their single-turn assistant fork (`div_idx = 0` on 39/39 rows; `offpolicy_dpo_n39_single_turn.jsonl`, SHA-256 `c2d60fb58245cb09820c98cea6ba7064806a74b6baf2b4456153e707f38f5329`, `val=0, test=0`, `leakage_check_passed=True`), retrained DPO from the frozen `qwen25_7b_code_sft_v8_nondom_r32` SFT checkpoint on a **separate physical Ascend A3 node**, and re-evaluated both `OOD-A` and `OOD-B` (144 episodes, `0` dropped pairs, `dropped_overlong=0`, `train_loss=0.6940`, `405.0s`).

- **Audit discovery**: Phase 5's `offpolicy_dpo_n39` run had **already** passed `--dpo-single-turn` (`training/run_lora_sft_dpo.py:232-238`), so the trainer already sliced both Phase 5 `on-policy` and `off-policy` `N=39` arms to single-turn forks. The suspected "multi-turn vs single-turn format confound" did **not** exist.
- **Bit-exact weights**: `adapter_model.safetensors` matched byte-for-byte across the two independent Ascend A3 training runs:
  `f1a8895fec48c31c94b364609ff461136a86bf93b27ef62aae4f371bd9aeabd8`
- **Bit-exact evaluation (`0 / 144` diffs)**:

| Panel | Phase 5 `offpolicy_dpo_n39` | Phase 6A `offpolicy_dpo_n39_st` | Exact diffs | On-policy `N=39` | ΔPASS (on − off) |
| --- | ---: | ---: | ---: | ---: | ---: |
| OOD-A (72) | 53/72 (0.9088, gap 16.25%) | [53/72 (0.9088, gap 16.25%)](qwen25_7b_offpolicy_dpo_n39_st_s42_ood_a.json) | **0 / 72** | 66/72 (0.9673) | +18.06 pp (`p=0.00235`) |
| OOD-B (72) | 53/72 (0.8895, gap 17.36%, 1 FAIL) | [53/72 (0.8895, gap 17.36%, 1 FAIL)](qwen25_7b_offpolicy_dpo_n39_st_s42_ood_b.json) | **0 / 72** | 62/72 (0.9479) | +12.50 pp (`p=0.00391`) |

- **Exact interpretation**: The Phase 5 `N=39` double-lockbox contrast compares **format-matched (`--dpo-single-turn`), pair-count-matched (`N=39`)** arms differing in **pair origin/distribution** (model-sampled on-policy errors vs static synthetic off-policy pairs). On `OOD-A`, 7 of the 13-task gap still comes from off-policy DPO degrading SFT (`60 → 53`, `p=0.0156`). Phase 5 primary `H1` (`60 → 66/72`, `p=0.1094`) remains **not confirmed**.
- **Accounting**: These 144 replication episodes are recorded separately here (leaving the primary leaderboard total at **3,902** distinct episodes; cumulative including this reproduction is **4,046**). Raw `optimal_objective` fields are redacted from both JSONs; clean controls passed `12/12` (`OOD-A`) and `13/13` (`OOD-B`), with `0%` frozen-prefix violations and `0%` clean false alarms.
