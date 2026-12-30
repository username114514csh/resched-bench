# Phase 6A · Post-Hoc Mechanistic Decomposition of the Phase 5 N=39 Contrast

This protocol is committed locally **before** training or evaluating the single-turn off-policy DPO arm. Because `OOD-A` and `OOD-B` were already opened in Phase 5, Phase 6A is explicitly a **post-hoc mechanistic decomposition** (not a new blind confirmation test) and cannot alter the Phase 5 primary `H1` verdict (`p = 0.1094`, **not confirmed**).

## 1. Question & Single-Variable Control
In Phase 5 (`README_PHASE5.md`), the `N=39` pair-count-matched contrast on `Qwen2.5-7B-Instruct` (`s42`) favored the on-policy single-turn-fork pipeline over the static multi-turn tree-forked off-policy pipeline on both lockboxes:
- `OOD-A`: `66/72` vs `53/72` (`+18.06 pp`, exact McNemar `p = 0.00235`, factory sign `10/1`, `p = 0.0117`).
- `OOD-B`: `62/72` vs `53/72` (`+12.50 pp`, `9W/0L`, exact McNemar `p = 0.00391`, factory sign `7/0`, `p = 0.0156`).

Those two arms differed in **two** factors simultaneously: (a) **on-policy sampling vs static off-policy pairs**, and (b) **single-turn divergence fork vs multi-turn response tails**.

Phase 6A isolates factor (a) from factor (b) by constructing `offpolicy_dpo_n39_single_turn.jsonl` directly from the exact same 39 Phase 5 pairs (`offpolicy_dpo_n39.jsonl`, SHA-256 `1233686633a0744c0987b6399e0771930962b7b9bf7a498b5804ed51a5124a67`):
- All `39/39` pairs share an identical prompt prefix and diverge at turn index `0` (`chosen[0].role == rejected[0].role == "assistant"`, distinct content).
- Slicing rule: `chosen = [chosen[0]]`, `rejected = [rejected[0]]` (matching `training/build_onpolicy_pairs.py --single-turn-fork`).
- Output SHA-256: `c2d60fb58245cb09820c98cea6ba7064806a74b6baf2b4456153e707f38f5329`.
- Strata (unchanged): `clean_no_conflict=5`, `compound_cascade=25`, `export_rush_order=7`, `machine_breakdown=2` (`9` Train-10 factories, `val=0`, `test=0`, `leakage_check_passed=True`).

## 2. Locked Training & Evaluation Settings
- **Base + SFT**: Frozen `Qwen2.5-7B-Instruct` + `qwen25_7b_code_sft_v8_nondom_r32` (SHA-256 `9b00e37e60b7f24a951b16147d3d35a4143ee923f4a9035a0f5ce4d7dd87b436`), merged in memory before DPO (same as Phase 5).
- **DPO hyperparameters (identical)**: `epochs=1`, `lr=5e-6`, `grad_accum=4`, `beta=0.1`, `rpo_alpha=0.5`, `lora_r=32`, `lora_alpha=64`, `max_length=12288`, `max_prompt_length=10240`, `loss_type=sigmoid+sft`, `--dpo-single-turn`, `seed=42`.
- **Evaluation settings (identical)**: `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `temperature=0.0`, `seed=42`, `allow_python=True`, `python_timeout_s=15.0` on `OOD-A` (`72` tasks) and `OOD-B` (`72` tasks).
- **Report `dropped_overlong` & effective pair count `N_eff`** explicitly alongside both outcomes.

## 3. Orthogonal Decomposition & Interpretation Rule
On each panel (`OOD-A`, `OOD-B`), report paired exact McNemar p-values, factory sign test, and 10,000-draw factory-clustered 95% CIs (seed `2027`) for:
1. **Format effect** (`single-turn off-policy` − `multi-turn off-policy`): how much of the Phase 5 gap came from removing multi-turn tails.
2. **Sampling effect** (`single-turn on-policy` − `single-turn off-policy`): how much of the Phase 5 gap remains attributable to on-policy sampling once fork format is identical.
3. **Safety delta** (`single-turn off-policy` − `SFT`): whether removing multi-turn tails eliminates the `OOD-A` off-policy degradation (`60 → 53`).

No tuning, no retries except documented infrastructure faults, and all results (null, negative, or positive) will be published verbatim.
