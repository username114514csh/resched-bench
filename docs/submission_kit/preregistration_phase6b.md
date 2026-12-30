# Phase 6B · Preregistered High-Power Sealed Lockbox (`OOD-C`) & 14B Recalibration

This preregistration is committed locally **before** any model evaluates `OOD-C`. It keeps all Phase 5 (`5313631`) and Phase 6A (`98a05f6`) verdicts unchanged and evaluates a brand-new, larger-scale, strictly disjoint blind panel.

## 1. Sealed Lockbox `OOD-C` (External, Verified Before Eval)
- **Manifest SHA-256**: `f13be238b440af49adb6cb0e26fec76c13451e298803a9f70ac14fbd600b26e6`
- **Size**: **`114` tasks** across **`27` new factories** (`abz7–9`, `la27–40`, `mk10`, `swv01–05`, `yn1–4`), verified by `scripts/phase5_stats.py` (`verified=True`).
- **Zero overlap**: `0` factory and `0` `source_sha256` overlaps with Old-18 (`18`), `OOD-A` (`16`), and `OOD-B` (`16`) — `77` distinct benchmark factories total.
- **Disclosed scenario mix & proof-cap rejection**: `clean_no_conflict=27`, `order_scope_change=27`, `material_delay=25`, `export_rush_order=14`, `machine_breakdown=13`, `compound_cascade=8`, `fjsp_count=5`. All kept tasks are proven `CP-SAT OPTIMAL` (`proven_gap_pct=0`) and passed 5-fixture calibration under a 60s solve cap; `48 / 162` (`29.6%`) harder larger-scale (`15×15–30×10`) candidates timed out at `FEASIBLE` and were excluded.
- **Protocol**: Evaluate each arm **once** at `max_steps=18`, `max_new_tokens=3072`, `max_ctx=24576`, `temperature=0.0`, `seed=42`, `allow_python=True`, `python_timeout_s=15.0`. No post-eval tuning or re-selection on `OOD-C`.

## 2. Frozen Arms & Pre-Selected `14B` Calibration Rule
- **Primary `H1` pair (frozen Phase 5 adapters, zero retraining)**:
  - `Qwen2.5-7B-Instruct` + `qwen25_7b_code_sft_v8_nondom_r32` (SHA-256 `9b00e37e60b7f24a951b16147d3d35a4143ee923f4a9035a0f5ce4d7dd87b436`)
  - vs stacked `qwen25_7b_code_dpo_v8_nondom_r32` (SHA-256 `40762829c14b7e4c34e73176d5fd77f17d9c5b02dab36472b6e662a4fe34156a`)
- **Format-matched `N=39` replication arm**:
  - Frozen `qwen25_7b_offpolicy_dpo_n39_st_s42` (`adapter_model.safetensors` SHA-256 `f1a8895fec48c31c94b364609ff461136a86bf93b27ef62aae4f371bd9aeabd8`)
- **Cross-family replication arms (frozen Phase 5 adapters)**:
  - `Llama-3.1-8B-Instruct` `v8_nondom_r32` SFT (`21b4e4ef8866...`) vs DPO (`688da8afd8bf...`)
  - `Qwen3-8B` `v8_nondom_r32` SFT (`2d4ffdd5e8b2...`) vs DPO (`c09c9d139240...`)
- **Recalibrated `Qwen2.5-14B-Instruct` scale arm**:
  - Hyperparameters (`c1`: `lr=4e-5, ep=2, r=32, a=64` vs `c2`: `lr=2e-5, ep=2, r=16, a=32`) are chosen **strictly on internal `Train-8 → Holdout-2 [la08, la09]`** (`0` exposure to Old Val/Test, `OOD-A`, `OOD-B`, or `OOD-C`), selecting higher Holdout-2 PASS count (tie-break: higher mean score, lower frozen violation, lower mean gap).
  - The winner is then retrained once on all `Train-10` (`204` rows, `seed=42`) + Train-10 on-policy rollouts (`24 × K=3`) + single-turn GRPO-DPO (`lr=5e-6, ep=1, beta=0.1, rpo_alpha=0.5`), and evaluated **once** on `OOD-C`.
- **Strong baseline & zero-LLM controls**:
  - Frozen `Qwen2.5-7B-Instruct` `v4` SFT/DPO + CPU `direct_ils` and `direct_v4_teacher`.

## 3. Hypotheses & Fixed Decision Rules
All paired tests use `scripts/phase5_stats.py` (exact two-sided McNemar, factory sign test, and 10,000-draw factory-cluster bootstrap 95% CI, seed `2027`).
- **Primary `H1` (`OOD-C`, `Qwen2.5-7B s42` on-policy DPO vs SFT)**: Confirmed iff `ΔPASS > 0`, exact McNemar `p < 0.05`, bootstrap 95% CI lower bound `> 0`, `0%` frozen-prefix violations, and `0%` clean false alarms.
- **Secondary `H2` (Scale check, recalibrated `14B` vs `7B` on `OOD-C`)**: Report paired McNemar, wins/losses, and **both mean and median optimality gap** (to prevent single-task outliers from distorting interpretation).
- **Secondary `H3` (Replications, descriptive / raw p-values, no pooling across families)**: `on-policy` vs `off-policy N=39` (`--dpo-single-turn`), `Llama-3.1-8B` SFT vs DPO, `Qwen3-8B` SFT vs DPO, and `v4` vs `v8_nondom` / zero-LLM teacher.

All outcomes (positive, null, or negative) will be published verbatim.
