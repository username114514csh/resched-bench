# Phase 3 (`v6`) Ascend A3 Results — Stratified Train-10 + On-Policy GRPO-DPO

All runs evaluated on the frozen **Unseen-15** suite (`max_steps=18`, `temperature=0.0`, `repetition_penalty=1.0`, `max_ctx=24576`) on Ascend A3 (`Node A` / `Node B`). Zero Val (`la06, orb01`) or Test (`ft10, la10, mk01, mk02, mk03, orb02`) data was used during training, synthetic generation, or on-policy rollouts (`leakage_check_passed=True` on all pair summaries).

## Code-Sandbox Cross-Family Results

| Model Family | Stage | Pass Rate | Partial | Avg Score | Avg Opt Gap | Avg Steps | Frozen Viol | Clean FA | On-Policy Pairs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Instruct` | SFT-v6 (`Node A`) | 73.3% (11/15) | 4 | 0.8553 | 22.83% | 13.00 | 0.0% | 0.0% | — |
| `Qwen2.5-7B-Instruct` | Off-Policy DPO-v6 (`Node B`, same SFT-v6 ckpt) | 66.7% (10/15) | 3 | 0.7848 | 9.52% | 12.87 | 0.0% | 0.0% | 623 off-policy |
| **`Qwen2.5-7B-Instruct`** | **On-Policy GRPO-DPO-v6 (`Node A`, same SFT-v6 ckpt)** | **80.0% (12/15)** | **3** | **0.8848** | **15.69%** | **13.00** | **0.0%** | **0.0%** | **26** (`58.3%` rollout pass) |
| `Qwen3-8B` | SFT-v6 (`Node B`) | 46.7% (7/15) | 5 | 0.6584 | 24.92% | 13.27 | 0.0% | 0.0% | — |
| **`Qwen3-8B`** | **On-Policy GRPO-DPO-v6 (`Node B`)** | **46.7% (7/15)** | **6** | **0.6805** | **27.71%** | **13.87** | **0.0%** | **0.0%** | **5** (`69.0%` rollout pass) |
| `Llama-3.1-8B-Instruct` | SFT-v6 (`Node B`) | 40.0% (6/15) | 8 | 0.7716 | 21.84% | 12.93 | 0.0% | 0.0% | — |
| **`Llama-3.1-8B-Instruct`** | **On-Policy GRPO-DPO-v6 (`Node B`)** | **46.7% (7/15)** | **8** | **0.8001** | **32.34%** | **13.00** | **0.0%** | **0.0%** | **8** (`64.3%` rollout pass) |

## Key Findings
1. **3/3 cross-family lift from On-Policy GRPO-DPO**: On-policy preference optimization improved every Code-Sandbox model over its own SFT-v6 checkpoint (`Qwen2.5-7B`: `+1 PASS / +0.0295`; `Llama-3.1-8B`: `+1 PASS / +0.0285`; `Qwen3-8B`: `+0.0221`, `+1` feasible) with **0.0% frozen violations and 0.0% clean false alarms across all 45 winning episodes**.
2. **Same-checkpoint comparison (`Off-Policy` vs `On-Policy`, unequal pair budget)**: Starting from the identical `Qwen2.5-7B SFT-v6` checkpoint (`11/15, 0.8553`), off-policy DPO (623 static pairs, 1 ep, `lr=5e-6`) regressed to **`10/15 (0.7848, 2 FAIL)`** (mean gap `9.52%` excludes the 2 unscheduled FAILs), whereas on-policy GRPO-DPO (26 pairs, 1 ep, `lr=5e-6`) improved to **`12/15 (0.8848, 0 FAIL)`** — a net **`+2 PASS / +0.1000`** advantage (exact McNemar `2/0, p=0.5`, single seed `n=15`; note the ~24× pair-pass budget difference between 623 and 26 pairs).

## Zero-Code Controls (`Qwen2.5-7B-Instruct`, `allow_python=False`)

| Stage | Pass Rate | Avg Score | Frozen Viol | Clean FA | On-Policy Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SFT-v6 (`ep3, lr=1e-4`) | 6.7% (1/15) | 0.0667 | 46.7% | 0.0% | — |
| On-Policy DPO-v6 (`ep3`) | 6.7% (1/15) | 0.0667 | 40.0% | 0.0% | 68 (`34.4%` rollout pass) |
| SFT-v6-ep15 (`ep1.5, lr=5e-5`) | 6.7% (1/15) | 0.0667 | 26.7% | 50.0% | — |
| On-Policy DPO-v6-ep15 | 6.7% (1/15) | 0.0667 | 33.3% | 0.0% | 25 (`35.9%` rollout pass) |

Reducing SFT epochs lowered frozen-prefix violations (`46.7% -> 26.7%`) and DPO cured clean false alarms (`50.0% -> 0.0%`), confirming 7B models without Python tool access hit a structural feasibility bottleneck on multi-constraint rescheduling. Zero-code training was closed after this negative confirmation.
