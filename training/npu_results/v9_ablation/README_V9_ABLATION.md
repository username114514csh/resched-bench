# `v9` Negative Ablation — Denser 4-Module Template (`moves.py`) Hurts 7B Code Fidelity

Evaluated on the frozen **Unseen-15** suite (`max_steps=18`, `temperature=0.0`, `max_ctx=24576`) on `Node A` after `v9` achieved `120/120` Train-10 PASS (`mean_score=0.997041`, `leakage_check_passed=True`) by adding a 4th generated module (`moves.py`) and tighter minification (`3,737 / 3,800` JSON chars).

| Dataset | Modules | Model Stage | Pass Rate | Partial | Avg Score | Avg Opt Gap | Frozen Viol | Clean FA |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_v8_top1` | 3 (`inputs/planning/search`) | `Qwen2.5-7B SFT` | **80.0% (12/15)** | 2 | **0.8853** | **4.38%** | **0.0%** | **0.0%** |
| `code_v9_top1` | 4 (`+ moves.py`) | `Qwen2.5-7B SFT` | 46.7% (7/15) | 7 | 0.7682 | 26.64% | 6.7% | 0.0% |

**Conclusion**: Splitting logic across 4 dense minified modules raised copy/consistency errors for 7B models (`-5 PASS / -0.1171`), despite perfect `120/120` offline Train-10 solver quality. Rollouts for `v9` were stopped early to avoid wasting compute, and `resched_bench/explorer.py` was restored to the cleaner, empirically superior **3-module layout** (retaining all 6 dual-audit safety fixes) for the multi-model `v8_r32` sweep.
