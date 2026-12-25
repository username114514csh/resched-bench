# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-3B-Base` | 11 | 0.00% (0/11) | 0.00% | 0.0000 | 0.00% (0/11) | 0.00% (0/2) | N/A | 7.36 | 24919 |
| **SFT** | `hf_npu/Qwen2.5-3B-SFT-v4` | 11 | 100.00% (11/11) | 100.00% | 0.9899 | 0.00% (0/11) | 0.00% (0/2) | 0.67% | 10.00 | 43912 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 11 | +100.00 | +0.9899 [+0.9757, +1.0000] | +0.00 | +0.00 | N/A | 0.0010 | <0.0001 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 11`, `1->0 = 0` (exact p=`0.0010`, mid-p=`0.0005`, chi2_cc=`9.0909`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 11}`
- **Improved tasks**: 11 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.
