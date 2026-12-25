# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-3B-Base` | 15 | 0.00% (0/15) | 0.00% | 0.0000 | 0.00% (0/15) | 0.00% (0/2) | N/A | 7.33 | 24290 |
| **SFT** | `hf_npu/Qwen2.5-3B-SFT-v4` | 15 | 100.00% (15/15) | 100.00% | 0.9921 | 0.00% (0/15) | 0.00% (0/2) | 0.52% | 10.00 | 43464 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 15 | +100.00 | +0.9921 [+0.9817, +0.9995] | +0.00 | +0.00 | N/A | <0.0001 | <0.0001 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 15`, `1->0 = 0` (exact p=`<0.0001`, mid-p=`<0.0001`, chi2_cc=`13.0667`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 15}`
- **Improved tasks**: 15 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.
