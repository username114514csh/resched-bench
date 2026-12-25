# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_cuda/Qwen2.5-7B-Base-CUDA` | 15 | 0.00% (0/15) | 6.67% | 0.0500 | 13.33% (2/15) | 0.00% (0/2) | 0.00% | 9.53 | 33742 |
| **SFT** | `hf_cuda/Qwen2.5-7B-SFT-CUDA` | 15 | 100.00% (15/15) | 100.00% | 0.9921 | 0.00% (0/15) | 0.00% (0/2) | 0.52% | 10.00 | 43464 |
| **DPO** | `hf_cuda/Qwen2.5-7B-DPO-CUDA` | 15 | 100.00% (15/15) | 100.00% | 0.9921 | 0.00% (0/15) | 0.00% (0/2) | 0.52% | 10.00 | 43464 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 15 | +100.00 | +0.9421 [+0.8393, +0.9987] | +13.33 | +0.00 | -0.52 | <0.0001 | <0.0001 |
| **DPO vs Base** | 15 | +100.00 | +0.9421 [+0.8393, +0.9987] | +13.33 | +0.00 | -0.52 | <0.0001 | <0.0001 |
| **DPO vs SFT** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | +0.00 | 1.0000 | 1.0000 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 15`, `1->0 = 0` (exact p=`<0.0001`, mid-p=`<0.0001`, chi2_cc=`13.0667`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 14, "PARTIAL->PASS": 1}`
- **Improved tasks**: 15 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 15`, `1->0 = 0` (exact p=`<0.0001`, mid-p=`<0.0001`, chi2_cc=`13.0667`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 14, "PARTIAL->PASS": 1}`
- **Improved tasks**: 15 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 0`, `1->0 = 0` (exact p=`1.0000`, mid-p=`1.0000`, chi2_cc=`0.0000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"PASS->PASS": 15}`
- **Improved tasks**: 0 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.
