# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_cuda/Qwen2.5-7B-Base-CUDA` | 11 | 0.00% (0/11) | 9.09% | 0.0682 | 18.18% (2/11) | 0.00% (0/2) | 0.00% | 9.27 | 32212 |
| **SFT** | `hf_cuda/Qwen2.5-7B-SFT-CUDA` | 11 | 100.00% (11/11) | 100.00% | 0.9899 | 0.00% (0/11) | 0.00% (0/2) | 0.67% | 10.00 | 43912 |
| **DPO** | `hf_cuda/Qwen2.5-7B-DPO-CUDA` | 11 | 100.00% (11/11) | 100.00% | 0.9899 | 0.00% (0/11) | 0.00% (0/2) | 0.67% | 10.00 | 43912 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 11 | +100.00 | +0.9218 [+0.7843, +0.9992] | +18.18 | +0.00 | -0.67 | 0.0010 | <0.0001 |
| **DPO vs Base** | 11 | +100.00 | +0.9218 [+0.7843, +0.9992] | +18.18 | +0.00 | -0.67 | 0.0010 | <0.0001 |
| **DPO vs SFT** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | +0.00 | 1.0000 | 1.0000 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 11`, `1->0 = 0` (exact p=`0.0010`, mid-p=`0.0005`, chi2_cc=`9.0909`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 10, "PARTIAL->PASS": 1}`
- **Improved tasks**: 11 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 11`, `1->0 = 0` (exact p=`0.0010`, mid-p=`0.0005`, chi2_cc=`9.0909`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PASS": 10, "PARTIAL->PASS": 1}`
- **Improved tasks**: 11 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 0`, `1->0 = 0` (exact p=`1.0000`, mid-p=`1.0000`, chi2_cc=`0.0000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"PASS->PASS": 11}`
- **Improved tasks**: 0 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.
