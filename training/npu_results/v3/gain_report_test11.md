# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-7B-Base` | 11 | 9.09% (1/11) | 18.18% | 0.1591 | 18.18% (2/11) | 0.00% (0/2) | 0.00% | 8.46 | 29303 |
| **SFT** | `hf_npu/Qwen2.5-7B-SFT-v3` | 11 | 81.82% (9/11) | 100.00% | 0.9663 | 0.00% (0/11) | 0.00% (0/2) | 3.13% | 10.00 | 42092 |
| **DPO** | `hf_npu/Qwen2.5-7B-DPO-v3` | 11 | 81.82% (9/11) | 100.00% | 0.9663 | 0.00% (0/11) | 0.00% (0/2) | 3.13% | 10.00 | 42092 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 11 | +72.73 | +0.8072 [+0.5908, +0.9815] | +18.18 | +0.00 | -3.13 | 0.0078 | <0.0001 |
| **DPO vs Base** | 11 | +72.73 | +0.8072 [+0.5908, +0.9815] | +18.18 | +0.00 | -3.13 | 0.0078 | <0.0001 |
| **DPO vs SFT** | 11 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | +0.00 | 1.0000 | 1.0000 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 8`, `1->0 = 0` (exact p=`0.0078`, mid-p=`0.0039`, chi2_cc=`6.1250`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PARTIAL": 2, "FAIL->PASS": 7, "PARTIAL->PASS": 1, "PASS->PASS": 1}`
- **Improved tasks**: 10 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 8`, `1->0 = 0` (exact p=`0.0078`, mid-p=`0.0039`, chi2_cc=`6.1250`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PARTIAL": 2, "FAIL->PASS": 7, "PARTIAL->PASS": 1, "PASS->PASS": 1}`
- **Improved tasks**: 10 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 0`, `1->0 = 0` (exact p=`1.0000`, mid-p=`1.0000`, chi2_cc=`0.0000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"PARTIAL->PARTIAL": 2, "PASS->PASS": 9}`
- **Improved tasks**: 0 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.
