# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-7B-Base` | 11 | 9.09% (1/11) | 18.18% | 0.1591 | 18.18% (2/11) | 0.00% (0/2) | 0.00% | 8.46 | 29303 |
| **SFT** | `hf_npu/Qwen2.5-7B-SFT-v2` | 11 | 63.64% (7/11) | 72.73% | 0.6967 | 0.00% (0/11) | 0.00% (0/2) | 4.04% | 7.64 | 35114 |
| **DPO** | `hf_npu/Qwen2.5-7B-DPO-v2` | 11 | 72.73% (8/11) | 72.73% | 0.7160 | 0.00% (0/11) | 0.00% (0/2) | 1.03% | 7.82 | 42170 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 11 | +54.55 | +0.5376 [+0.1466, +0.8734] | +18.18 | +0.00 | -4.04 | 0.0703 | 0.0066 |
| **DPO vs Base** | 11 | +63.64 | +0.5569 [+0.2863, +0.8237] | +18.18 | +0.00 | -1.03 | 0.0156 | <0.0001 |
| **DPO vs SFT** | 11 | +9.09 | +0.0193 [-0.2148, +0.2727] | +0.00 | +0.00 | +3.01 | 1.0000 | 0.8440 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 7`, `1->0 = 1` (exact p=`0.0703`, mid-p=`0.0391`, chi2_cc=`3.1250`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 2, "FAIL->PARTIAL": 1, "FAIL->PASS": 6, "PARTIAL->PASS": 1, "PASS->FAIL": 1}`
- **Improved tasks**: 8 | **Regressed tasks**: 1
- **Regressions to inspect**: `v04_mk02_fjsp_clean_decoy` (PASS->FAIL, -1.0000)
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 7`, `1->0 = 0` (exact p=`0.0156`, mid-p=`0.0078`, chi2_cc=`5.1429`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 3, "FAIL->PASS": 6, "PARTIAL->PASS": 1, "PASS->PASS": 1}`
- **Improved tasks**: 7 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 1`, `1->0 = 0` (exact p=`1.0000`, mid-p=`0.5000`, chi2_cc=`0.0000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 2, "FAIL->PASS": 1, "PARTIAL->FAIL": 1, "PASS->PASS": 7}`
- **Improved tasks**: 1 | **Regressed tasks**: 1
- **Regressions to inspect**: `v04_mk03_fjsp_triple_cascade` (PARTIAL->FAIL, -0.7875)
- **Note**: Small paired sample (`n=11 < 20`); interpret p-values conservatively until full held-out suite runs.
