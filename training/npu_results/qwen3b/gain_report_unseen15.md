# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-3B-Base` | 15 | 0.00% (0/15) | 0.00% | 0.0000 | 0.00% (0/15) | 0.00% (0/2) | N/A | 7.33 | 24290 |
| **SFT** | `hf_npu/Qwen2.5-3B-SFT-v3` | 15 | 86.67% (13/15) | 100.00% | 0.9748 | 0.00% (0/15) | 0.00% (0/2) | 2.33% | 10.00 | 41644 |
| **DPO** | `hf_npu/Qwen2.5-3B-DPO-v3` | 15 | 86.67% (13/15) | 100.00% | 0.9748 | 0.00% (0/15) | 0.00% (0/2) | 2.33% | 10.00 | 41644 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 15 | +86.67 | +0.9748 [+0.9389, +0.9994] | +0.00 | +0.00 | N/A | 0.0002 | <0.0001 |
| **DPO vs Base** | 15 | +86.67 | +0.9748 [+0.9389, +0.9994] | +0.00 | +0.00 | N/A | 0.0002 | <0.0001 |
| **DPO vs SFT** | 15 | +0.00 | +0.0000 [+0.0000, +0.0000] | +0.00 | +0.00 | +0.00 | 1.0000 | 1.0000 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 13`, `1->0 = 0` (exact p=`0.0002`, mid-p=`0.0001`, chi2_cc=`11.0769`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PARTIAL": 2, "FAIL->PASS": 13}`
- **Improved tasks**: 15 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 13`, `1->0 = 0` (exact p=`0.0002`, mid-p=`0.0001`, chi2_cc=`11.0769`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->PARTIAL": 2, "FAIL->PASS": 13}`
- **Improved tasks**: 15 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 0`, `1->0 = 0` (exact p=`1.0000`, mid-p=`1.0000`, chi2_cc=`0.0000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"PARTIAL->PARTIAL": 2, "PASS->PASS": 13}`
- **Improved tasks**: 0 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.
