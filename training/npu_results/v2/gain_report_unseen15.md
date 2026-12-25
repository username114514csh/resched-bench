# ReschedBench Fine-Tuning Gain Matrix

> Paired bootstrap draws: `10000` (seed=`42`). All p-values computed with exact stdlib math (no scipy/numpy).

## 1. Model Summary

| Run | Agent ID | n | PASS | Feasible | Avg Score | Frozen Viol. | Clean FA | Avg Gap (%) | Avg Steps | Avg Tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | `hf_npu/Qwen2.5-7B-Base` | 15 | 6.67% (1/15) | 20.00% | 0.1581 | 13.33% (2/15) | 0.00% (0/2) | 4.88% | 8.60 | 28966 |
| **SFT** | `hf_npu/Qwen2.5-7B-SFT-v2` | 15 | 66.67% (10/15) | 73.33% | 0.7109 | 0.00% (0/15) | 0.00% (0/2) | 2.94% | 7.80 | 33966 |
| **DPO** | `hf_npu/Qwen2.5-7B-DPO-v2` | 15 | 80.00% (12/15) | 80.00% | 0.7912 | 0.00% (0/15) | 0.00% (0/2) | 0.73% | 7.60 | 37470 |

## 2. Pairwise Gain & Significance Matrix

| Comparison | n | ΔPASS (pp) | ΔScore [95% CI] | Frozen Drop (pp) | Clean FA Drop (pp) | Gap Drop (pp) | McNemar p (PASS) | Boot p (Score) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT vs Base** | 15 | +60.00 | +0.5527 [+0.2321, +0.8209] | +13.33 | +0.00 | +1.93 | 0.0117 | 0.0005 |
| **DPO vs Base** | 15 | +73.33 | +0.6331 [+0.4064, +0.8539] | +13.33 | +0.00 | +4.14 | 0.0010 | <0.0001 |
| **DPO vs SFT** | 15 | +13.33 | +0.0803 [-0.1050, +0.2803] | +0.00 | +0.00 | +2.21 | 0.5000 | 0.4216 |

## 3. Transitions & Error Breakdown

### SFT vs Base

- **PASS discordant pairs**: `0->1 = 10`, `1->0 = 1` (exact p=`0.0117`, mid-p=`0.0063`, chi2_cc=`5.8182`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 3, "FAIL->PARTIAL": 1, "FAIL->PASS": 8, "PARTIAL->PASS": 2, "PASS->FAIL": 1}`
- **Improved tasks**: 11 | **Regressed tasks**: 1
- **Regressions to inspect**: `v04_mk02_fjsp_clean_decoy` (PASS->FAIL, -1.0000)
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs Base

- **PASS discordant pairs**: `0->1 = 11`, `1->0 = 0` (exact p=`0.0010`, mid-p=`0.0005`, chi2_cc=`9.0909`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 2`, `clean->viol = 0` (exact p=`0.5000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 3, "FAIL->PASS": 9, "PARTIAL->PASS": 2, "PASS->PASS": 1}`
- **Improved tasks**: 11 | **Regressed tasks**: 0
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.

### DPO vs SFT

- **PASS discordant pairs**: `0->1 = 2`, `1->0 = 0` (exact p=`0.5000`, mid-p=`0.2500`, chi2_cc=`0.5000`)
- **Frozen-violation drop discordant pairs**: `viol->clean = 0`, `clean->viol = 0` (exact p=`1.0000`)
- **Clean-control false-alarm drop pairs**: `FA->clean = 0`, `clean->FA = 0` (exact p=`1.0000`)
- **Verdict transitions**: `{"FAIL->FAIL": 2, "FAIL->PASS": 2, "PARTIAL->FAIL": 1, "PASS->PASS": 10}`
- **Improved tasks**: 2 | **Regressed tasks**: 1
- **Regressions to inspect**: `v04_mk03_fjsp_triple_cascade` (PARTIAL->FAIL, -0.7875)
- **Note**: Small paired sample (`n=15 < 20`); interpret p-values conservatively until full held-out suite runs.
