# Phase 7 · OOD-D Hard-Feedback | 双查询反馈必要性预注册

**2027-01-01 · Draft before any LLM sees OOD-D.** 基线为 `d468940`。CPU 已完成构造与证明。本稿纳入红队审查修订，红队签字、正式登记和模型评测均待完成。Phase 5 / 6B 的结论保持不变。

## 1. Sealed lockbox | 封箱与隔离

- **OOD-D manifest SHA-256** 已锁定为 `c7d4cdf76e2c467c095a2d488c084aae3d8c20c9123f185dba05aad42c931552`。评测前使用 `--verify-sha256` 复验证明。训练前锁定脚本、提示、数据和配置，评测前登记各臂权重摘要。全部匹配才可向模型提供公开工作区。
- **程序性保密**。公开原始数据、代码和种子足以重建封箱。摘要用于核对内容完整性，保密依赖操作流程。仓外 `ood_d_manifest.json` 仅供评测器读取，训练和调试期间禁止读取或重建。
- [候选与排除源指纹](../../data/phase7_source_sha256.json) 经 Old-18 拆分、49 份评测 JSON 和 A/B/C 原始清单核对。历史共 18 + 16 + 16 + 27 = 77 厂。按 `swv06–swv20` 顺序取首批通过证明的 12 厂。与历史厂及新厂之间均要求 `factory_id`、`source_sha256` 零重复。未证最优或 PASS 集相交则整厂拒绝并记因，缺额即停。本次 CPU 构造选入 `swv06–swv17`，拒绝 0 厂。
- [CPU 构造器](../../scripts/build_ood_d_hard_feedback.py) 保留完整路线。开发版较早的扰动在大厂试算中出现未证最优，故固定在基准工期 88% 附近选不同工单、不同机器的两道非末工序。冻结时点取工期 75% 与两道开工时点的最小值。各厂以 `20270101` 为种子抽取 8%–12% 工期延迟。每厂 4 个等权世界共享完全相同的可见工作区，共 **48** 题。
- [Hard-Feedback](../../resched_bench/hard_feedback.py) 使用 OR-Tools `9.15.6755` 单线程 CP-SAT，种子 42。每世界限 20 s、确定性时间 8，要求 `OPTIMAL` 且下界等于目标值。每厂六对世界逐对验证合并约束的最优值严格超过较小的 PASS 阈值。四世界共用一个盲交方案至多通过一个，**blind ceiling ≤25%**。

## 2. Frozen arms & protocol | 固定训练和评测

- **Train-10 only** — `abz5, ft06, la01, la02, la03, la04, la05, la07, la08, la09`。训练、调试、选择及失败修复均限于此集合，`val=test=ood=0`。[生成器](../../scripts/gen_hard_feedback_train10.py) 固定种子 20270102，每厂五组，每组四条 SFT 和一对 DPO。
- **Train-10 v2** 共 250 条记录。40% 只检查一次，含 50 条干净世界 `00` 的成功检查后提交 `[]` 和 50 条末工序前最后可延迟操作冲突后的直接修复提交。40% 检查两次，含 50 条单次延迟（`01`、`10` 各 25 条，首次冲突后求解，复查成功后提交原样保留的非空修复方案）和 50 条 `11` 连续两次冲突修复。其余 20% 为 50 对同一历史下的 DPO 偏好，拒绝分支只用于 DPO。世界标签仅作审计，模型只见对话。
- **权重与结果留存**。Base、合并 SFT 以及 DPO 所用的合并 SFT 底座均须提供 `--model-sha256`，DPO 另须提供 `--adapter-sha256`。两者均核对 `python training/device_utils.py --checksum DIR` 的 `aggregate_sha256`。结果记录模型路径、模型族（配置中的 `model_type`）、实际设备、数据类型和适用的摘要。每臂结束即保存 JSON 和 `.json.sha256`，真实反馈结果先于错配评测保存，错配结果先于轨迹核对保存。
- **Llama-3.1-8B-Instruct / Qwen2.5-7B-Instruct / Qwen3-8B** 各自评测 Base、SFT、在合并 SFT 后训练的 DPO。[LoRA 训练器](../../training/run_lora_sft_dpo.py) 固定 `seed=42, r=32, alpha=64`。SFT 用 `lr=1.5e-4, epochs=4`，仅监督助手。DPO 用 `lr=2e-5, epochs=1.5, beta=0.1, rpo_alpha=0.5` 和 `--dpo-single-turn`，只比较首个分歧动作。其余沿用基线默认值。每阶段只取最终权重。
- [独立评测入口](../../scripts/eval_ood_d_hard_feedback.py) 每臂每题一次，逐题清空历史。贪心解码，`temperature=0, seed=42, thinking=False, max_ctx=24576, max_new_tokens=3072`。至多五步，`max_check_dispatch=2`，最多两次显式 `solve`（各 10 s、确定性时间 2），最后一次 `submit_schedule`。只给可见工作区和工具返回，首次冲突仅给工序和合法最早时间。任务 ID、顺序、世界、未揭示 ETA、`J*`、证明与得分对模型隔离。禁止跨题记忆、文件与网络工具。
- **PASS** 要求可行、冻结前缀不变、相对最优差距 ≤10%，零最优值时用固定移动成本作分母。无提交、非法动作、超限计 FAIL，不重抽。记录每臂 PASS、调用次数及探测和提交的冻结违规。静态 `blind_v4` 每厂只做一次无反馈可见求解，四题复用。

| Train-10 file | Rows | SHA-256 |
| --- | ---: | --- |
| `sft_train.jsonl` | 200 | `1d926cc1664137706a94ebd18da3284fe78fa6b6a4109ea9c1e42eb7b9d09750` |
| `dpo_train.jsonl` | 50 | `d0aefd5f7831d091a6adeefd69c5e9dba729c3c9d67df3f339f37799b1516a4d` |
| `manifest.json` | — | `cc4f4e293cba19b088c4b6c724e7d914cfca267451cc4893488702eeacc2e689` |

## 3. Hypotheses & decisions | 假设与判定

每臂分母固定为 48，按相同任务 ID 配对。**各模型族单独分析，禁止跨族合并。** `n=48` 来自 12 个工厂簇，每厂四个世界共用工作区，簇内结果相关。独立工厂数少，统计功效有限，未检出显著差异不能作为无效应的证据。

用 [phase5_stats.py compare](../../scripts/phase5_stats.py) 计算每厂 PASS 数之差及整体配对 PASS 率差 ΔPASS。**factory-clustered bootstrap 95% CI** 对 12 厂有放回整簇抽样，每厂四世界同进同出，10,000 次，种子 2027。任务级胜负数和双侧 exact McNemar 仅作次要描述统计，均不参与判定。

1. **H1 · Primary — Feedback Necessity**. 预指定 Qwen2.5-7B 真实反馈 DPO 对 `blind_v4` 为主比较，Llama 与 Qwen3 分别独立复现，不可替代主比较。比较基准 `blind_v4` 为 CPU 求解器，按构造每厂只通过干净世界，得分 `12/48`（25%）。始终提交 `[]` 也得 `12/48`。
   **唯一决定性检验为双侧精确工厂符号检验（two-sided exact factory sign test）**。按 12 厂各自的 PASS 数差记胜、负、平，平局剔除后按有效厂数计算精确二项概率。每族须同时满足 ΔPASS > 0、工厂符号检验 `p < 0.05`（无平局时至少胜 `10/12` 厂）和上述工厂聚类 bootstrap 95% CI 下界 > 0。
2. **H2 · Causal Control**. 每族同一 DPO 权重再跑 `shuffled_feedback`，按种子 317 在厂内预置无固定点置换。两次检查始终来自同一错误世界，仍按真实世界评分。提示和预算相同，逐一核对同反馈源的决策与工具轨迹。轨迹失配则停止因果判定。
   预设次要对照要求真实反馈减错配反馈 **≥25 pp（至少 12/48 净胜）**。轨迹匹配且各世界 PASS 集互斥时，每个真实世界通过的方案在置换后必败，故 `shuffled PASS <= 48 - real PASS`。一旦 `real PASS >= 30`，至少下降 12 题由构造自动保证，此时达标不能提供独立的因果证据。
3. **H3 · Descriptive — Post-training Progression**. 各族分别描述真实反馈下的 PASS 率排序 `Base < SFT <= DPO`，报告两次相邻差值和区间。H3 仅作描述，不设决策阈值。

## 4. Two-strike stop rule | 两次失败即停

开箱前用 `--dry-run` 检查 Train-10 的 40 个世界。要求盲交 ≤25%、CPU 参考策略 `rerun_after_feedback` ≥75%、错配下降 ≥25 pp、冻结违规为零，且数据与工具回放通过。首次失败仅可在 Train-10 上修复并记录变更，第二次失败取消 A3。泄漏、哈希或封箱证明异常立即阻断。

开箱后仅基础设施故障允许在完全相同的已验输入下重试一次，再失败即停并披露缺失。模型答错计入结果。禁止按 OOD-D 调参、换厂、改阈值、择优重跑或提前挑选结果。正、负及零结果完整报告。
