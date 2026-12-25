# Track 4.3 备选课题技术蓝图：HKUDS Long-Horizon RSI Harness 架构设计

> **定位**：ModelScope AI Open 2027 备选赛道（**4.3 — HKUDS Long-Horizon Recursive Self-Improvement**）精简落地蓝图。
> **核心前提**：在**统一固定开源底座模型**、**统一算力/Token 预算**、**两周封闭无人值守赛季（严格禁止人工干预）**条件下，通过 Harness 工程实现跨任务经验迁移、安全沙箱自改（含回归门禁与自动回退）以及对 2 款未公开 AGX 新游戏的快速零样本自适应。

---

## 1. 赛题评分结构与工程瓶颈对齐

| 维度 | 权重 / 硬约束 | 决定性胜负手 | 本蓝图对应机制 |
| :--- | :--- | :--- | :--- |
| **通用长程任务** | 客观分 **70%** | 跨步骤状态一致性、工具错误自恢复、预算节奏控制 | 不可变内核调度 + 分层记忆 + 预算节流阀 |
| **AGX 游戏对战** | 客观分 **30%**（9 款游戏，含 **2 款未公开新游戏**） | 规则自动探测、快速合法基线、在线局后复盘迭代 | 3 阶段新游戏自适应引擎（Probe → Baseline → Refine） |
| **主观评审** | 总分 **30%**（经验迁移 / 自改能力 / 两周稳定性） | 可审计的技能复用率、自改净增益证据、零崩溃无人值守 | 结构化技能库 + 沙箱回归门禁 + 不可变审计账本 |
| **硬性赛规** | 固定开源底座、统一预算、两周零人工干预 | 杜绝自改改坏内核、上下文膨胀、后期预算耗尽 | 内核只读锁 + 原子回退（LKG）+ 预算分段池 |

---

## 2. 总体架构（不可变内核 vs 可自改策略层）

核心设计原则：**把“永远不能被改坏的安全壳”与“允许持续进化的策略层”物理隔离**。两周无人值守期间，智能体只能修改受控工作区内的策略/技能/提示词/局部启发式模块，绝不允许触碰看门狗、预算器、回退器和合规过滤器。

```mermaid
flowchart TD
    IN["Task / AGX Episode Stream"] --> GOV["Immutable Kernel: Budget Governor & Compliance Guard"]
    GOV --> ROUTER["Task / Game Router (Known vs Unseen Probe)"]
    ROUTER --> MEM["Hierarchical Memory (Working / Episodic / Semantic)"]
    ROUTER --> SKILL["Skill Library (Core Agnostic + Domain Adapters)"]
    MEM --> EXEC["Fixed Base Model Executor (Sandboxed Tools)"]
    SKILL --> EXEC
    EXEC --> LOG["Immutable Telemetry & Failure Attribution Ledger"]
    LOG --> RSI["Sandboxed Self-Mod Engine (Mutable Layer Only)"]
    RSI --> GATE{"Regression Gate & Canary Eval"}
    GATE -- "Pass & Net Gain" --> PROMOTE["Atomic Promote to Active Version"]
    GATE -- "Fail / Regress" --> ROLLBACK["Instant Rollback to LKG + Cooldown"]
    PROMOTE --> SKILL
    PROMOTE --> MEM
```

---

## 3. 四大核心子系统设计

### 3.1 分层记忆系统（Hierarchical Memory）

防止两周长程运行中上下文腐烂（Context Rot）和错误经验污染：

1. **L1 工作记忆（Working Context，单局生命周期）**
   - 仅保留当前回合状态摘要、最近 $K$ 步关键工具观测（大输出强制截断并存盘取哈希索引）、以及当前子目标栈，单局结束即清空。
2. **L2 情景账本（Episodic Ledger，只追加不可篡改）**
   - 每局结束落盘 1 条精简结构化记录：`{task_family, domain_tag, outcome, score, tokens_used, failure_category, root_cause_signature, skills_invoked}`。
   - 复用三分法归因逻辑区分“环境波动”与“策略缺陷”，防止把偶发环境超时错误提炼成永久规则。
3. **L3 语义策略库（Semantic Playbook，置信度衰减与淘汰）**
   - 仅当同一失败模式在 $\ge 2$ 次独立任务中复现、或某策略在回归集上带来统计正向收益时，才允许写入 L3。
   - 每条记忆附带 `confidence`、`hit_count`、`last_verified_step` 与上限条数（如 Top-64 条按域检索），过期或验证退化的条目自动降权回收，确保第 14 天检索信噪比不低于第 1 天。

### 3.2 技能库抽象与跨任务迁移（Skill Library）

直击 30% 主观分中的“经验迁移”核心指标——不靠堆砌冗长自然语言经验，而是沉淀**可组合、可校验、带契约的微技能**：

- **统一技能契约（Skill Manifest）**：每个技能封装为独立模块，强制包含 `skill_id`、`domain_tags`、`input_schema`、`preconditions`、`implementation`（Python 确定性工具或结构化 Prompt 模板）、`unit_tests`、`verified_win_delta`。
- **双层解耦目录**：
  - **Domain-Agnostic Core Skills（跨任务底座）**：状态差分检查、约束冲突诊断、结构化搜索/束搜索（Beam/MCTS 模板）、沙箱代码测试修复、严格 JSON 输出自检、早停与预算止损。这类技能同时服务 70% 通用长程任务与 30% AGX 游戏。
  - **Domain Adapters（轻量领域适配器）**：把特定任务/游戏的观测解析为统一状态表示（状态特征 + 合法动作集 + 启发式估值接口），让 Core Skills 直接零修改复用。
- **迁移审计指标**：账本自动统计 `cross_domain_reuse_rate`（某技能在非诞生任务域被调用且任务通过的比例），形成客观可展示的主观评审证据链。

### 3.3 安全沙箱自改 + 回归门禁自动回退（Sandboxed RSI & Rollback Gate）

解决两周封闭赛季最大风险——**“自改把系统改崩，且无人能救场”**：

1. **物理权限边界（Read-Only Kernel）**
   - 不可变层（OS 只读权限 + 启动哈希校验）：`kernel/runner.py`、`kernel/budget.py`、`kernel/rollback.py`、`kernel/regression_gate.py`、`kernel/compliance.py`。
   - 可自改层（Mutable Overlay）：`mutable/skills/`、`mutable/adapters/`、`mutable/prompts/`、`mutable/planner_params.json`。
2. **五步原子自改流水线**
   - **Step 1 诊断立项**：仅在累积足够失败样本（如连续 3 次同签失败或阶段窗口到期）且预算允许时触发自改，严禁每局盲改。
   - **Step 2 隔离补丁**：在临时 `git worktree` / 目录快照中生成最小增量补丁（单次限改 $\le 2$ 个模块、行数上限保护）。
   - **Step 3 静态安全门禁**：AST 扫描禁止网络外联、禁止越界读写不可变内核、禁止 `eval`/无限循环风险、语法与单测 100% 通过。
   - **Step 4 冻结金丝雀回归集（Frozen Canary Suite）**：在固定小型回归集（覆盖通用长程代表题 + 已知 AGX 轻量局）上对比 `Candidate` vs `LKG`（Last-Known-Good）：
     - 硬门禁：崩盘率必须为 `0%`、已通过基准题零退化（Zero-Regression）、单步耗时/Token 增幅 $\le +15\%$。
     - 净增益门禁：目标子集得分提升超过噪声容差才放行。
   - **Step 5 原子切换或秒级回退**：通过则更新 `LKG` 指针并记录版本哈希；未通过则直接丢弃沙箱、恢复 `LKG`，并对同一失败簇施加指数退避冷却（Cooldown，防反复烧 Token 原地打转）。
3. **运行期看门狗兜底**
   - 即使补丁通过了离线金丝雀，若上线后连续 $N=3$ 局出现异常崩溃或得分骤降 $> 25\%$，不可变看门狗自动触发 **Live Auto-Rollback** 回滚至上一版 `LKG` 并标记该补丁黑名单。

### 3.4 AGX 2 款未公开新游戏快速自适应机制

针对赛季中突然投放的 2 款未知规则/未知状态空间 AGX 游戏，设计三阶段低预算自适应协议：

| 阶段 | 预算占比（该游戏分配额） | 核心动作 | 阶段产出 |
| :--- | :---: | :--- | :--- |
| **Phase 0：规则探测（Mechanics Probe）** | 5%–10% | 系统性执行边界探索动作，自动归纳观测字段语义、合法动作约束、即时奖励信号、回合终止条件与确定性/随机性特征 | 结构化 `mechanics_spec.json` + 自动生成的轻量状态解析 Adapter |
| **Phase 1：合法基线合成（Fast Legal Baseline）** | 15%–20% | 基于 `mechanics_spec.json` 自动合成动作合法性过滤器 + 简单价值启发式，直接挂载 Core Skills 中的 1-step Lookahead / Beam / MCTS 模板 | 零非法动作、可稳定完赛的非平凡基线策略 |
| **Phase 2：战局复盘自进化（Post-Mortem RSI）** | 70%–80% | 对败局关键转折步做反事实归因，迭代更新局面估值函数与开局/残局技能模块，所有更新均过“历史对局回放 + 镜像自博弈”门禁 | 持续爬升胜率的稳健特化策略 |

- **防过拟合保障**：新游戏特化代码严格隔离在 `mutable/adapters/agx_<game_id>/`，不污染通用 Core Skills；仅当提炼出跨游戏共性模式（如通用资源守恒校验、对手建模接口）时才经完整回归门禁升格至 Core。

---

## 4. 统一预算治理与 14 天稳定性控制

1. **三池预算切分（Budget Partitioning）**
   - **75% 常规执行池**：按天/按任务权重均匀释放，每局设软上限（触发收敛提示词直接输出当前最优合法解）与硬上限（强制止损提交）。
   - **15% 自改研发池**：严格限制单日自改次数与金丝雀评测成本，避免 RSI 反思吞噬主任务 Token。
   - **10% 战略机动池**：专门预留给赛季中后段出现的 2 款未公开新游戏 Phase 0/1 冷启动，杜绝“前期花光、后期遇新题断粮”。
2. **断点续跑与状态幂等**
   - 每次原子状态变更写 `checkpoint_ledger.json`（含 `lkg_version`、`budget_remaining`、`active_skills_sha256`、`cooldown_table`），进程意外重启可从最近安全点零污染恢复。

---

## 5. 防违规红线与合规自检清单

- **零人工干预红线**：封闭赛季开启后彻底关闭外部交互通道、Webhook、远程配置拉取与手动热修；所有决策与自改闭环在容器内自治完成。
- **底座模型纯净红线**：严格绑定赛事指定的固定开源底座端点，禁止隐蔽调用第三方商业 API、蒸馏外挂模型或外部解题服务。
- **反作弊与沙箱边界红线**：禁止探测评测机宿主机路径、环境变量密钥、隐藏测试集或伪造评测完成信号；所有工具调用均经过不可变内核的路径白名单校验。
- **自改可审计红线**：每一版自改 Diff、金丝雀回归报告、回退原因均自动固化在不可变日志目录，便于复赛 30% 主观评审直接追溯“学到了什么、改了什么、为何有效”。
