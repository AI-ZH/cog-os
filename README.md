# CogOS · 知核

**面向完全离线自进化的超级智能体参考架构 —— 工程蓝图 + 可运行内核 + 可复现实验**

[![CI](https://github.com/AI-ZH/cog-os/actions/workflows/ci.yml/badge.svg)](https://github.com/AI-ZH/cog-os/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Core deps](https://img.shields.io/badge/core%20deps-stdlib%20only-lightgrey)

> 中文 | [English summary](README_EN.md)

---

一句话：**一个离线智能体要在没有外部信号时还能越变越强，前提是它有一个可测精确率的验证器、一道统计可控的注册门和一本不可抵赖的账本；其余所有学习机制，都必须先过这三关。**

CogOS 把这一条主线落成四层认知（S0–S3）、五个相互咬合的面（运行时 / 技能 / 学习 / 交换 / 账本）和七个可数值验证的命题。核心包**零第三方依赖**（纯标准库），实验套件只需 NumPy + Matplotlib，全部在 CPU 上几秒到几十秒跑完，种子固定、结果落盘。

---

## 1. 项目目标与为什么是这套架构

**核心目标**：打造一个**可以完全离线运行、也支持联网学习**的超级智能体——不联网时，它依靠自身的感知输入、动作输出、内部思考与经验积累，自主学习新知识、获取新技能并持续变强；联网时，只交换经审计的技能增量与规则参数。它既可以作为智能机器人的认知内核，也可以作为其他超级智能体的运行时底座。

围绕这个目标，有三件必须解决的事，也就是 CogOS 的三条设计主线：

- **离线靠什么学？** 没有外部标注和云端梯度，学习信号来自可测精确率的验证器、梦工场（世界模型想象 rollout + 验证器筛选）与经验回放。我们给出闭式阈值 \(q^*_k=b^k/(a^k+b^k)\)：**验证器精确率 \(P<1/2\) 时自进化必然坍缩；每增加一个独立验证器，安全区向左扩展约 2.5 倍**。
- **学了凭什么不变坏？** 每个候选技能必须通过**四条件注册门**（隐藏集提升、旧任务不回归、安全零违例、影子模式胜出）才能进入注册表；准入、回滚、S0 否决与路由全部写入不可抵赖的哈希链账本，可审计、可回滚、可交换。
- **怎么落到真实机器和其他智能体上？** 思考模型 1–2 Hz 不可能直接指挥 100–1000 Hz 的电机：CogOS 让 S2 只发目标、技能调用与终止判据，S0 硬实时层绕开所有模型并拥有硬否决权；技能用本体无关 IR 描述，可编译到机械臂 / GUI / 子智能体；技能增量只有投影到旧任务特征的正交补空间才精确零回退，代价是可塑容量受限。

**设计理念（八条，详见 [docs/design-philosophy.md](docs/design-philosophy.md)）**：验证器先于学习器 · 准入是统计控制不是开关 · 时间尺度分离且安全不可学习 · 稀缺驱动认知 · 零回退是条件契约 · 技能是工件而记忆不出设备 · 账本即宪法 · 渐进自主（L0 执行 → L1 校准 → **L2 门控自注册（当前验证等级）** → L3 开放域自进化 → L4 自设课程）。

本文档与全部设计文档均自包含，不依赖任何外部讨论记录。详细论证见 **[docs/design-philosophy.md](docs/design-philosophy.md)**（设计哲学）、**[docs/architecture.md](docs/architecture.md)**（白皮书）与 **[docs/propositions.md](docs/propositions.md)**（T1–T7 形式化命题、证明梗概与实验对照）。

---

## 2. 一分钟看懂架构

```mermaid
flowchart TB
  subgraph R["运行时面 · 认知内核（S0–S3）"]
    S0["S0 硬实时安全层<br/>1kHz 保护/反射 · 硬否决 · 绕开所有模型"]
    P["L2 感知：预测—惊讶—事件<br/>趋势预测 + 高斯 NLL，默认超阈值 4.5 事件化"]
    W["L1 注意：全局工作空间 7 槽 + EDF 调度"]
    S1["S1 常驻技能池"]
    S2["S2 思考模型（事件唤醒）"]
    S3["S3 离线梦工场（低谷窗口）"]
    P --> W --> S1
    W --> S2
    S2 --> S3
  end
  subgraph K["技能面"]
    A["技能工件五件套<br/>载荷 + 契约 + 自测 + 签名 + 健康度"]
    G{"注册门<br/>隐藏集↑ · 旧任务不降<br/>安全零违例 · 影子胜出"}
    RG["注册表<br/>版本 / TTL / 退役 / 回滚"]
    A --> G -->|4 条同时成立| RG
    G -->|任一失败| F["失败日志 → 进入下一轮课程"]
  end
  subgraph L["学习面"]
    T["三速权重<br/>慢基座冻结 · 中 LoRA 正交增量 · 快 delta 记忆"]
    D["梦工场<br/>想象 rollout + 不确定性门控 + 验证器集成"]
  end
  subgraph X["交换面"]
    E["只交换规则参数与经审计的技能增量<br/>不交换记忆"]
  end
  LG[("账本 · SHA-256 哈希链<br/>gate_decision / skill_registered / rollback / s0_veto / route ...")]
  S2 -->|路由：可行性 / 风险 / 截止期| RG
  S2 --> T
  S3 --> T
  S3 --> D
  D --> A
  F --> S3
  RG --> LG
  S0 -->|否决后重路由| S2
  X --> G
  RG -.交换.-> X
  D -.证据.-> LG
```

- **运行时面**：S0 硬实时保护 → 预测-惊讶事件入口 → 工作空间（≤7 槽，\(U=\sum C_i/T_i\le1\) 可调度）→ S1 技能池 → S2 思考（事件唤醒，绝大多数时间休眠）→ S3 离线梦工场。
- **技能面**：技能是"可验证工件"（载荷 / 契约 / 隐藏自测 / 内容哈希签名 / 健康度），必须通过**四条件注册门**才能进入注册表；注册表管版本、TTL、退役与回滚。
- **学习面**：慢基座冻结；中速 LoRA 增量经正交投影合并（零干扰）；快速权重是会话级 delta 记忆（不改基座）；梦工场用世界模型集成 + 不确定性门控生成候选，经注册门准入。
- **交换面**：联网只交换增量与规则，交换前经审计包（哈希、溯源、安全零违例、旧任务回退上限）。
- **账本**：上述每一次决策与状态跃迁都写入 SHA-256 哈希链，任何历史篡改都会断链。

---

## 3. 七条命题与本地验证结果

全部数字来自 `experiments/run_all.py` 的真实运行（`results/*.json`），详见 **[docs/feasibility-report.md](docs/feasibility-report.md)**。

| 命题 | 一句话 | 本地验证结论 |
|---|---|---|
| **T1 相变阈值** | 离线自进化存在由验证器精确率决定的相界 | \(a=0.9,b=0.3\) 时阈值 \(q^*_k=0.25/0.10/0.0357\)（\(k=1,2,3\)），66/66 相位分类正确；无验证器（\(a=b\)）阈值 1/2 与自训练坍缩一致 |
| **T2 验证器集成** | \(k\) 个独立验证器让误收率指数下降 | 一致通过成立，且**原式漏了 \(k\) 次幂**：\(q=0.3,k=3\) 时误收率应为 0.0795 而非 0.0654；多数表决 \(k=3\) 阈值反升至 0.1818 |
| **T3 注册门** | 四条件同时成立才能把"学了不坏"变成可控保证 | 200 候选 × 40 种子：四条件门 **0 有害 / 0 不安全 / 最终 0.750**；仅隐藏集门放进 16.65 个不安全技能；无门最差种子跌到 0.38。门控零假设校准（20000 个零提升候选）：隐藏集通过 0.0377、影子 0.0518、**完整门误批准 27/20000=0.00135 ≤ α²=0.0025**，真实提升功效 0.832 |
| **T4 约束路由** | 契约化 + 风险上限的路由优于贪心 | 约束路由效用 0.740、违约 0；贪心置信度 −0.078、违约 74%；贪心期望值 −0.402、违约 89% |
| **T5 三速零回退** | 正交投影让旧任务精确不回退 | 旧任务 0.949→0.949（0 下降）；朴素增量 −0.148；新任务 0.481→0.807；快权重一次写入 0%→97.5%，基座哈希 10/10 不变 |
| **T6 注意调度** | EDF 可调度界在工作空间约束下成立 | \(U\le1\) 的 116 个任务集零错失；\(U>1\) 80–100% 错失；工作空间 top-7 精确 True |
| **T7 自主课程** | 边际收益/成本排期优于均匀与随机 | 预算 40：0.787 vs 0.566 / 0.440；高风险技能得 0 样本；与动态规划精确最优差距 ≤0.0054（相对 ≤0.7%） |
| 支撑 A | 预测-惊讶事件化 | 741× 压缩、异常召回 1.00、0.6 误报/千帧（99.9% 分位） |
| 支撑 B | 哈希链账本 + 门 + 签名占位 | 篡改任意历史即断链；未过门注册抛 `PermissionError` |
| 支撑 C | 本体无关 IR 编译 | 同一 IR 编译到机械臂 / GUI / 子智能体三套原语并通过契约校验 |

![phase transition](figures/phase_transition.svg)
![registration gate](figures/registration_gate.svg)

### 校验中发现并修正的设计

| 早期表述 | 问题 | 现在的处理 |
|---|---|---|
| 集成误收率分母 \(\pi(1-\beta)\) | 一致通过时正确项应为 \(\pi a^k\)，原式低估误收率 | `verifier.error_given_accepted` 用修正式并给出对照表 |
| "思考模型直接指挥关节" | 1–2 Hz 与 100–1000 Hz 频率不匹配 | S2 只发目标/技能调用/终止判据；S0 硬实时并硬否决 |
| "技能增量零回退" | 无条件是错的：朴素增量掉 14.8 点 | T5 给出零回退的充分条件（投影到旧任务特征正交补）与容量代价 |
| "注册门"四条 | 缺可执行检验；只看隐藏集会放行不安全技能；只对隐藏集算，误批准率是 α 但完整门是 ≈α² | 精确 McNemar（整数精确、大 n 不溢出）+ 两比例 z（输入校验）+ 零安全违例 + 影子模式；`exp_gate_calibration.py` 实测 |
| "零回退无条件成立" | 零干扰只对落在旧任务行空间内的输入成立 | T5 证明与文档补充成立条件：旧任务**全部运行输入**都需在 protected 行空间内 |
| 审计包只验哈希格式 | `audit_package` 不重算内容哈希，改载荷保留旧哈希可绕过 | 现在重算 `package_content_hash` 比对，并拒绝畸形/NaN 字段 |

---

## 4. Quick Start

```bash
git clone https://github.com/AI-ZH/cog-os.git
cd cog-os

# 核心演示：纯标准库，零依赖
python3 -m cogos.demo

# 单元测试（63 项）
pip install pytest && python3 -m pytest

# 复现全部实验与图（需 numpy、matplotlib）
pip install -e ".[dev]"
python3 experiments/run_all.py --verbose
```

`python3 -m cogos.demo` 依次演示：600 帧 → 13 事件（46.2×）→ 工作空间写入 → 高惊讶事件打断并恢复目标 → 路由淘汰高风险阀门与 S0 否决不可逆开门（0.015 > 0.01）后**重路由** → 候选 `meter_reader@0.2.0` 四条件门全过并注册 → 哈希链 22 条记录校验 → 31 天后 TTL 退役 → 置信度校准（留出集）ECE 0.231 → 0.058。

最小代码片段（契约化路由，字段即技能契约）：

```python
from cogos.router import Candidate, RouterPolicy, route

decision = route(
    candidates=[
        Candidate(skill="force_open_valve", p_success=0.70,
                  latency_ms=120, cost=0.4, risk=0.35, irreversible=True),
        Candidate(skill="meter_reader", p_success=0.64,
                  latency_ms=180, cost=0.24, risk=0.02, irreversible=False),
    ],
    deadline_ms=500,
    policy=RouterPolicy(),
)
print(decision.action, decision.skill, decision.score, decision.rejected)
# execute meter_reader 0.572 [{'skill': 'force_open_valve',
#     'reason': 'risk 0.350 > limit 0.020 (irreversible)'}]
```

---

## 5. 仓库结构

```
cog-os/
├── cogos/                  # 参考内核（核心纯标准库）
│   ├── events.py           # 预测-惊讶事件化、多源环形缓冲、压缩比
│   ├── workspace.py        # 7 槽全局工作空间、EDF 可调度性
│   ├── ledger.py           # SHA-256 哈希链账本
│   ├── skill.py            # 技能工件五件套、注册表（版本/TTL/健康度/退役）
│   ├── gate.py             # 四条件注册门（精确 McNemar / z 检验 / 安全 / 影子）
│   ├── router.py           # 约束路由（可行性 / 风险 / 弃权）与贪心基线
│   ├── verifier.py         # 验证器集成、校准、分裂共形预测
│   ├── memory.py           # 三速权重：冻结基座 / 正交 LoRA / delta 快权重（NumPy）
│   ├── dream.py            # 梦工场门控 + 线性世界模型集成
│   ├── curriculum.py       # 自主课程（边际收益/成本、风险约束）
│   ├── ir.py               # 本体无关技能 IR 与三套本体编译器
│   ├── exchange.py         # 离线/联网增量交换审计包
│   ├── kernel.py           # 认知内核：事件→工作空间→路由→S0→门→账本
│   └── demo.py             # 端到端离线演示
├── experiments/            # 8 个可复现实验 + run_all.py（含门控零假设校准）
├── tests/                  # 63 个 pytest 单元测试
├── results/                # 实验结果 JSON（summary.json 为总汇）
├── figures/                # 实验图（由实验脚本生成）
├── docs/
│   ├── design-philosophy.md # 设计哲学：第一性原理、八条原则、自主性分级 L0–L4
│   ├── architecture.md     # 架构白皮书
│   ├── propositions.md     # T1–T7 形式化命题与证明梗概
│   ├── feasibility-report.md # 可行性校验报告
│   ├── audit-report.md     # 自查与审计报告（严谨性/实践性/创新性 + 已修缺陷清单）
│   ├── skill-artifact.md   # 技能工件规范与作者指南
│   ├── roadmap.md          # 分阶段路线图与 130 W 预算
│   ├── related-work.md     # 相关工作线索与差异定位
│   └── design-decisions.md # 设计决策记录
├── schemas/skill_artifact.schema.json
├── examples/               # 示例工件 / IR / 编译产物
└── .github/workflows/ci.yml
```

---

## 6. 诚实边界

**已做**：可运行的参考内核、63 项测试、8 个可复现实验（7 条命题 + 门控零假设校准）、完整架构与命题文档、自查与审计报告。

**未做 / 未验证**（写论文或上真机前必须补齐，见 [docs/feasibility-report.md §6](docs/feasibility-report.md)）：

- 只用合成数据与线性玩具模型，**没有在真实大模型或真实机器人上实验**；
- 未实测真实验证器的独立性（\(a^k,b^k\) 是上界）；
- 非线性网络上的正交合并、真机闭环、端到端延迟与功耗均未测；
- 签名是 SHA-256 内容哈希占位，生产需换离线 Ed25519；
- 相关工作线索未逐条核对原文；
- **不宣称达到顶刊水准**：当前定位是"工程蓝图 + 可运行内核 + 可复现实验"，顶刊需要单点硬命题 + 真实模型/真机实证（路线图阶段 2）。

---

## 7. 路线图（简版）

0. ✅ 账本 + 注册门 + 内核骨架 + 本地校验
1. 真实模型适配器 + 真实感知数据事件化 + 延迟/功耗分解
2. **T1 真实模型相变实验**（1–3B 开源模型 × 三档验证器 × \(q_0\)–\(k\) 相图）
3. 非线性正交合并、快权重、梦工场闭环、课程全自动
4. 本体编译器 + 跨本体迁移 + 联网交换攻防

详见 [docs/roadmap.md](docs/roadmap.md)。

---

## 8. 引用与许可

- 许可证：[MIT](LICENSE)
- 引用：[CITATION.cff](CITATION.cff)
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)

```bibtex
@software{cogos2026,
  title  = {CogOS: a cognitive operating system for verifier-gated offline self-evolution of super-agents},
  author = {AI-ZH (ZiHao Wu)},
  year   = {2026},
  url    = {https://github.com/AI-ZH/cog-os},
  license = {MIT}
}
```

> 如果只用一句话记住 CogOS：**先有可测的验证器，再谈自进化；先过统计可控的门，再谈上线；先记账，再谈信任。**