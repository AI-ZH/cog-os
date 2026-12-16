# 自查与审计报告（v0.1.1）

> 性质：**作者内部自查**，不是第三方独立审计。范围：`cogos/` 全部模块、`experiments/` 全部实验、`tests/`、`docs/` 与仓库工程配置。方法：逐行读代码 + 重新推导命题 + 针对可疑点写反例/新实验 + 全量回归（`pytest`、`cogos.demo`、`experiments/run_all.py`、`check_reproducible.py`）。
>
> 原则：宁可把问题写出来，也不把"看起来对"当成"已经验证"。

---

## 1. 总体评价（v0.1.0 → v0.1.1）

| 维度 | 评分 | 主要优点 | 主要短板（未解决） |
|---|---|---|---|
| 理论严谨性 | **B+**（原 B） | 七条命题都有形式化表述、可证伪条件与数值对照；本轮补齐了假设（独立性、吸收边界、零干扰的输入空间条件）、把注册门的误批准率从"≤α"收紧为"≈α²"并有 20,000 次零假设实测；T7 增加精确 DP oracle；演示校准改为留出集评估 | 全部结论仍来自合成数据/线性玩具模型；验证器独立性、真实模型相变、非线性正交合并、真机闭环均未实证（见 §6） |
| 可实践性 | **B** | 核心零第三方依赖、纯标准库可跑；63 个单测 + 8 个实验 + CI；本轮补上注册表 JSON 持久化、完整性复核、内核时间单位统一与输入校验，能作为工程脚手架直接接入真实模型/机器人适配层 | 无任何真实模型/传感器适配器；签名是内容哈希占位；无并发/实时线程实现；130 W 预算未经实测校准 |
| 创新性 | **B** | 真正的差异化不在"分层"本身，而在把"离线自进化是否成立"做成**可测阈值 + 统计可控的准入 + 条件化的零回退定理**，并给出可证伪基准；alpha² 级误批准率与功效测量在智能体技能准入语境下较少被明确处理 | 多数零件（McNemar、z 检验、共形预测、EDF、LoRA、delta 规则记忆、world model）都是已有工具的组合；相关工作的原文与引用尚未逐条核对；目前是"强工程蓝图 + 机制验证"，离顶刊的"单点硬实证"还有距离（需路线图阶段 2） |

一句话：**v0.1.1 修掉了若干"真 bug"（其中两个会直接破坏安全/覆盖保证），把理论声称的边界条件写清楚了，但没有改变"尚未在真实模型/真机上验证"这一根本事实。**

---

## 2. 已修复的缺陷清单

| 编号 | 位置 | 严重度 | 问题 | 修复 | 测试 |
|---|---|---|---|---|---|
| F1 | `cogos/verifier.py` `SplitConformal.calibrate` | **高（理论保证失效）** | 当 \(\lceil(n+1)(1-\alpha)\rceil>n\)（如 \(n=2,\alpha=0.01\)）时把秩截断到 \(n\)，返回有限阈值，分位数不再满足覆盖保证 \(\Pr(Y\in\mathcal C)\ge1-\alpha\) | 秩超过 \(n\) 时令 \(\hat q=+\infty\)（返回全集，覆盖率为 1）；这是 split conformal 的标准边界处理 | `test_split_conformal_small_calibration_returns_infinite_quantile` |
| F2 | `cogos/exchange.py` `audit_package` | **高（审计可被绕过）** | 只检查 `content_hash` 是 64 位十六进制，**从未用包内容重算并比对**：篡改 `evaluations`（如把隐藏通过率改成 1.0、安全违例改成 0）后保留旧哈希仍能通过审计 | 用 `package_content_hash(package)` 重算并要求与声明哈希一致 | `test_audit_rejects_tampered_payload_under_old_hash` |
| F3 | 同上 | 中 | `evaluations` 字段类型异常（非 dict、字符串数字、NaN）会让审计函数抛异常而非返回"拒绝" | 增加类型检查与 `_finite()` 有限数值转换，畸形包一律拒绝并给出理由 | `test_audit_handles_malformed_numeric_fields_without_crashing` |
| F4 | `cogos/gate.py` `mcnemar_one_sided` | 中 | 用 `float(2**n)` 做分母，不一致对数 \(n>1023\) 时 `OverflowError` | 抽出 `mcnemar_one_sided_counts(b,c)`，用整数求和后 `numerator / (1 << n)`，任意大小不溢出 | `test_mcnemar_counts_exact_and_large_n_no_overflow`（n=1500） |
| F5 | `cogos/gate.py` `evaluate` / `two_proportion_z_test` | 中 | 未校验影子试验成功数 \(\le\) 试验数、安全违例 \(\le\) 总数；非法输入可能静默通过或产生误导 p 值 | 非法计数直接抛 `ValueError` | `test_gate_input_validation` |
| F6 | `cogos/demo.py` 第 6 步 | 中（演示严谨性） | 置信度校准在**同一批数据**上拟合并评估 ECE，分箱校准的样本内收益被当作效果展示 | 改为 fit 80 / eval 120 的留出评估；ECE 0.231 → 0.058（不再是 0.258 → 0.019）；所有文档同步更新 | `cogos.demo` 运行输出；`ece_raw/ece_calibrated` 写入返回字典 |
| F7 | `cogos/kernel.py` | 中 | 时间单位混用：`clock` 是秒，但 `rollback_skill` 把 `day=self.clock` 写进以"天"为单位的 TTL 账目；`admit_skill` 注册时未做 TTL 过期检查 | 新增 `SECONDS_PER_DAY`、`day()` 方法；`admit_skill` 传 `day=self.day()`；`rollback_skill` 用 `day()`；`advance()` 拒绝负时间 | `test_kernel_clock_units_and_day_helper` + 原有内核测试 |
| F8 | `cogos/memory.py` `ThreeSpeedModel` | 中 | 若 `FastWeightMemory.value_dim>1`，`logits()` 用 `[:len(out)]` 静默截断，可能产生维度错配而不报错 | 构造时显式拒绝 `value_dim != 1`，并用 `reshape(len(out))` 精确校验长度 | `test_three_speed_rejects_multi_value_fast_memory` |
| F9 | `experiments/*` 文档字符串 | 低 | 实验编号与 `docs/propositions.md` 不一致（如 `exp_router` 标成 T3，文档里是 T4；`exp_three_speed` 标成 T6，文档是 T5） | 统一为文档编号，事件压缩标为 "Supporting A" | 文档审阅 |
| F10 | `experiments/exp_three_speed.py` | 低 | 用 Python 内建 `hash(bytes)` 检验基座权重未变；它带进程随机盐，不是内容寻址哈希 | 换用 `memory.stable_hash`（SHA-256） | `exp_three_speed` 重跑结果一致（`base_unchanged_all=True`） |
| F11 | `cogos/skill.py` `SkillRegistry` | 中（可用性 + 完整性） | 注册表不能持久化，重启即失；也无法发现注册后工件被就地篡改 | 新增 `to_dict/from_dict/save/load`、`verify_integrity()`（重算每个已注册工件的 content_hash 与记录比对）、`attach_handler()`（handler 不参与内容哈希，加载后重绑） | `test_registry_integrity_detects_post_registration_tampering`、`test_registry_json_roundtrip_and_attach_handler` |

另：测试数 53 → **63**；`experiments/` 新增 `exp_gate_calibration.py` 与 `check_reproducible.py` 纳入同一套总跑流程。

---

## 3. 理论严谨性加强（文档与实验）

1. **T1（相变阈值）补齐三个前提与边界**：验证器条件独立同分布、\(a>b\)、总体动力学（\(M\to\infty\)）。明确 \(q=0,1\) 为吸收态、\(q^*\) 为不稳定不动点、有限 \(M\) 噪声会在阈值邻域造成双稳态；新增 §11 讨论相关验证器：此时阈值改为 \(q^*_{\text{joint}}=b_{\text{joint}}/(a_{\text{joint}}+b_{\text{joint}})\)，独立假设下的 \(b^k/(a^k+b^k)\) 只是乐观上界。
2. **T3（注册门）收紧误批准率声称**：v0.1.1 起修正的表述："门仍可能以 ≤α 概率接受无提升候选"只对隐藏集单测成立。完整门需要**隐藏集 McNemar 与影子 z 检验两次独立显著**，故零提升候选的完整误批准率是 \(O(\alpha^2\cdot\Pr(\text{不回归}))\)，代价是功效下降。新增 `exp_gate_calibration.py` 直接实测（20,000 个零提升候选 + 4,000 个真实提升候选）：

   | 量 | 实测 | 参照 |
   |---|---|---|
   | 零提升候选：隐藏集单测通过率 | 0.0377 | ≤ α = 0.05（精确检验偏保守） |
   | 零提升候选：影子单测通过率 | 0.0518 | ≈ α = 0.05（z 近似） |
   | 零提升候选：不回归通过率 | 0.6472 | 约 0.60 |
   | **零提升候选：完整门误批准率** | **0.00135（27/20000）** | ≤ α² = 0.0025 |
   | 真实提升候选（0.75 vs 0.55）：批准率（功效） | 0.832 | 受影子试验数 90 限制 |

3. **T5（正交零回退）写清成立条件**：零干扰只对**落在被保护行空间内**的输入成立；实验里旧任务测试集与训练集采样自同一 16 维子空间，所以 logits 逐位一致（`np.allclose`）；若旧任务测试输入含子空间外方向则不再保证。这把"零回退"从口号收紧为可检查的工程条件（用更杂的旧任务探针集逼近）。
4. **T6（EDF）补充仿真口径**：作业在截止时刻仍有剩余即计一次错失并从队列剔除（不再拖累后续作业），`deadline_misses` 是该口径下的下界；不影响 \(U\le1\) 零错失的结论。
5. **T7（课程）增加精确最优 oracle**：新增 `cogos.curriculum.optimal_allocation`（动态规划，代价离散到 0.1 预算单位）。贪心与本实例精确最优差距：预算 40/80/160/320 分别为 0.0054 / 0.0000 / 0.0010 / 0.0002（相对 ≤0.7%）。仍明确声明这是**实例上接近最优的实证**，不等价于一般不等成本情形有常数近似保证。
6. 原先 T1 的推导步骤补充"边界与有限样本"说明；可证伪总表同步更新 T3、T7 行。

---

## 4. 可实践性评估与改进

**本轮改进**
- 注册表可 `save/load` JSON 并 `verify_integrity()`；真实部署可以"先持久化、重启后重新绑定 handler"。
- 内核时间单位统一（秒 vs 天），`admit_skill` 在准入时也拒绝已过期工件，`advance` 禁止负时间。
- 门/审计的非法输入显式报错或拒绝，而不是静默算出一个数。
- 演示校准改为留出集，避免把样本内拟合当作泛化效果。
- 实验编号与文档一致，便于读者按命题号追代码。

**仍然存在的实践短板（未在本轮解决，如实列出）**

| 短板 | 影响 | 建议 / 路线图 |
|---|---|---|
| 没有任何真实模型 / 传感器适配器 | 只能作为参考内核，不能直接跑真实智能体 | 阶段 1：ONNX / llama.cpp 适配器 + 真实感知数据集 |
| 签名是 `sha256-placeholder`，非密码学签名 | 能防误改，不能防恶意重签；账本无外部锚点 | 离线 Ed25519 + 公钥固定 + 账本头哈希定期外锚 |
| 无并发/实时线程；EDF 是仿真而非调度器实现 | 无法直接用于真机 1 kHz 安全环 | S0 需独立实时进程/中断上下文；Python 参考实现只做语义验证 |
| 130 W 算力预算表是示意 | 不能作为硬件选型依据 | 阶段 1 用实际 profile 校准 |
| 门控功效受样本数影响（功效 0.832 @ 80 hidden / 90 shadow） | 小提升技能会被漏掉；候选流中零提升候选仍会以 ~0.1% 累积误批（200 候选约 0.27 个） | 引入功效分析报告（每候选输出"当前样本量能检出最小提升"）；账本 + TTL + 回滚作为第二道防线 |
| 单文件清单/无版本迁移 | 持久化格式变更需手工迁移 | 注册表/账本 JSON 加 `schema_version` 字段 |

---

## 5. 创新性检查（与"是不是只是拼装"的自问）

**有区分度的部分**
1. **把"离线自进化能否成立"变成关于验证器精确率的阈值命题**，并修正了早期方案的误收率公式；\(q^*_k=b^k/(a^k+b^k)\) 简单、可测、可被真实实验证伪。
2. **注册门作为统计可控的供应链准入**：四条件同时成立 + 精确配对 McNemar + 两比例 z + 确定性安全零违例；并给出 \(\alpha^2\) 级误批准率与其功效代价的实测。
3. **"零回退"条件化**：把"旧任务不退化"从诉求变成可证明的投影条件，并显式量化可塑容量代价（本实验里 69.4% 的朴素增量方向被保护掉）。
4. **端到端可离线复现**：纯标准库内核 + 固定种子的命题→实验→JSON→图→CI 复现检查；所有"未验证"集中列在报告里，而不是藏起来。

**不够新颖或需要诚实的地方**
- 单个组件都不是首创候选：McNemar/z 检验/共形预测/EDF/世界模型集成/delta 规则记忆是经典工具；分层智能体、技能库、gate 思想在近期系统里都有相近工作（文献未逐条核对，`docs/related-work.md` 已声明）。
- 目前**没有真实模型/真机实证**，因此"创新性"主要停留在"机制清晰 + 可验证的工程蓝图 + 合成数据证据"，不足以支撑顶刊级"单点硬命题 + 真机/真模型现象"的要求。
- 下一步最能把创新性从"组合"变成"发现"的是路线图阶段 2：在 1–3B 开源模型上扫出 \(q_0\)–\(k\) 相图，并实测相关验证器的联合 \((a_{\text{joint}},b_{\text{joint}})\) 偏离独立公式的程度。

---

## 6. 遗留风险（按优先级）

| 风险 | 级别 | 说明 | 缓解 |
|---|---|---|---|
| 真实模型/真机验证缺失 | 高 | 所有命题只在合成数据与线性模型上验证 | 阶段 1–2 的适配器与真实相变实验；在此之前文档不宣称真实效果 |
| 验证器相关性 | 高（理论） | 真实 LLM/VLM judge 错误相关，\(a^k,b^k\) 只是上界，真实阈值更高 | §11 联合接受率修正式；阶段 2 实测 \(k_{\text{eff}}\) |
| 占位签名与无外部锚点 | 中（安全） | 恶意方可以重签并重写整条哈希链 | Ed25519 + 公钥固定 + 账本头外锚 |
| 安全用例不完备 | 中 | `zero_safety` 只对写出来的用例零容忍，"未写到的危险"挡不住 | 安全用例红队流程与不变量检查器（阶段 2 起） |
| 门控功效不足 / 流式多重检验 | 中 | 小提升可能被漏；每个零提升候选仍有 ~0.1% 误批，200 个候选期望 ~0.27 个误批 | 功效报告、账本审计、TTL、影子期与回滚 |
| 非线性正交合并未知 | 中 | 定理仅线性头；LoRA/Transformer 用激活子空间近似是否保持低回退未知 | 阶段 2 的 LoRA 实验 |
| 合成数据过于友好 | 中 | 事件异常幅度 24–80 倍噪声、任务均为线性可分 | 真实传感器/真实任务基准 |
| 单机、无并发 | 低–中（工程） | 参考实现是单线程、无持久事务 | 生产化留给适配层；核心语义已被单测锁定 |

---

## 7. 本轮变更文件与复现验证

**修改**：`cogos/verifier.py`、`cogos/gate.py`、`cogos/exchange.py`、`cogos/skill.py`、`cogos/memory.py`、`cogos/kernel.py`、`cogos/curriculum.py`、`cogos/demo.py`；`experiments/exp_curriculum.py`、`experiments/exp_three_speed.py`、`experiments/run_all.py`、`experiments/exp_registration_gate.py`、`experiments/exp_router.py`、`experiments/exp_event_compression.py`、`experiments/exp_workspace_sched.py`（仅文档字符串编号）；`docs/propositions.md`、`docs/feasibility-report.md`、`README.md` 等。
**新增**：`experiments/exp_gate_calibration.py`、`docs/audit-report.md`、`CHANGELOG.md`；`tests/` 新增 10 个用例。

**验证命令与结果**（本轮实际运行）
```bash
python3 -m pytest                 # 63 passed
python3 -m cogos.demo             # 全流程跑通；留出校准 ECE 0.231 -> 0.058
python3 experiments/run_all.py    # 8 个实验全部 ok；summary.json 更新
python3 experiments/check_reproducible.py --baseline <旧结果> --current results
# 仅 summary.json 的 2 处（新增实验条目、T7 标题更新）与 curriculum.json 的预期新增字段不同；
# 其余 7 个旧实验 JSON 在 1e-6 容差内逐位可复现。
```