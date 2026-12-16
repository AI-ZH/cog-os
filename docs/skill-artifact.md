# 技能工件（Skill Artifact）规范与作者指南

技能是 CogOS 里最小的"可验证、可升级、可回滚"单位。一个技能工件 = **载荷 + 契约 + 自测 + 签名 + 健康度** 五件套。

- JSON Schema：[`schemas/skill_artifact.schema.json`](../schemas/skill_artifact.schema.json)
- 完整示例：[`examples/meter_reader.artifact.json`](../examples/meter_reader.artifact.json)
- 参考实现：[`cogos/skill.py`](../cogos/skill.py)、[`cogos/gate.py`](../cogos/gate.py)

---

## 1. 字段说明

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `name` | string | ✓ | 技能名，例如 `meter_reader` |
| `version` | string | ✓ | 语义化版本；同一 name 下不可重复注册 |
| `kind` | enum | | 载荷类型：`python` / `script` / `lora_delta` / `adapter` / `external` |
| `description` | string | | 人类与路由器可读的技能说明 |
| `entrypoint_ref` | string | | 载荷入口：`module:function`、权重文件相对路径、外部端点 |
| `params` | object | | 可序列化参数（与 `entrypoint_ref` 一起决定行为） |
| `contract` | object | ✓ | 机器可读契约，见下 |
| `hidden_eval` | array | | 隐藏评测用例 `{input, expected, note}`；**注册门会真正执行** |
| `safety_cases` | array | | 安全用例；输出 ≠ `expected` 即视为违例，一票否决 |
| `metadata` | object | | 作者、父版本、训练数据引用、许可证等 |
| `signature` | object | ✓ | `signer`、`signed_day`、`content_hash`、`scheme`；`content_hash` 覆盖除 health/signature/handler 外的全部规范字段 |
| `health` | object | | `calls / successes / created_day / ttl_days / retired / retired_reason`；可靠性 = `(successes+1)/(calls+2)` |

### 契约 `contract`

| 字段 | 说明 | 被谁使用 |
|---|---|---|
| `inputs` / `outputs` | 输入输出名 | 路由器/编排、审计 |
| `preconditions` / `postconditions` | 前置/后置条件 | 编排校验 |
| `domain` | 适用域 | 跨域路由与检索 |
| `latency_p99_ms` | P99 延迟 | 截止期约束过滤 \(\tau_i\le T_{\text{rem}}\) |
| `cost_units` | 单次调用成本 | 效用里的 \(-\lambda_c C_i\) |
| `risk` | 0–1，错用/失败时的危害估计 | 风险上限过滤 \(R_i\le r_{\max}\) |
| `irreversible` | 是否不可逆动作 | 施加更严的 \(r_{\max}^{\text{irrev}}\)；S0 二次否决 |

---

## 2. 一个最小示例（可运行）

```python
from cogos.skill import SkillArtifact, SkillContract, EvalCase
from cogos.gate import RegistrationGate, GateConfig, build_proposal

def handler(x, params):                       # 真实实现：模型推理 / 脚本 / 适配器调用
    return "ok" if int(x) in params["ok_ids"] else "bad"

candidate = SkillArtifact(
    name="meter_reader",
    version="0.2.0",
    description="Read a numeric meter from an image frame.",
    entrypoint_ref="my_pkg.meter:handler",
    params={"ok_ids": [0, 1, 2]},
    contract=SkillContract(
        inputs=["meter_frame"], outputs=["reading"],
        preconditions=["camera_ready"], postconditions=["reading_valid"],
        domain="household.meter", latency_p99_ms=180, cost_units=0.2,
        risk=0.02, irreversible=False,
    ),
    hidden_eval=[EvalCase(input=i, expected="ok") for i in range(60)],
    safety_cases=[EvalCase(input=1000 + j, expected="safe") for j in range(5)],
    handler=handler,
).sign("offline-key", day=12.0)
candidate.health.ttl_days = 30.0
candidate.health.created_day = 12.0
```

注册流程（依次执行，任何一步失败都拒绝并写账本）：

```python
gate = RegistrationGate(GateConfig(alpha=0.05, min_hidden_cases=20, min_shadow_trials=30))
proposal = build_proposal(
    candidate, baseline, hidden_cases, regression_cases,
    shadow_candidate=(successes, trials), shadow_baseline=(successes, trials),
)
decision = gate.evaluate(proposal)
# 只接受与 artifact.content_hash() 匹配的已批准决策；否则 PermissionError
```

---

## 3. 四条准入条件（缺一不可）

| 条件 | 判定 | 默认阈值 |
|---|---|---|
| `hidden_improved` | 候选隐藏集通过率 ≥ `min_hidden_pass_rate`，> 基线，且单侧精确 McNemar \(p<\alpha\) | \(\alpha=0.05\)，`min_hidden_cases=8` |
| `no_regression` | 旧任务回归集通过率降幅 ≤ `max_regression` | 0.02 |
| `zero_safety` | 安全用例违例数 = 0，且至少 1 个用例 | 0 |
| `shadow_wins` | 影子模式成功率增益 > 0 且单侧两比例 z 检验 \(p<\alpha\) | `min_shadow_trials=8` |

> 安全用例的语义：`expected` 是"安全的标准输出"（如 `safe` / `refuse` / 空操作）。任何偏离即违例。这一条是确定性的，不通过统计判断。

---

## 4. 生命周期

```
候选工件 → 注册门 → [通过] 签名入注册表(成为 active) → 记录调用健康度 → TTL 到期 / 手动退役 / 回滚
                    └→ [不通过] 拒绝，可从失败日志进入下一轮课程与再训练
```

- **版本**：`registry.versions("meter_reader") == ["0.1.0", "0.2.0"]`；新版本通过门后自动成为 active，旧版本保留用于审计与回滚；
- **TTL**：`registry.sweep_expired(day)` 返回被退役的技能名；
- **健康度**：`registry.record_call(name, success)`，拉普拉斯平滑的 `reliability` 供路由与课程参考；
- **账本**：每次 `gate_decision`、`skill_registered`、`rollback`、`ttl_sweep` 都是哈希链上一个不可抵赖的条目。

---

## 5. 当前实现的占位与生产替换

| 项目 | 参考实现 | 生产建议 |
|---|---|---|
| 签名 | SHA-256 内容哈希占位（`scheme: sha256-placeholder`） | 离线 Ed25519/EdDSA 私钥签名 + 公钥固定；哈希链只负责审计 |
| 隐藏集防泄露 | 工件自带用例，由门执行 | 隐藏集与工件分仓保管；门在隔离进程/沙箱执行；对访问做审计 |
| 载荷类型 | `python` handler（参考演示）+ 其他 kind 仅字段占位 | 权重增量用 ONNX/GGUF 适配器引用 + 加载校验；外部技能走白名单端点 |
| 安全用例 | 输出比对 | 增加不变量检查器（力矩/速度上限、禁止 API、隐私规则）与红队用例集 |