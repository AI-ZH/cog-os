# 贡献指南

感谢愿意一起把 CogOS 做得更扎实。这个项目的第一原则是**可证伪、可复现**，所以对贡献的期待也围绕这两点。

## 可以贡献什么

- **真实模型/真机实验**（最高价值，对应路线图阶段 1–2）：把 T1 相变实验搬到 1–3B 开源模型与本地可判分任务上，或把 T5 搬到 LoRA 上。
- **验证器相关性修正**：实测多个 judge 的错误相关性，给出 \(a^k,b^k\) 的有效样本量修正。
- **新的本体编译器**：给 `cogos/ir.py` 加一套真实机器人或桌面自动化原语，并给出 IR 示例。
- **缺陷与文档修正**：任何与 `results/*.json` 不一致的数字、任何可被反例推翻的论断，都欢迎开 Issue。

## 开发约定

1. 核心包 `cogos/`（除 `memory.py`、`dream.py` 外）**不得引入第三方依赖**。
2. 新增机制必须有：(a) 单元测试；(b) 若对应某条命题，需有可复现实验写入 `experiments/` 并在 `results/` 落盘；(c) 同步更新 `docs/feasibility-report.md` 与 `docs/propositions.md`。
3. 实验必须固定随机种子、只依赖 CPU、单脚本运行时间控制在可接受范围（秒到几十秒）。
4. 提交前运行：

```bash
python3 -m pytest
python3 -m cogos.demo
cp -r results /tmp/baseline_results
python3 experiments/run_all.py
python3 experiments/check_reproducible.py --baseline /tmp/baseline_results --current results
```

5. 文档中的每个数字都应能追溯到 `results/*.json` 或单元测试；"未验证"的内容请明确写进"诚实边界"而不是省略。

## 提交信息

建议格式：`feat(gate): ...` / `fix(router): ...` / `exp(phase): ...` / `docs: ...`，正文说明动机与验证方式。

## 新增学习机制前的六个问题

任何会自动改变系统行为的模块，PR 描述里请先回答（详见 [`docs/design-philosophy.md`](docs/design-philosophy.md) §9）：

1. 验证器是什么？\((a,b)\) 怎么测？
2. 准入条件是什么？误批准上界与功效各是多少？
3. 旧任务怎么保护？回退怎么测？
4. 失败怎么回滚？账本记哪些事件？
5. 资源预算多少？会不会阻塞 S0/S1 的截止期？
6. 对应哪一级自主性（L0–L4）？谁批准？

## 行为准则

对事不对人；对结论保持怀疑，对证据保持尊重；不夸大未验证的结论。