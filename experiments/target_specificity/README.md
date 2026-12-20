# 能力导向学习路径推荐与 qDKT 目标置换检验

## 研究问题与阶段结论

研究希望验证，在相同练习预算下，引入跨知识情境的认知任务信息能否改善目标学习表现。双侧图谱以题目连接 KC 和认知任务，允许多个核心标签，也允许无明确核心，不假设能力先修关系。题目提出的认知要求和学生的能力状态分开处理。已有正误记录不足以直接判定学生使用的策略。

1. [数据审查](feasibility_full/README.md)覆盖 7,652 题。11 个时序支持较好的方向共涉及 270 题，补标 245 题后，164 题有核心，76 题无明确核心，5 题待核。限定这 11 个方向后只有 1 个冻结验证窗口满足成对选题条件，无法独立判断效果。
2. [20 步末段替换](feasibility_full/effect11/README.md)沿用冻结 KC-PPO，最后 1 至 3 步比较跨 KC 匹配题和同来源对照题，无证据则回退。全 685 窗口中，阈值反馈 EP 从 0.3769 上升至旧 700 题匹配的 0.4202，扩至 945 题后为 0.3735。概率反馈依次为 0.0186、0.0478、−0.0014。扩标改变了候选组成，不能将差异单独归因于标注质量。此处与[重新训练的 PPO 对比](ppo20_qdkt_v2/README.md)分开解释。
3. [目标置换](feasibility_full/effect11/swap_report.md)固定路径与模拟反馈，用跨模块目标重新评分。严格匹配的 625 窗口中，兼顾诊断题数后，阈值反馈 KC 路径原目标 EP 为 0.3985，替代目标为 0.3442。旧版能力推荐对两组的额外优势分别为 0.0445 和 0.0523。概率反馈下分别为 0.0296 和 0.0216。两种反馈下，额外优势在原目标与替代目标之间的差值区间都包含零。诊断题数仍有差异，跨模块也无法保证完全无关。

当前证据不能证明能力特异性收益或真实学习迁移。EP 对目标集合、阈值和诊断资源敏感。公共变化是可能解释之一，尚未确定唯一机制。验证集已参与筛选，所有比较均属探索性分析。

## 后续设计，尚未实现

**能力标签只参与推荐决策。** KT 可靠性评估、风险约束和最终评价保持独立。不能用同一能力定义奖励跨 KC 更新，再据此证明能力推荐有优势。

- A 用真实历史检查状态与练习的证据支持度。
- B 用独立留出作答校准更新幅度、全局变化、模型分歧与后续预测误差的关系。不能将所有跨 KC 更新直接视作错误。
- C 仅在风险评分经验证后，考虑多步风险预算与约束策略。
- 对照采用 KC 与 KC 加能力分别开关可靠性约束，另设随机标签对照。主要判断同预算下的推荐效果，辅以独立目标置换、跨模拟器和真实留出表现。可靠性改善和能力增量价值分别报告。

## 复现范围

本目录保存源码快照与[推荐汇总](results/summary.csv)、[连续增益对照](results/specificity.csv)、[置换汇总](results/swap_summary.csv)。未包含学生级日志、题库原文、权重或模型缓存。需要原 XES3G5M 工作区布局，项目目录名为 XES-LPR-reproduce，旁边有 kt-experiment、processed 与 data。需要原 700 题 annotations.csv、旧批次标注、KC 树、题目元数据和训练难度表、冻结 qDKT 与任务资源、PPO 权重和 catalog.csv。额外依赖 NumPy、PyTorch、pandas 和 SciPy，题图检查另需 Playwright 与 Edge。仅克隆仓库无法重现数值。

在仓库根目录执行以下检查。加 --install 只补齐缺失的脚本和标注决策，遇到内容不同的文件会中止。

```powershell
& 'D:\anaconda\envs\cc-python\python.exe' -B experiments/target_specificity/prepare.py
```

安装后在 XES3G5M 工作区使用原运行目录，避免从本快照直接执行依赖相对层级的脚本。运行实验会更新本地同名结果。

1. 已具备 PPO 权重和目录表时可跳过训练。否则参阅 PPO 说明，从 XES-LPR-reproduce/artifacts/ppo20_qdkt_v2 依次运行训练和评估。
2. 在 processed/data/graph/ability_graph_v3_semantic/feasibility_full 运行 audit.py。
3. 在其 effect11 子目录依次运行 select_items.py、annotate.py、prefix.py、evaluate_effect.py、summary.py、specificity.py、swap.py、swap_report.py、swap_crossings.py。已有固定决策，不调用自动标注。
4. 核对 results 中的汇总表。脚本会检查原基线 EP 与逐路径回放一致性，置信区间仅覆盖给定配置下的学生抽样变异。
