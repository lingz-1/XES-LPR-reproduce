# XES 统一学习路径推荐实验

当前训练与验证统一使用 [单窗口、逐题交互、固定预算协议](docs/STANDARD_LPR.md)。入口为 `python -m scripts.run_standard`。数据量与筛选统计见 `python -m scripts.standard_coverage`。下方为旧实验记录。

## 历史配置 qDKT v2

[能力导向推荐、目标置换检验与研究总结](experiments/target_specificity/README.md)

主模拟器及评价器已切换为冻结 qDKT Epoch 5。当前执行入口见 [QDKT_PROTOCOL.md](docs/QDKT_PROTOCOL.md)。以下原有 DIMKT v1 说明作为历史记录保留。

# XES-LPR-reproduce

统一 XES3G5M 学习路径推荐实验与相关工作适配复现。

当前阶段：P3 环境验收通过（用户本地报告），P4 Random / Greedy KT 验证代码已实现，待本地运行。详见 [实验标准 v1.1](docs/EXPERIMENT_PROTOCOL.md)。其中已继承的 KT 标准与新增设计决策明确区分；正式运行前须通过任务覆盖审计和本地资源哈希锁定。

- XES-KT：冻结 KT 模型、数据划分及可靠性验证。
- processed：共享题目、KC、诊断映射、难度、图谱。
- 本仓库：任务集合、环境、基线及适配复现、评价。
- 不提交原始学生历史、私有训练数据、权重或逐学生实验记录。

任务审计：`python -u scripts/audit_tasks.py --kt-root ../kt-experiment --device cuda`。新结果保存在 `artifacts/tasks/v1_window/`，旧学生级结果保留于 `artifacts/tasks/v1/`。完整窗口不同KC数量至少20，学生级划分保持不变，Official Test 不读取。

环境验收见 [ENVIRONMENT.md](docs/ENVIRONMENT.md)，基础策略运行见 [BASELINES.md](docs/BASELINES.md)。
