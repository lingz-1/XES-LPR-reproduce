# XES 逐题学习路径推荐实验规范

版本 `xes-window-closed-loop-v1` 使用已有 `xes-lpr-v2-qdkt-window` 资源锁和任务表。所有方法共享任务、资源、模拟器、反馈机制、预算和评价代码。新算法只决定下一道题。历史结果仍保留在原目录，不能跨协议直接排序。

## 数据单位与任务构建

一条作答是一个题目、相关 KC 和一个二值答案。一个任务来自一名学生的一条官方非重叠历史窗口。按源文件顺序去掉填充，保持重复作答和多标签，不把不同窗口拼接，也不因推荐方法或随机种子重复计算样本量。同一学生只属于一个数据划分。

| 学生划分 | 学生数 | 作答交互 | 官方窗口 | 可评 Ep 的窗口 | 有效学生 |
|---|---:|---:|---:|---:|---:|
| KT 训练 | 8,672 | 2,661,445 | 18,561 | — | — |
| KT 验证 | 1,445 | 446,228 | 3,106 | — | — |
| LPR 训练 | 2,891 | 888,945 | 6,184 | 1,381 | 1,155 |
| LPR 验证 | 1,445 | 449,756 | 3,114 | 685 | 576 |
| 官方测试 | 3,613 | 1,102,810 | 封存 | — | — |

作答合计 5,549,184 条，学生合计 18,066 人。测试计数来自现有 coverage.json，开发入口不加载测试轨迹。训练与验证不复用 KT 学生。LPR 窗口按以下固定顺序处理。

1. 沿用原任务表，窗口内至少有 20 个不同 KC。这个条件只用于离线建任务。训练与验证分别排除 692 和 342 个窗口。
2. 对去填充长度 n，前缀为 [0, ⌊0.6n⌋)，隐藏段为 [⌊0.6n⌋, ⌊0.8n⌋)，目标段为 [⌊0.8n⌋, n)。例如 200 次作答使用前 120 次初始化，隐藏第 121 至 160 次，从第 161 至 200 次提取目标。
3. 目标集合 G 包含目标段关联的所有去重 KC，要求有诊断题和练习资源。重复出现只计一次，目标可能在前缀中出现。记录不支持的链接，验证集有 1 个。策略不接收中后段题号、真实答案、难度统计或未来练习次序。
4. 冻结 qDKT epoch 5 只读入前缀。每个 KC 的掌握概率代理是固定诊断题池中各题预测正确概率的算术平均。大于等于 0.5 算达标。初始已全部达标的窗口在任务清单中保留，在 Ep 评测中排除，训练 4,111 条，验证 2,087 条。部分达标窗口保留全部支持目标，已掌握目标也可能丢失。
5. 以完整验证集为例，685 条有效窗口包含 116,603 次真实交互，其中 69,874 次用于初始化，23,322 次隐藏，23,407 次只贡献目标标签。其余窗口没有被删除。有效队列由冻结模型决定，结论只适用于该队列。

## 交互与评价

- 每步只能返回一个字符串题号。共享 7,545 道支持题、865 个 KC 和 861 个可诊断 KC。允许重复练习，统计重复率。练习与诊断池可能重叠。若做练测隔离，必须建立独立协议和配对队列。
- 分别运行固定 10 步与 20 步。第 t 步只根据截至 t−1 的状态选题。主协议用作答前概率进行 Bernoulli 采样。阈值反馈仅用于敏感性对照。按任务 ID 与种子生成反馈随机流，同一窗口、同一种子、同一步共享随机数。不同题目的作答概率可以不同。
- 每次只用本次模拟题号和模拟答案更新状态，诊断不写入历史。提前全部掌握只记录首次达标步数，仍走完预算。允许后续回落。超预算、非法题号、遗漏或重复轨迹均报错。
- 令 M_t 为目标达标数，N 为目标总数。主指标 Ep@B = (M_B − M_0)/(N − M_0)，保留负值。最终达标率为 M_B/N。初始 4/8、结束 7/8 时两者分别为 0.75 和 0.875。初始全掌握时 Ep 无定义。
- 环境即时奖励为所有目标 KC 的平均掌握概率变化，不直接用作最终 Ep。辅助报告连续增益、初始未掌握目标增益、新增与丢失达标数、终点全部达标率、模拟正确率、重复率。分层报告初始缺口为 1、2–4、5+ 的结果。
- 主结果先对每个窗口的 42、43、44 三个评估种子平均，再对窗口平均。报告学生宏平均和按学生聚类的 1,000 次 bootstrap 95% 区间。两策略差异按同窗口、同种子配对，方向见报告中的 A - B。区间不包含重新训练模型的变异。训练种子需要另行记录。
- qDKT 同时提供模拟反馈与评分，结果只能说明模拟环境中的目标表现。Greedy 能穷举反事实查询，继续放在旧的独立诊断入口。

## 对照来源与本项目选择

| 仓库代码 | 借鉴内容与差异 |
|---|---|
| [UNO-LPR 数据加载](https://github.com/PengLinzhi/UNO-LPR/blob/master/Envs/StudentDataload.py) 和 [交互环境](https://github.com/PengLinzhi/UNO-LPR/blob/master/Envs/Env_junyiDKT.py) | 借鉴近期学习任务的 60/20/20 切分与初始满分排除。原实现可抽样目标并用严格大于 0.5，本项目保留全部支持目标且等于 0.5 也计入。 |
| [UNO-LPR 主循环](https://github.com/PengLinzhi/UNO-LPR/blob/master/trainLPR.py) 和 [EduSim KSS](https://github.com/bigdata-ustc/EduSim/blob/master/EduSim/Envs/KSS/Env.py) | 借鉴逐步交互、目标前后测及归一化收益。本项目固定预算，不因达标提前结束。 |
| [KnowLP 主循环](https://github.com/chanllon/KnowLP/blob/main/KnowLP/DLELP.py) | 参考其 20 步上限及知识与习题分层决策。保留多目标，不强制最后推荐目标题。 |

## 在仓库根目录运行

使用已有 KnowLP 环境和相邻 kt-experiment、processed 数据。已有资源锁时跳过任务生成。新环境在缺少任务表时运行以下命令一次，旧任务目录不应覆盖。

```powershell
python -u scripts/audit_qdkt_tasks.py --kt-root ../kt-experiment --device cuda
```

每个实验使用新的输出目录。以下为可复跑示例。

```powershell
python -m scripts.standard_coverage
python -m unittest discover -s tests
python -u scripts/check_qdkt_environment.py --kt-root ../kt-experiment --device cuda --cases 8
python -m scripts.run_standard --limit 3 --seeds 42 --out artifacts/standard/example_smoke
python -m scripts.run_standard --device cpu --out artifacts/standard/example_valid
python -m scripts.check_standard artifacts/standard/example_valid
python -m scripts.run_standard --device cpu --feedback threshold --seeds 42 --out artifacts/standard/example_threshold
```

默认验证。使用 `--split lpr_train` 可在训练窗口做交互。限定窗口的结果标为 smoke。命令行基线只执行评估，不在验证集更新参数。正式测试仍封存。

- coverage.json 汇总每个划分的学生、交互、窗口、前缀、隐藏段、目标段和排除原因。
- config.json 和 cohort.json 保存协议、资源指纹、代码指纹与任务序列。
- episodes_10.jsonl 和 episodes_20.jsonl 每行保存一个方法、窗口、种子的轨迹，含初末 KC 状态及逐步选题、反馈、奖励和 Ep。
- report.json 在指定预算全部完成后生成，包含各方法统计及配对差异。没有 complete=true 的运行不能作为完整结果。
- check_standard 校验来源、轨迹哈希、覆盖、评分恒等式、反馈随机流和聚合 Ep，并生成 verified_by_gap.json。它不重新运行网络。

## 接入新策略

初始基线包括全题库均匀随机 random、所有目标题池去重后均匀随机 target_random，以及每步选择当前最低掌握目标再随机选题 weakest。三者均可重复选题。

实现可导入的 `module:factory`。每个窗口和种子实例化一次，构造参数为 resources、seed、task_id。resources 只含 questions 和 by_kc。select(obs) 读取 targets、history_questions、history_responses、kc_state、kc_mask、remaining_budget、task_id，返回一个字符串题号。可选 observe(reward, done, info) 只在执行动作后收到反馈。模型权重需事先在训练集拟合并冻结，记录权重与额外资源版本。不要通过 task_id 反查未来。

```powershell
python -m scripts.run_standard --policies random target_random src.benchmark:Weakest --out artifacts/standard/example_plugin
```

PPO 训练可直接使用 scripts.qdkt_adapter.load_adapter、src.environment.task_loader.load_tasks 和 src.environment.lpr_env.LPREnv。先加载适配器，再仅传入 lpr_train 任务，按 reset、step、evaluate 交互。将冻结策略通过上述接口接入同一验证入口。Agent 需要自行将任务选择转换为单题动作，构图失败的回退也应明确记录。禁止静默跳过失败窗口。

训练侧最小示例沿用相同的状态、奖励和终止语义。实际优化器只使用训练窗口，验证时禁止跨窗口更新学习者状态或网络参数。

```python
from scripts.qdkt_adapter import load_adapter
from src.environment.task_loader import load_tasks
from src.environment.lpr_env import LPREnv
from src.benchmark import Resources, Weakest

root, directory = "../kt-experiment", "artifacts/tasks/v2_qdkt_window"
kt, _ = load_adapter(root, directory, device="cpu")
tasks = load_tasks(root, directory, "lpr_train")
env = LPREnv(kt, tasks, feedback="bernoulli")
task = tasks[0]
policy = Weakest(Resources.from_adapter(kt), 42, task.task_id)
obs = env.reset(task.task_id, budget=10, feedback_seed=42)
for step in range(10):
    action = policy.select(obs)
    next_obs, reward, terminated, truncated, info = env.step(action)
    # 在这里收集 (obs, action, reward, next_obs, terminated, truncated)。
    obs = next_obs
    if terminated or truncated:
        break
print(env.evaluate()["ep"])
```
