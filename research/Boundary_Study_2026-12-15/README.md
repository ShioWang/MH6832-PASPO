# PASPO 边界调整与动作选择对比

本包包括三页报告（PDF 和可编辑 Word）、逐路径数据、模型动作、求解失败记录、重算脚本和可供队友使用的评估入口。沿用已有模型，不涉及重新训练。解压无需运行代码即可查看结果。

## 数据说明

- boundary_summary.csv 和 boundary_per_seed.csv 是本机同条件比较。sample 为 original 时使用队友的原路径，为 fresh 时使用新的 200 条独立模拟路径。rule 为 original_mode 时用原始确定性众数，guard_mode 时仅把非固定 Beta 分布众数限制在单位区间 [0.0001,0.9999]，随后映射至各自可行区间。无论市场样本如何，使用的边界参数都相同。
- boundary_episodes.csv 覆盖 3,200 个回合。paired_changes.csv 是同模型、同路径的调整后减调整前。cross_platform.csv 列出原路径上 Windows 或 Mac 的原始动作曾违规的回合。两台设备各自的误差与求解器行为可以不同。
- raw 和 raw_fresh 中每个 npz 文件对应一个模型和波动率。actions 的四维依次为规则、路径、决策步、资产。规则 0 代表原始，1 代表调整。failed 记录每次决策中线性规划失败的调用次数。每行约束残差定义为 Ax−b，超过 0.001 才视作越界。另检查权重非负与权重和。计算耗时是各回合加总，多个进程同时运行，非整项任务墙钟时间。
- action_rules_summary.csv 是队友原版 Windows 记录中三种模型的动作对比。action_rules_per_seed.csv 按种子分列，sample_minus_deterministic.csv 是采样减确定性。verified_pairs.csv 是原始 PASPO 减 OptLayer 的配对结果。采样数据沿用原有 3 次重复，不把重复计作新增行情。
- 新路径使用相同的双状态 HMM 和独立种子 20261215。没有交易费。原始 200 条模拟路径包含早期试算用的 9 个异常回合，另 200 条未参与选择边界参数。两批均为同一组已训练模型，不能替代新增训练种子。

## 队友复查

在队友的 mh6832-paspo 环境中，从本包所在文件夹运行。Groupwork_Code 指向已解压且包含 training_logs、src 和 tools 的原始代码目录，可替换成绝对路径。保持串行模式。输出目录须为新目录。

```text
python team_replay.py ../Groupwork_Code original --out win_original
python team_replay.py ../Groupwork_Code guard --out win_guard
python team_replay.py ../Groupwork_Code original --paths paths_20261215.npz --out win_fresh_original
python team_replay.py ../Groupwork_Code guard --paths paths_20261215.npz --out win_fresh_guard
```

team_replay.py 在当前进程内调用队友原有的 evaluate_stress.py，固定只运行 PASPO 两个种子的确定性动作。不会修改安装环境或源文件。此入口供 Windows 复查，尚未在 Windows 上运行。原始结果与新的 Windows 复跑结果应分别存放。重新汇总时按 vol_scale 和 train_seed 拆分，分别比较 steps_violating 之和与 max_violation 的最大值。不要用各模型最大值的均值替代全局最大值。

## 本机复现

本机用 Projects/paspo/.venv 里的 Python，在本目录运行以下命令。依赖相邻的 Matched_Evaluation_2026-12-13/evaluate.py、Teammate_Code_2026-12-15/Groupwork_Code、Teammate_Code_2026-12-15/review 以及本机 Projects/paspo 中已有的作者代码与环境。包内不重复存放训练模型。重跑会重新写入本目录对应结果，建议使用副本。

```text
python fresh_paths.py
python run_boundary.py
python run_boundary.py --fresh
python analyze.py
python check.py
```

本机用四个独立进程处理种子和市场情景，每个进程逐路径、逐决策运行两种规则。策略参数与观测标准化统计保持不变。关闭 LP 缓存以便逐次记录求解失败。check.py 将原始动作放回金融环境，逐回合复核统计。
