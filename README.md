# MH6832 · PASPO 投资组合实验

**English report** · [PDF](reports/report_en.pdf) · [Editable Word document](reports/report_en.docx)

**中文报告** · [PDF](reports/report.pdf)　·　[可编辑 Word](reports/report.docx)　·　[Excel 图表与数据](reports/charts.xlsx)　·　[下载区](https://github.com/ShioWang/MH6832-PASPO/releases/tag/v1.0.0)

## Abstract

**When volatility rises, does PASPO earn more by adjusting its portfolio targets each period than by keeping them fixed?**

[Winkel et al.](https://github.com/niklasdbs/paspo) introduced PASPO to allocate capital one asset at a time. Each choice leaves a feasible allocation for the remaining assets. We replicated part of the portfolio study and compared PASPO with OptLayer PPO and Lagrangian PPO. In a stress test on 200 simulated market paths, sampled PASPO actions never breached the five linear limits. Yet when we increased volatility by 50%, the average cumulative return in the worst 5% of episodes fell from **−15.12% to −27.49%**.

To isolate the value of active decisions, we compared deterministic PASPO with a strategy that rebalanced to the model’s own average weights, estimated on earlier paths. We then tested a 50/50 blend on 400 fresh paths. Under high volatility with zero trading fees, the blend cut one-way turnover from **41.41% to 19.93%** and raised mean return by **1.39 percentage points** relative to fully dynamic PASPO. It trailed fixed weights by 0.38 points, with a 95% interval that included zero.

The limits controlled portfolio weights but left investors exposed to market losses. With only two training seeds, we found no clear advantage to changing target weights each period under stress.

## 中文摘要

**仓位都合规，遇到高波动时，每期跟着模型调仓，能比维持它自己的平均配置赚得更多吗？**

原论文提出的 PASPO 逐项分配资金，每次选择都给剩余资产留出满足限制的空间。我们部分复现了论文的投资组合实验，并与 OptLayer PPO、Lagrangian PPO 比较。在 200 条模拟市场路径上，PASPO 随机采样的动作均满足五条线性限制。但当波动率升至原来的 1.5 倍时，最差 5% 回合的平均累计收益从 **−15.12% 降至 −27.49%**。即使每次买入都合规，持有的资产仍可能一起下跌。

为了看清动态调仓的贡献，我们用模型在先前行情中的平均持仓作为固定目标，每期调回这一比例，再与模型当期的确定性决策比较。随后，我们在 400 条新路径上测试了两者各占一半的方案。高波动、零交易费下，融合策略将单边换手率从 **41.41% 降至 19.93%**，平均累计收益比纯动态高 **1.39 个百分点**，比固定比例低 0.38 个百分点，后一个差值的 95% 区间包含零。

在这两个训练种子下，我们没有看到足够证据表明，高波动时每期根据行情调整目标权重，能比维持模型自己的平均配置带来更高收益。

## 汇报主线

原论文用线性规划确定每一步的可行范围，并用去偏初始化缓解资产顺序引起的探索偏差。汇报时可以先用三项资产举例，再用下面四个问题串起结果。

| 要回答的问题 | 建议展示的证据 | 报告页码 |
| --- | --- | --- |
| PASPO 如何遵守持仓限制？ | 逐项求可行范围。统一复评时，PASPO 和 OptLayer 各有 0 / 5,200 步越界，Lagrangian 有 92 / 5,200 步。[统一复评](research/Matched_Evaluation_2026-12-13/results/matched_summary.csv) | 2 |
| 合规能防止大额亏损吗？ | 同时展示均值和最差 5%。波动升高后，PASPO 平均收益略升，尾部亏损却加深。[压力测试](research/Teammate_Code_2026-12-15/review/verified_data.csv) | 3 |
| 模型逐期调整仓位有何价值？ | 用模型自己的平均持仓做对照。在另一批 200 条高波动路径上，动态组平均收益低 1.99 个百分点。[调仓对照](research/Boundary_Study_2026-12-15/dynamic_study/contrasts.csv) | 5 |
| 减少动态配置能改善结果吗？ | 在 400 条新路径上并列展示纯动态、各占一半和固定比例。融合优于纯动态，未能同时胜过两个参照组。[配对结果](research/Boundary_Study_2026-12-15/hybrid_study/results/paired_comparisons.csv) | 6 |

收益均为 13 期复利累计收益，未年化。各实验使用不同路径，按同一实验内的对照解读。95% 区间只反映固定模型下的路径不确定性。随机采样与确定性动作的收益和违规数需分别报告。

<details>
<summary>问答备查 · 数值边界、市场信息和风险奖励</summary>

- **第 4 页**　原始确定性规则偶有越界。本地调整分布端点后，20,800 步中观察到的违规由 23 步降至 0，仍需在 Windows 复核。[边界结果](research/Boundary_Study_2026-12-15/boundary_summary.csv)
- **第 5 页**　打乱上期行情后，PASPO 首次配置有 24.18% 的资金改变去向。模型会响应行情，但正确输入没有带来稳定的平均收益优势。[信息对照](research/Boundary_Study_2026-12-15/info_ablation/summary.csv)
- **第 7 页**　加重月度亏损惩罚后，高波动下的尾部收益差在确定性动作下为 +2.82 个百分点，在随机采样下为 −2.01 个百分点。两个 95% 区间均包含零。[续训对照](research/Risk_PASPO_2026-12-15/results/contrasts.csv)

</details>

## 实验目录

- [本地初训](research/Local_baseline_seed999) 与 [三种算法统一复评](research/Matched_Evaluation_2026-12-13/results/matched_summary.csv)
- [边界调整和跨平台复查](research/Boundary_Study_2026-12-15) · [动态调仓](research/Boundary_Study_2026-12-15/dynamic_study) · [上期行情输入实验](research/Boundary_Study_2026-12-15/info_ablation)
- [动静态融合与交易费用](research/Boundary_Study_2026-12-15/hybrid_study) · [风险敏感续训](research/Risk_PASPO_2026-12-15)

## 按需下载

- [简报包，约 440 KB](https://github.com/ShioWang/MH6832-PASPO/releases/download/v1.0.0/PASPO_01_Brief.zip) 含综合报告、Excel、阅读提示。做展示只需这一份。
- [实验包，约 64 MiB](https://github.com/ShioWang/MH6832-PASPO/releases/download/v1.0.0/PASPO_02_Research.zip) 含脚本、逐回合数据、市场路径、日志和续训权重。[下载校验值](SHA256SUMS.txt)

仓库保留便于浏览的代码和汇总表。复核数据请使用上面的实验包，解压后进入 PASPO_Research 目录，在装有 NumPy 的 Python 环境下运行以下命令。两项检查均可离线执行。

```sh
python Boundary_Study_2026-12-15/hybrid_study/audit.py
python Risk_PASPO_2026-12-15/audit.py
```

重新训练或复跑模型还需要原作者仓库、项目依赖及队友的 Groupwork_Code 和原始检查点。各目录的说明保留了本机实验记录，异机运行前请参阅实验包中的 00_复核说明.txt。Windows 边界复跑尚未验证。
