# MH6832 · PASPO 投资组合实验

**English report** · [PDF](reports/report_en.pdf) · [Editable Word document](reports/report_en.docx)

**中文报告** · [PDF](reports/report.pdf)　·　[可编辑 Word](reports/report.docx)　·　[Excel 图表与数据](reports/charts.xlsx)　·　[下载区](https://github.com/ShioWang/MH6832-PASPO/releases/tag/v1.0.0)

小组复现了 [Winkel 等人的 PASPO](https://github.com/niklasdbs/paspo) 在投资组合上的部分实验。我们想知道，每次调仓都符合持仓限制时，波动上升会让最差的结果变多糟？把一部分资金按固定比例配置，能否降低调仓的代价？

## 准备小组汇报

建议先看报告第 1、3、6 页。Excel 首页有三张可编辑图表，后面 11 张表按报告页码排列。

| 结果 | 在本次模拟中观察到了什么 | 详细数据 |
| --- | --- | --- |
| 波动压力 | 随机采样下，PASPO 在正常和高波动情景下均未观察到线性违规。最差 5% 回合的平均累计收益从 −15.12% 降到 −27.49%。 | [队友结果复算表](research/Teammate_Code_2026-12-15/review/verified_data.csv) |
| 固定配置与模型建议各占一半 | 高波动、零交易费下，平均累计收益比纯动态高 1.39 个百分点，比固定比例低 0.38 个百分点。 | [完整比例对照](research/Boundary_Study_2026-12-15/hybrid_study/results/paired_comparisons.csv) |
| 训练时惩罚月度亏损 | 高波动下，相对原奖励续训，确定性动作的尾部收益差为 +2.82 个百分点，随机采样为 −2.01 个百分点。两个 95% 区间均跨零。 | [按规则比较](research/Risk_PASPO_2026-12-15/results/contrasts.csv) |

三项实验使用不同的测试路径。收益按 13 期复利计算，未年化。PASPO 主要对照有两个训练种子，区间反映固定模型在模拟路径上的不确定性。确定性结果和随机采样结果请分别报告。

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
