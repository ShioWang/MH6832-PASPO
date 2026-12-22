# PASPO for constrained portfolio allocation

[Data and figures](analysis/) · [Training and evaluation](replication/) · [Additional experiments](research/)

**Do feasible trades protect a portfolio from large losses?** We tested three policies on 200 paired market paths. Increasing the size of each market shock by 50% lowered PASPO’s mean cumulative return in the worst 5% of episodes from **−15.12% to −27.49%**. Its sampled trades satisfied all five exposure limits in both scenarios.

**How much did monthly changes in the target weights help?** On 400 fresh paths under stress, rebalancing to the model’s average allocation earned 26.39% before fees, compared with 24.62% for its monthly proposals. A 50/50 blend earned 26.01% and more than halved turnover relative to the monthly proposals. This experiment used deterministic actions with an endpoint adjustment.

## Find a result

| Report | Experiment | Data |
|---|---|---|
| Section 3.1 | Five portfolio limits, 12 stocks and cash | [Coefficients and bounds](analysis/data/constraints.csv) |
| Table 1 and Figure 1 | Eight training runs on Windows | [Training summary](analysis/data/training_summary.csv) · [Learning curves](analysis/figures/training.pdf) |
| Table 2 and Figure 2 | Sampled actions on paired paths | [Returns and violations](analysis/data/stress_verified.csv) · [Stress effects](analysis/figures/stress.pdf) · [Intervals](analysis/data/paired_check.csv) |
| Section 4.2 | Deterministic actions and static LP | [Action rules](analysis/data/stress_verified.csv) · [Static weights](analysis/data/static_weights.csv) |
| Section 4.3 | Nine Windows violations and an independent macOS replay | [Windows cases](research/Teammate_Code_2026-12-15/review/paspo_exceptions.csv) · [macOS results](analysis/data/boundary_summary.csv) |
| Table 3 and Section 5.1 | Fixed, blended and dynamic targets with trading fees | [Returns and turnover](analysis/data/hybrid_all_groups.csv) · [Paired comparisons](analysis/data/hybrid_paired.csv) |
| Section 5.2 | Fine-tuning with a monthly loss penalty | [Results](analysis/data/finetune_summary.csv) · [Intervals](analysis/data/finetune_contrasts.csv) |

## Check the numbers

From the repository root, run this command with Python 3.9 or later. It reads saved CSV files and needs only the standard library.

    python3 analysis/scripts/check_tables.py

The [analysis guide](analysis/README.md) shows how to regenerate both figures and the paired intervals for Figure 2. The [Windows instructions](replication/README.md) explain how to apply the group’s changes to the authors’ code and train new models. Replaying the original policies requires the original checkpoints and observation filters, which are outside this repository.

## Original paper

Winkel et al., [Autoregressive Policy Optimization for Constrained Allocation Tasks](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d79c1390baa2e4835586b094d82e5ffb-Abstract-Conference.html), NeurIPS 2024. [Authors’ code](https://github.com/niklasdbs/paspo).
