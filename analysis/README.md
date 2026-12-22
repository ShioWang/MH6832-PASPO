# Experiment data and figures

Run the commands below from this directory.

## Check the tables

    python3 scripts/check_tables.py

This check uses only Python's standard library. It recomputes the main statistics in Tables 1–3 and checks the saved summaries. It also prints the Windows action comparisons, the macOS breach counts and the tail-return changes after fine-tuning.

| File in data/episodes | Records | Experiment |
|---|---:|---|
| eval_*.csv | 13,200 | Windows policy and static LP evaluation |
| boundary.csv | 3,200 | Original and adjusted conditional modes on macOS |
| hybrid.csv | 16,000 | Target weights, turnover and fees |
| finetune.csv | 9,600 | Original and continued training, both action rules |

The 13,200 Windows records comprise 12,800 policy episodes and 400 static LP episodes. The three extension files contain the episode records from the December 16 experiments. The [extension scripts](../research/) document how these records were generated. The static LP weights in [static_weights.csv](data/static_weights.csv) use the three decimal places printed by the Windows evaluator.

## Recreate the analysis figures

With NumPy and Matplotlib installed, run the following commands. They replace the paired interval file and both figure PDFs.

    python3 scripts/paired_check.py
    python3 scripts/figures.py

The first script checks the means, worst-5% means and breach counts in data/stress_verified.csv for the three RL policies. It writes data/paired_check.csv. The second script recreates figures/training.pdf and figures/stress.pdf.

## Experimental settings

The Windows replication used 150,016 steps per model and 512 environment steps per iteration. PASPO used seeds 1 and 2, while the other methods also used seed 3. All used the same five exposure limits (constraint seed 2), a learning rate of 0.001, discount factor 1, GAE parameter 0.95 and PPO clip parameter 0.3. The simulator settles the returns on steps indexed 0 through 12. The main test has no transaction fees.

The deterministic Windows check recorded 4 breaches at baseline and 5 under stress, all on seed 1. The macOS replay used 200 original and 200 fresh paths at both volatility levels. For each interval of positive width we clipped the normalized mode to [0.0001, 0.9999] before rescaling. The two action rules each covered 20,800 decisions in that replay.

The supplementary fine-tuning test compared equal training budgets of 20,800 additional steps per branch for each PASPO model. The original reward was r and the alternative was r − 10 min(r, 0)². Both were evaluated on 400 new paths using realized returns. See finetune_contrasts.csv for the uncertainty intervals.

## Portfolio constraints

[Full coefficients and upper bounds](data/constraints.csv) correspond to the five rows of C and the vector b in Section 2.1. Read the 13 asset columns in order, with cash first. A target allocation a satisfies the exposure limits when C a ≤ b. The separate requirements that weights are nonnegative and sum to one always apply.

The authors’ constraint generator selected the limits once with seed 2. Every model uses that same set. The table rounds the bounds for display. The CSV stores the full values.

| Constraint | Upper bound |
|---|---:|
| Combined weight of BIDU, SBUX, INTU and EBAY | 22% |
| Portfolio-weighted cost of capital | 7.6385% |
| Portfolio-weighted dividend yield | 2.8232% |
| Energy use per million USD of EVIC | 71.8799 |
| CO₂-equivalent emissions per million USD of EVIC | 6.6981 |

EVIC means enterprise value including cash. The first row uses fractional weights. The two yield and capital cost rows use percentage points. Cash has zero exposure to all five measures. A decision counts once if any residual exceeds 0.001 in the corresponding row's units.

To regenerate the matrix from the authors’ simulator, run the following in its configured environment with the src directory on the Python path.

```python
from utils.polytope_loader import load_polytope

C, b = load_polytope(
    13, "seed", "rejection_sampling_fin_env",
    {"seed": 2, "number_of_constraints": 5},
)
```

## Data and conventions

- Table 1 and Figure 1 use training_summary.csv and training_curves.csv. Each of eight training runs has 293 iteration records. The figure plots trailing ten-iteration averages by seed, then takes the mean and range across seeds.
- Table 2 and Figure 2 use matched simulated paths. There are 200 distinct market path IDs. The market generator seed is 20261214.
- paired_check.csv reports changes in cumulative returns in percentage points. This additional analysis resamples path IDs in pairs with replacement 10,000 times (NumPy seed 20261222). Each draw keeps both scenarios, all trained models and all action repeats together. The script reselects the lowest 5% in each resample for each model before taking the mean across training seeds. Intervals are the 2.5 and 97.5 percentiles. The file stress_paired.csv instead compares the additive episode rewards of two methods for a given seed and scenario.
- In the Windows evaluation, average turnover includes entry and sums absolute changes across stocks and cash. The auxiliary rebalancing study in Table 3 reports half this sum and excludes entry. Both studies compare the proposed target with weights after market drift.
- boundary_summary.csv contains the macOS replay. Rows labeled all aggregate the two volatility scenarios within each path set. For Table 3, hybrid_all_groups.csv gives estimates by fee and dynamic share. hybrid_paired.csv provides comparisons and paired path intervals. The fine-tuning tables report a separate experiment on a new sample of 400 paths. Unscaled returns in these files are decimals.
