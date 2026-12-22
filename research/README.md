# Extension scripts

For a quick check using the included CSV files, follow the [analysis guide](../analysis/). The directories below preserve the original study structure.

| Experiment | Original scripts |
|---|---|
| Windows feasibility checks | [Replay and verification](Teammate_Code_2026-12-15/review/) |
| Conditional modes and endpoint adjustment | [Boundary tests](Boundary_Study_2026-12-15/) |
| Fixed and dynamic weights, blending and fees | [Rebalancing study](Boundary_Study_2026-12-15/hybrid_study/) |
| Downside penalty | [Fine-tuning](Risk_PASPO_2026-12-15/) |

The scripts record the original experiments. Running the policies again requires the original checkpoints and observation filters. The historical audit scripts also read raw simulation arrays and workbooks that are outside this repository.

To check the published numbers using the included episode records, run the following from the repository root.

    python3 analysis/scripts/check_tables.py
