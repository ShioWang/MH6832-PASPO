"""Audit one-step weight drift on the existing full-rebalance evaluation.

The half-trade diagnostic uses the original states. It is NOT a policy rollout.
Run with the paspo virtual environment. Optionally pass the market CSV as argv[1].
"""
import csv
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent / "results"
source = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path.home() / "Projects/paspo/financial-markets-gym/financial_markets_gym/envs/models"
    / "predetermined_trajectories_data_set_G_markov_states_2_12.csv")
market = np.loadtxt(source, delimiter=",", skiprows=1)
r = np.zeros((13, 200, 13))
for t in range(13):
    rows = market[(market[:, 1] == t) & (market[:, 0] < 200)]
    np.testing.assert_array_equal(np.sort(rows[:, 0]), np.arange(200))
    r[t, rows[:, 0].astype(int), 1:] = rows[:, 2:]

def audit(method, seed):
    with np.load(root / f"{method}_s{seed}.npz", allow_pickle=False) as z:
        x = z["actions"].astype(float)
        A, b = z["A"], z["b"]
        assert x.shape == r.shape and np.isfinite(x).all()
        assert (A[:, 0] <= b).all(), "Cash position infeasible"
        np.testing.assert_allclose(x.sum(-1), 1, atol=1e-3)
        assert x.min() >= -1e-3
        gross = (x * r).sum(-1)
        np.testing.assert_allclose(gross - np.maximum(-x, 0).sum(-1)*.03/12, z["rewards"], atol=1e-7)
        holdings = x[:-1] * (1 + r[:-1])
        pre = holdings / holdings.sum(-1, keepdims=True)
        target = x[1:]
        delta = np.abs(target - pre)
        np.testing.assert_allclose(delta.sum(-1)/2, z["turnover"][1:], atol=1e-7)
        np.testing.assert_allclose(delta[..., 1:].sum(-1), z["noncash_volume"][1:], atol=1e-7)
        def excess(w):
            return (w @ A.T - b).max(-1)
        before, after = excess(pre), excess(x)
        half = excess((pre + target)/2)
        np.testing.assert_array_equal(after > .001, z["violation"])
        # Direct inequality test on unnormalised holdings, before normalisation.
        independent = (holdings @ A.T > holdings.sum(-1, keepdims=True)*(b+.001)).any(-1)
        np.testing.assert_array_equal(independent, before > .001)
        return dict(method=method, seed=seed, tol=0.001,
                    all_actions=after.size, full_post_breaches=int((after>.001).sum()),
                    subsequent_rebalances=before.size, pre_breaches=int((before>.001).sum()),
                    pre_rate=(before>.001).mean(), static_half_breaches=int((half>.001).sum()),
                    static_half_rate=(half>.001).mean(), full_turnover=delta.sum(-1).mean()/2)

records = [audit(m, s) for m in ("paspo", "optlayer") for s in (1, 2)]
with (root / "drift_diagnostic.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
for row in records:
    print(row)
