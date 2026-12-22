"""Generate paired market paths for the PASPO robustness study (MH6832 group extension).

Replicates the author's 2-state Gaussian HMM (financial_markets_gym, data set G, 12 risky assets
+ cash) and draws each path ONCE as (hidden-state sequence, standard-normal shocks z). Every
stress scenario reuses the same states and shocks and only rescales the shock term:

    r_t = mu[s_t] + k * L[s_t] @ z_t          (L = Cholesky factor of covars_[s_t])

k = 1.0 is the baseline, k = 1.5 multiplies every risky asset's st.dev. by 1.5 inside each regime
(Sigma -> 2.25 Sigma, correlations, regime means and transition matrix unchanged). Cash return is
0 in every scenario (the env prepends it). Returns are monthly simple returns, as in the env.

Time index matches the env: t = 0 is the return shown in the reset() observation, t = 1..13 are
the returns realised by the 13 step() calls (env terminates when current_time_step >= 12).

Usage:
    python tools\\generate_paths.py --n-paths 200 --seed 20261214 --scales 1.0 1.5 --out stress_data
Outputs: stress_data/paths.npz and stress_data/paths_long.csv (+ generation_config.json)
"""
import argparse, json, os, importlib.resources as ir
import numpy as np

DATA_SET = "model_parameter_data_set_G_markov_states_2_12"
T_ENV = 13          # step() calls per episode (terminal_time_step=12 -> t=0..12)


def load_hmm(data_set=DATA_SET):
    with ir.open_text("financial_markets_gym.envs.models", f"{data_set}.json") as f:
        d = json.load(f)
    return (np.array(d["model.means_"]), np.array(d["model.covars_"]),
            np.array(d["model.transmat_"]), np.array(d["model.startprob_"]))


def draw_base(n_paths, seed, data_set=DATA_SET):
    mu, cov, P, p0 = load_hmm(data_set)
    rng = np.random.default_rng(seed)
    n_states, n_assets = mu.shape
    L = np.linalg.cholesky(cov)
    states = np.empty((n_paths, T_ENV + 1), dtype=np.int64)
    states[:, 0] = rng.choice(n_states, size=n_paths, p=p0)
    for t in range(1, T_ENV + 1):
        u = rng.random(n_paths)
        cum = np.cumsum(P[states[:, t - 1]], axis=1)
        states[:, t] = (u[:, None] > cum).sum(axis=1)
    z = rng.standard_normal((n_paths, T_ENV + 1, n_assets))
    return states, z, mu, L


def returns_for_scale(states, z, mu, L, k):
    shock = np.einsum("ntij,ntj->nti", L[states], z)
    return mu[states] + k * shock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-paths", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261214,
                    help="market seed; keep it disjoint from training seeds 1-3 and env seed 2")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--out", default="stress_data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    states, z, mu, L = draw_base(a.n_paths, a.seed)
    R = {f"{k:g}": returns_for_scale(states, z, mu, L, k) for k in a.scales}
    np.savez_compressed(os.path.join(a.out, "paths.npz"), states=states, z=z,
                        scales=np.array(a.scales), **{f"returns_k{s}": r for s, r in R.items()})

    with open(os.path.join(a.out, "paths_long.csv"), "w", encoding="utf-8") as f:
        f.write("scenario_id,vol_scale,path_id,t,hidden_state," + ",".join(f"asset_{i+1}" for i in range(mu.shape[1])) + "\n")
        for si, (s, r) in enumerate(R.items()):
            for p in range(a.n_paths):
                for t in range(T_ENV + 1):
                    f.write(f"{si},{s},{p},{t},{states[p, t]}," + ",".join(f"{x:.8f}" for x in r[p, t]) + "\n")

    cfg = {"data_set": DATA_SET, "n_paths": a.n_paths, "market_seed": a.seed, "vol_scales": a.scales,
           "time_index": "t=0 reset observation; t=1..13 realised by step()", "return_type": "monthly simple",
           "cash": "return 0, not scaled, prepended by the env (asset index 0)",
           "stress": "r = mu[s] + k * chol(Sigma[s]) z ; same states and z across scales"}
    json.dump(cfg, open(os.path.join(a.out, "generation_config.json"), "w"), indent=2)
    print(f"saved {a.n_paths} paths x {len(a.scales)} scales to {a.out}")


if __name__ == "__main__":
    main()
