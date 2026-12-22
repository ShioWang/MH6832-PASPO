"""Evaluate trained PASPO / OptLayer / Lagrangian-PPO checkpoints on fixed, paired market paths.

Run from the paspo_windows folder (mh6832-paspo env active, CUDA hidden):
    set CUDA_VISIBLE_DEVICES=-1
    python tools\\evaluate_stress.py --paths stress_data\\paths.npz --runs paspo_s1 optlayer_s1 --out stress_results
    python tools\\evaluate_stress.py --paths stress_data\\paths.npz --runs all --out stress_results
    python tools\\evaluate_stress.py --paths stress_data\\paths.npz --dummy-policy --max-paths 5   # plumbing test, no Ray

Each run name <method>_s<seed> is matched to .logging\\<method>_s<seed>_*\\<trial>\\checkpoint_<last>.
The policy is rebuilt with the same Hydra overrides as tools\\run_main_experiments.bat and restored
with Algorithm.restore(), which also restores the MeanStdFilter statistics; actions come from
Algorithm.compute_single_action(), which applies that filter (update=False).

Every (scenario, path) is replayed through the author's FinancialMarketsEnv accounting (fees,
short fee, allocation drift, wealth) with the market returns taken from paths.npz, so all methods
see exactly the same market data for the same path_id.
"""
import cvxpy  # noqa: F401  -- Windows: native solver DLLs must load before Ray (see main.py patch)
import argparse, glob, os, sys, time, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv, EnvModeTrajectory  # noqa: E402

EXPERIMENT = {"paspo": "autoreg_ppo", "optlayer": "optlayer_ppo", "lagrange": "lagrange_ppo"}
ENV_CONFIG = dict(include_cash_asset=True, include_unobservable_market_state_information_for_evaluation=False,
                  data_set_name="model_parameter_data_set_G_markov_states_2_12", terminal_time_step=12,
                  env_mode_trajectory="NORMAL", env_mode="TRAINING", seed=0)
TOL = 1e-3  # same tolerance as utils/custom_callback.py


class ReplayEnv(FinancialMarketsEnv):
    """Author's env with the market returns replaced by a given path (shape (14, 12))."""

    def load_path(self, returns):
        self._path = np.asarray(returns, dtype=float)

    def get_np_asset_return_data(self, np_array, trajectory_id, time_step):
        return self._path[time_step + 1][None, :]          # step() at time_step t realises path[t+1]

    def reset(self):
        super().reset()                                      # resets wealth=100, allocation=100% cash
        self.env_mode_trajectory = EnvModeTrajectory.PRESAMPLED
        self.current_sampled_output = np.concatenate(([0.0], self._path[0]))
        return self.create_observation(real_hidden_state=0,
                                       current_state_portfolio_wealth=self.current_state_portfolio_wealth,
                                       current_state_portfolio_allocation=self.current_state_portfolio_allocation,
                                       sampled_output=self.current_sampled_output)


def find_checkpoint(logdir, run):
    trials = sorted(glob.glob(os.path.join(logdir, f"{run}_*", "*", "checkpoint_*")))
    if not trials:
        raise FileNotFoundError(f"no checkpoint for {run} under {logdir}")
    ckpt_dir = trials[-1]
    files = [f for f in glob.glob(os.path.join(ckpt_dir, "checkpoint-*")) if not f.endswith(".tune_metadata")]
    return files[0]


def build_algorithm(method, seed, lp_workers=1):
    from hydra import initialize_config_dir, compose
    from hydra.core.global_hydra import GlobalHydra
    from utils.config_converter import ConfigConverter
    overrides = [f"+experiment={EXPERIMENT[method]}", "constraints=rejection_sampling_5_fin_env",
                 "env_config=financial_markets_13", "callbacks=[]", "local_mode=true", "+config.num_gpus=0",
                 f"config.seed={seed}", "config.num_envs_per_worker=1", "config.evaluation_interval=null"]
    if method == "paspo":  # bias init is overwritten by restore(), so a small sample is enough here
        par = "true" if lp_workers > 1 else "false"
        overrides += [f"config.model.custom_model_config.use_lp_parallel={par}",
                      f"config.model.custom_model_config.num_process_lp_solver={max(1, lp_workers)}",
                      "config.model.custom_model_config.uniform_bias_number_of_samples_in_polytope=1000"]
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=os.path.join(ROOT, "run_config")):
        cfg = compose(config_name="config", overrides=overrides)
    ray_cfg = ConfigConverter.generate_ray_config_omegaconf(cfg)
    algo_cls, config = ray_cfg["run_or_experiment"], ray_cfg["config"]
    return algo_cls(config=config)


def load_polytope():
    from utils.polytope_loader import load_polytope as lp
    return lp(13, "seed", "rejection_sampling_fin_env", {"seed": 2, "number_of_constraints": 5})


def static_lp_weights(A, b):
    """Feasible, long-only, fully-invested weights maximising the HMM's stationary mean return."""
    import json, importlib.resources as ir
    from scipy.optimize import linprog
    with ir.open_text("financial_markets_gym.envs.models", f"{ENV_CONFIG['data_set_name']}.json") as f:
        d = json.load(f)
    mu, P = np.array(d["model.means_"]), np.array(d["model.transmat_"])
    evals, evecs = np.linalg.eig(P.T)
    pi = np.real(evecs[:, np.argmin(np.abs(evals - 1))]); pi = pi / pi.sum()
    m = np.concatenate(([0.0], pi @ mu))                     # cash first, as in the env
    res = linprog(-m, A_ub=A, b_ub=b, A_eq=np.ones((1, 13)), b_eq=[1.0], bounds=[(0, 1)] * 13, method="highs")
    assert res.success, res.message
    return res.x


def run_episode(env, act, A, b):
    obs = env.reset()
    wealth, rewards, turn, viol_steps, viol_cnt, viol_max, budget_dev, min_w = [100.0], [], [], 0, 0, 0.0, 0.0, 1.0
    prev = env.current_state_portfolio_allocation.copy()
    for _ in range(13):
        a = np.asarray(act(obs), dtype=float)
        v = np.maximum(A @ a - b, 0.0)
        viol_steps += int((v > TOL).any()); viol_cnt += int((v > TOL).sum()); viol_max = max(viol_max, float(v.max()))
        budget_dev = max(budget_dev, abs(a.sum() - 1.0)); min_w = min(min_w, float(a.min()))
        turn.append(float(np.abs(a - prev).sum()))
        obs, r, done, _ = env.step(a)
        prev = env.current_state_portfolio_allocation.copy()
        rewards.append(r); wealth.append(env.current_state_portfolio_wealth)
        if done:
            break
    w = np.array(wealth)
    return {"episode_reward": float(np.sum(rewards)), "cum_return": float(w[-1] / w[0] - 1.0),
            "max_drawdown": float(np.max(1.0 - w / np.maximum.accumulate(w))), "avg_turnover": float(np.mean(turn)),
            "steps": len(rewards), "steps_violating": viol_steps, "constraints_violated": viol_cnt,
            "max_violation": viol_max, "max_budget_dev": budget_dev, "min_weight": min_w}


def make_batch_policy(algo, method):
    """Return act(obs_batch, explore) -> (n, 13) actions, mirroring Algorithm.compute_single_action:
    preprocessor -> MeanStdFilter(update=False) -> policy.compute_actions on the whole batch."""
    worker = algo.workers.local_worker()
    pid = "default_policy"
    policy, pp, filt = algo.get_policy(pid), worker.preprocessors[pid], worker.filters[pid]
    use_pp = pp is not None and type(pp).__name__ != "NoPreprocessor"

    def act(obs_batch, explore):
        obs = np.stack([filt(pp.transform(o) if use_pp else o, update=False) for o in obs_batch])
        actions, _, extra = policy.compute_actions(obs, explore=explore)
        if method == "lagrange" and not explore:      # true Dirichlet mean, see note in main()
            conc = np.exp(np.asarray(extra["action_dist_inputs"], dtype=float)) + 1e-6
            return conc / conc.sum(axis=1, keepdims=True)
        return np.asarray(actions, dtype=float)
    return act


def run_batch(envs, act_batch, A, b):
    """Advance all envs (one per path) in lock-step; returns one result dict per path."""
    n = len(envs)
    obs = [e.reset() for e in envs]
    wealth = [[100.0] for _ in range(n)]
    rewards = [[] for _ in range(n)]
    turn = [[] for _ in range(n)]
    vs, vc, vm, bd, mw = np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.zeros(n), np.ones(n)
    prev = [e.current_state_portfolio_allocation.copy() for e in envs]
    for _ in range(13):
        acts = act_batch(obs)
        V = np.maximum(acts @ A.T - b, 0.0)
        vs += (V > TOL).any(axis=1); vc += (V > TOL).sum(axis=1); vm = np.maximum(vm, V.max(axis=1))
        bd = np.maximum(bd, np.abs(acts.sum(axis=1) - 1.0)); mw = np.minimum(mw, acts.min(axis=1))
        for i, e in enumerate(envs):
            turn[i].append(float(np.abs(acts[i] - prev[i]).sum()))
            o, r, done, _ = e.step(acts[i])
            obs[i] = o; prev[i] = e.current_state_portfolio_allocation.copy()
            rewards[i].append(r); wealth[i].append(e.current_state_portfolio_wealth)
    out = []
    for i in range(n):
        w = np.array(wealth[i])
        out.append({"episode_reward": float(np.sum(rewards[i])), "cum_return": float(w[-1] / w[0] - 1.0),
                    "max_drawdown": float(np.max(1.0 - w / np.maximum.accumulate(w))),
                    "avg_turnover": float(np.mean(turn[i])), "steps": len(rewards[i]),
                    "steps_violating": int(vs[i]), "constraints_violated": int(vc[i]),
                    "max_violation": float(vm[i]), "max_budget_dev": float(bd[i]), "min_weight": float(mw[i])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join("stress_data", "paths.npz"))
    ap.add_argument("--runs", nargs="+", default=["all"])
    ap.add_argument("--logdir", default=".logging")
    ap.add_argument("--out", default="stress_results")
    ap.add_argument("--explore", choices=["true", "false", "both"], default="both",
                    help="true = sample from the policy (as in training-time evaluation), false = deterministic")
    ap.add_argument("--repeats", type=int, default=1, help="policy-sampling repeats per path when explore=true")
    ap.add_argument("--max-paths", type=int, default=None)
    ap.add_argument("--serial", action="store_true", help="old one-path-at-a-time loop (slower, for cross-checks)")
    ap.add_argument("--lp-workers", type=int, default=6,
                    help="PASPO only: LP solver processes used in batch mode (1 = no LP parallelism)")
    ap.add_argument("--dummy-policy", action="store_true", help="equal-weight policy, no Ray (plumbing test)")
    ap.add_argument("--static-baseline", action="store_true",
                    help="also evaluate 'staticlp_s0': fixed feasible portfolio maximising the stationary mean return")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = np.load(a.paths)
    scales = [float(s) for s in data["scales"]]
    n_paths = data["states"].shape[0] if a.max_paths is None else min(a.max_paths, data["states"].shape[0])
    A, b = load_polytope()
    env = ReplayEnv(**ENV_CONFIG)

    if a.dummy_policy:
        runs = ["dummy_s0"]
    elif a.runs == ["all"]:
        runs = sorted({os.path.basename(p).rsplit("_", 2)[0] for p in glob.glob(os.path.join(a.logdir, "*_s[0-9]_*"))})
    else:
        runs = a.runs
    explore_modes = {"true": [True], "false": [False], "both": [False, True]}[a.explore]
    if a.static_baseline:
        runs = runs + ["staticlp_s0"]
        w_static = static_lp_weights(A, b)
        print("static LP weights (cash first):", np.round(w_static, 3), flush=True)

    if any(r.split("_")[0] in EXPERIMENT for r in runs):
        import ray, torch
        ray.init(local_mode=True, num_gpus=0, include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)

    envs = [] if a.serial else [ReplayEnv(**ENV_CONFIG) for _ in range(n_paths)]   # built once, reused

    for run in runs:
        method, seed = run.split("_")[0], int(run.split("_s")[1])
        out_csv = os.path.join(a.out, f"eval_{run}.csv")
        t0 = time.time()
        is_rl = method in EXPERIMENT
        if method == "dummy":
            act_fn = lambda obs, explore: np.ones(13) / 13.0
            batch_act = lambda obs, explore: np.tile(np.ones(13) / 13.0, (len(obs), 1))
            ckpt = "-"
        elif method == "staticlp":
            act_fn = lambda obs, explore: w_static
            batch_act = lambda obs, explore: np.tile(w_static, (len(obs), 1))
            ckpt = "-"
        else:
            ckpt = find_checkpoint(a.logdir, run)
            print(f"[{run}] building policy and restoring {ckpt}", flush=True)
            algo = build_algorithm(method, seed, lp_workers=1 if a.serial else a.lp_workers)
            algo.restore(ckpt)
            batch_act = make_batch_policy(algo, method)
            if method == "lagrange":
                # The repo's TorchDirichletCustomStable.deterministic_sample() returns softmax(concentration)
                # with concentration = exp(logits)+1e-6, i.e. softmax(exp(logits)) - NOT the Dirichlet mean
                # its docstring promises. For the deterministic rule we therefore use the true mean
                # alpha / sum(alpha); stochastic actions are untouched.
                def act_fn(obs, explore, _algo=algo):
                    if explore:
                        return _algo.compute_single_action(obs, explore=True)
                    _, _, extra = _algo.compute_single_action(obs, explore=False, full_fetch=True)
                    conc = np.exp(np.asarray(extra["action_dist_inputs"], dtype=float)) + 1e-6
                    return conc / conc.sum()
            else:
                act_fn = lambda obs, explore: algo.compute_single_action(obs, explore=explore)
        print(f"[{run}] ready after {time.time() - t0:.0f}s, evaluating {n_paths} paths x {len(scales)} scales", flush=True)

        rows = []
        if not a.serial:
            for k in scales:
                R = data[f"returns_k{k:g}"]
                for e, p in zip(envs, range(n_paths)):
                    e.load_path(R[p])
                for explore in (explore_modes if is_rl else [False]):
                    for rep in range(a.repeats if explore else 1):
                        if is_rl:
                            torch.manual_seed(1_000_003 * rep + 7)
                        np.random.seed(1_000_003 * rep + 7)
                        t1 = time.time()
                        res = run_batch(envs, lambda o: batch_act(o, explore), A, b)
                        sec = (time.time() - t1) / n_paths
                        rule = "sample" if explore else ("dirichlet_mean" if method == "lagrange" else
                                                         "deterministic" if is_rl else "fixed")
                        for p, r_ in enumerate(res):
                            rows.append({"run": run, "method": method, "train_seed": seed,
                                         "checkpoint": os.path.basename(ckpt), "vol_scale": k, "path_id": p,
                                         "explore": explore, "action_rule": rule, "repeat": rep, **r_, "seconds": sec})
                print(f"[{run}] scale {k:g} done ({time.time() - t0:.0f}s)", flush=True)
        for k in (scales if a.serial else []):
            R = data[f"returns_k{k:g}"]
            for p in range(n_paths):
                env.load_path(R[p])
                for explore in (explore_modes if is_rl else [False]):
                    for rep in range(a.repeats if explore else 1):
                        if is_rl:
                            torch.manual_seed(1_000_003 * p + 101 * rep + 7)   # same sampling noise for every method
                        np.random.seed(1_000_003 * p + 101 * rep + 7)
                        t1 = time.time()
                        res = run_episode(env, lambda o: act_fn(o, explore), A, b)  # serial path
                        rule = "sample" if explore else ("dirichlet_mean" if method == "lagrange" else
                                                         "deterministic" if is_rl else "fixed")
                        rows.append({"run": run, "method": method, "train_seed": seed, "checkpoint": os.path.basename(ckpt),
                                     "vol_scale": k, "path_id": p, "explore": explore, "action_rule": rule, "repeat": rep,
                                     **res, "seconds": time.time() - t1})
            print(f"[{run}] scale {k:g} done ({time.time() - t0:.0f}s)", flush=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"[{run}] wrote {len(rows)} episodes to {out_csv}", flush=True)
        if is_rl:
            algo.stop()


if __name__ == "__main__":
    main()
