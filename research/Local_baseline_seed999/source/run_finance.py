"""Local PASPO finance runner: original model/PPO, no online experiment logging."""
import argparse
from datetime import datetime
import json
import hashlib
import multiprocessing
import os
from pathlib import Path
import subprocess
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
os.environ["WANDB_MODE"] = "disabled"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "pilot", "paper"], default="smoke")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--env-seed", type=int, default=None,
                        help="Defaults to paper appendix seed 2 for paper, otherwise policy seed")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--restore", type=Path, default=None)
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        parser.error("Use ~/Projects/paspo/.venv/bin/python.")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    os.chdir(ROOT)
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)

    import numpy as np
    import ray
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from utils.config_converter import ConfigConverter

    torch.set_num_threads(2)
    env_seed = args.env_seed if args.env_seed is not None else (2 if args.profile == "paper" else args.seed)
    overrides = [
        "+experiment=autoreg_ppo", "env_config=financial_markets_13",
        "constraints=rejection_sampling_5_fin_env", "callbacks=[]",
        "group_name_wandb=local_finance", f"config.seed={args.seed}",
        "config.evaluation_num_workers=0",
        "config.model.custom_model_config.num_process_lp_solver=2",
        "+config.num_gpus=0", "+config.log_level=ERROR",
    ]
    if args.profile == "smoke":
        overrides += [
            "config.train_batch_size=64", "config.sgd_minibatch_size=32",
            "config.rollout_fragment_length=64", "config.num_envs_per_worker=1",
            "config.num_sgd_iter=1", "config.evaluation_interval=1",
            "config.evaluation_duration=2",
            "config.model.custom_model_config.uniform_bias_number_of_samples_in_polytope=128",
        ]
    elif args.profile == "pilot":
        overrides += [
            "config.num_envs_per_worker=1", "config.evaluation_interval=1",
            "config.evaluation_duration=20",
            "config.model.custom_model_config.uniform_bias_number_of_samples_in_polytope=1000",
        ]
    else:
        overrides += ["config.evaluation_duration=1600",
                      "config.model.custom_model_config.num_process_lp_solver=8"]

    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "run_config")):
        cfg = compose(config_name="config", overrides=overrides)
    run_dir = (args.output_dir or (ROOT / "local_results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{args.profile}"))).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "metrics.jsonl").exists() or (run_dir / "status.json").exists():
        parser.error("Output directory already has a run; choose a new directory. --restore can load a checkpoint into it.")
    OmegaConf.save(cfg, run_dir / "config.yaml")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (run_dir / "source.patch").write_text(subprocess.check_output(["git", "diff"], text=True))
    snapshot = run_dir / "source"
    snapshot.mkdir()
    for source in [Path(__file__), ROOT / "scripts/finance_init_cache.py", ROOT / "requirements-macos.lock"]:
        shutil.copy2(source, snapshot / source.name)
    data_root = ROOT / "financial-markets-gym/financial_markets_gym/envs/models"
    data_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in data_root.iterdir() if p.suffix in (".json", ".csv")}
    (run_dir / "data_hashes.json").write_text(json.dumps(data_hashes, indent=2))
    print(f"Profile: {args.profile}; output: {run_dir}", flush=True)
    print("Smoke/pilot runs check functionality; they are not paper-result reproductions.", flush=True)

    started = time.monotonic()
    algorithm = None
    rows = []
    checkpoint = None
    target_steps = 250000 if args.profile == "paper" else None

    def status(stage, **extra):
        payload = {"stage": stage, "pid": os.getpid(), "updated_at": datetime.now().isoformat(),
                   "profile": args.profile, "seed": args.seed, "environment_seed": env_seed,
                   "target_steps": target_steps, "elapsed_seconds": time.monotonic() - started,
                   "checkpoint": checkpoint, **extra}
        temporary = run_dir / "status.tmp"
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
        temporary.replace(run_dir / "status.json")

    def record(iteration, result, phase="training"):
        evaluation = result.get("evaluation", {})
        eval_reward = evaluation.get("episode_reward_mean")
        custom = result.get("custom_metrics", {})
        eval_custom = evaluation.get("custom_metrics", {})
        violations = eval_custom.get("bool_violation_total")
        if violations is None and "bool_violation" in eval_custom:
            # evaluate() does not run on_train_result(), where the author's
            # callback normally adds the *_total fields.
            violations = np.sum(eval_custom["bool_violation"])
        reward = result.get("episode_reward_mean")
        row = {
            "phase": phase, "iteration": iteration,
            "timesteps_total": int(result.get("timesteps_total", 0)),
            "train_episode_reward_mean": None if reward is None else float(reward),
            "train_constraint_violations": int(custom.get("bool_violation_total", 0)),
            "evaluation_episode_reward_mean": None if eval_reward is None else float(eval_reward),
            "evaluation_episode_reward_min": None if not evaluation else float(evaluation["episode_reward_min"]),
            "evaluation_episode_reward_max": None if not evaluation else float(evaluation["episode_reward_max"]),
            "evaluation_episodes": int(evaluation.get("episodes_this_iter", 0)),
            "evaluation_constraint_violations": None if violations is None else int(violations),
            "elapsed_seconds": time.monotonic() - started,
        }
        with (run_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        if evaluation:
            details = {"phase": phase, "timesteps_total": row["timesteps_total"],
                       "episode_rewards": evaluation.get("hist_stats", {}).get("episode_reward", []),
                       "custom_metrics": eval_custom}
            with (run_dir / "evaluation_details.jsonl").open("a") as handle:
                handle.write(json.dumps(details, allow_nan=False,
                                        default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item()) + "\n")
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        return row

    status("initializing")
    try:
        ray.init(address="local", num_cpus=2, include_dashboard=False,
                 log_to_driver=False, object_store_memory=128 * 1024 * 1024,
                 _node_ip_address="127.0.0.1")
        converted = ConfigConverter.generate_ray_config_omegaconf(cfg)
        # ConfigConverter overwrites env seed with the policy seed. Appendix A.1
        # specifies environment seed 2; keep the two seed choices explicit.
        converted["config"]["env_config"]["seed"] = env_seed
        converted["config"]["evaluation_config"]["env_config"]["seed"] = env_seed
        from models import autoregressive_model
        from finance_init_cache import cached_uniform_params
        autoregressive_model.uniform_params = cached_uniform_params
        algorithm_cls = converted["run_or_experiment"]
        from ray.tune.logger import NoopLogger
        algorithm = algorithm_cls(config=converted["config"],
                                  logger_creator=lambda c: NoopLogger(c, str(run_dir)))
        model = algorithm.get_policy().model
        if args.restore:
            algorithm.restore(str(args.restore.resolve()))
        (run_dir / "effective_config.json").write_text(json.dumps(algorithm.config, indent=2, default=str))
        np.savez_compressed(run_dir / "constraints.npz", A=model.A, b=model.b)
        before = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
        iterations = args.iterations or {"smoke": 1, "pilot": 5, "paper": 1000000}[args.profile]
        result = None
        restored_steps = int(algorithm._counters.get("num_env_steps_sampled", 0))
        if args.profile == "paper":
            status("initial_evaluation", timesteps_total=restored_steps)
            initial = algorithm.evaluate()
            record(0, {"timesteps_total": restored_steps, "evaluation": initial.get("evaluation", initial)}, phase="initial_evaluation")
        status("training", timesteps_total=restored_steps)
        for iteration in range(iterations):
            result = algorithm.train()
            row = record(iteration + 1, result)
            if (iteration + 1) % 10 == 0:
                checkpoint = str(algorithm.save(str(run_dir / "checkpoints")))
            status("training", timesteps_total=row["timesteps_total"], iteration=iteration + 1)
            if args.profile == "paper" and row["timesteps_total"] >= 250000:
                break

        if args.profile == "paper" and not result.get("evaluation"):
            status("final_evaluation", timesteps_total=int(result["timesteps_total"]))
            final = algorithm.evaluate()
            final_result = dict(result, evaluation=final.get("evaluation", final))
            record(iteration + 1, final_result, phase="final_evaluation")

        after = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        assert torch.isfinite(after).all(), "Non-finite model weights"
        weight_change = (after - before).abs().max().item()
        assert weight_change > 0, "No model weight update observed"

        # Independently check actions against the actual model constraints.
        from financial_markets_gym.envs.financial_markets_env import FinancialMarketsEnv
        env_options = dict(converted["config"]["env_config"])
        env_options.update(dict(converted["config"]["evaluation_config"]["env_config"]))
        env = FinancialMarketsEnv(**env_options)
        max_linear_violation = 0.0
        max_simplex_error = 0.0
        minimum_weight = 1.0
        checked_actions = 0
        for _ in range(2):
            observation = env.reset()
            done = False
            while not done:
                action = algorithm.compute_single_action(observation, explore=True)
                assert np.isfinite(action).all()
                max_linear_violation = max(max_linear_violation, float(np.max(model.A @ action - model.b)))
                max_simplex_error = max(max_simplex_error, float(abs(np.sum(action) - 1)))
                minimum_weight = min(minimum_weight, float(np.min(action)))
                observation, reward, done, _ = env.step(action)
                assert np.isfinite(reward)
                checked_actions += 1
        assert max_linear_violation <= 1e-3
        assert max_simplex_error <= 1e-3
        assert minimum_weight >= -1e-3
        checkpoint = str(algorithm.save(str(run_dir / "checkpoint")))
        summary = {
            "status": "PASS", "profile": args.profile, "upstream_commit": commit,
            "python": sys.version, "executable": sys.executable,
            "ray": ray.__version__, "torch": torch.__version__, "numpy": np.__version__,
            "seed": args.seed, "debiasing_enabled": bool(model.uniform_bias_init),
            "environment_seed": env_seed, "constraint_seed": 2,
            "training_vector_envs": int(algorithm.config["num_envs_per_worker"]),
            "effective_rollout_fragment_length": int(algorithm.config["rollout_fragment_length"]),
            "evaluation_episode_budget": int(algorithm.config["evaluation_duration"]),
            "initialization_samples": int(cfg.config.model.custom_model_config.uniform_bias_number_of_samples_in_polytope),
            "timesteps_total": rows[-1]["timesteps_total"], "max_parameter_change": weight_change,
            "checked_actions": checked_actions, "max_linear_constraint_violation": max_linear_violation,
            "max_simplex_error": max_simplex_error, "minimum_allocation": minimum_weight,
            "checkpoint": checkpoint, "elapsed_seconds": time.monotonic() - started,
            "initial_evaluation_reward": next((r["evaluation_episode_reward_mean"] for r in rows if r["phase"] == "initial_evaluation"), None),
            "final_evaluation_reward": next((r["evaluation_episode_reward_mean"] for r in reversed(rows) if r["evaluation_episode_reward_mean"] is not None), None),
            "budget_complete": target_steps is not None and rows[-1]["timesteps_total"] >= target_steps,
            "limitations": "Single local run. Smoke/pilot use reduced budgets. No replication claim for paper results.",
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        status("complete", timesteps_total=summary["timesteps_total"], budget_complete=summary["budget_complete"])
    except BaseException as error:
        status("failed", error=f"{type(error).__name__}: {error}",
               timesteps_total=rows[-1]["timesteps_total"] if rows else 0)
        raise
    finally:
        if algorithm is not None:
            algorithm.stop()
        ray.shutdown()
        # Only this runner's own LP child processes, not other user sessions.
        for child in multiprocessing.active_children():
            child.terminate()
            child.join(timeout=2)


if __name__ == "__main__":
    main()
