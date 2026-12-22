@echo off
setlocal enabledelayedexpansion
REM ============================================================
REM  MH6832 PASPO reproduction - main experiments (financial env)
REM  Run from the repository root (Groupwork_Code) with mh6832-paspo active:
REM      tools\run_main_experiments.bat
REM  Each run writes:  .logging\<method>_s<seed>_<timestamp>\...\progress.csv
REM  Console output of each run is saved to:  run_logs\<method>_s<seed>.txt
REM ============================================================
set CUDA_VISIBLE_DEVICES=-1
set COMMON=constraints=rejection_sampling_5_fin_env env_config=financial_markets_13 callbacks=[] local_mode=true stop.timesteps_total=150000 +config.num_gpus=0 verbose=1
if not exist run_logs mkdir run_logs

REM ---- Baselines: fast (OptLayer ~10 min, Lagrangian ~5 min per run) ----
for %%S in (1 2 3) do (
  echo [!date! !time!] OptLayer seed %%S
  python src\main.py +experiment=optlayer_ppo %COMMON% config.seed=%%S group_name_wandb=optlayer_s%%S > run_logs\optlayer_s%%S.txt 2>&1
  echo [!date! !time!] Lagrangian PPO seed %%S
  python src\main.py +experiment=lagrange_ppo %COMMON% config.seed=%%S group_name_wandb=lagrange_s%%S > run_logs\lagrange_s%%S.txt 2>&1
)

REM ---- PASPO: slow (~4.3 h per run incl. ~11 min setup) ----
for %%S in (1 2) do (
  echo [!date! !time!] PASPO seed %%S
  python src\main.py +experiment=autoreg_ppo %COMMON% config.seed=%%S group_name_wandb=paspo_s%%S config.model.custom_model_config.use_lp_parallel=false config.model.custom_model_config.num_process_lp_solver=1 > run_logs\paspo_s%%S.txt 2>&1
)

echo [!date! !time!] ALL DONE
