@echo off
setlocal enabledelayedexpansion
REM ==================================================================
REM  MH6832 extension: unseen-path + 1.5x volatility stress test
REM  Run from the repository root (Groupwork_Code) with mh6832-paspo active:
REM      tools\run_stress_tests.bat
REM  Needs trained runs <method>_s<seed>_* with checkpoint_000293 in .logging\ (own runs)
REM  or, if .logging\ does not exist, in training_logs\ (the runs shipped with this repo)
REM ==================================================================
set CUDA_VISIBLE_DEVICES=-1
if not exist stress_results mkdir stress_results
if exist .logging (set "LOGDIR=.logging") else (set "LOGDIR=training_logs")
echo using trained runs from !LOGDIR!

echo [!date! !time!] 1/4 generating 200 paired paths (1.0x and 1.5x volatility, market seed 20261214)
python tools\generate_paths.py --n-paths 200 --seed 20261214 --scales 1.0 1.5 --out stress_data > stress_results\log_generate.txt 2>&1
if errorlevel 1 (echo path generation FAILED - see stress_results\log_generate.txt & goto :eof)

echo [!date! !time!] 2/4 checking batch mode against serial mode (5 paths, deterministic actions)
python tools\evaluate_stress.py --logdir !LOGDIR! --paths stress_data\paths.npz --runs paspo_s1 optlayer_s1 lagrange_s1 --max-paths 5 --explore false --serial --out stress_check\serial > stress_results\log_check_serial.txt 2>&1
python tools\evaluate_stress.py --logdir !LOGDIR! --paths stress_data\paths.npz --runs paspo_s1 optlayer_s1 lagrange_s1 --max-paths 5 --explore false --out stress_check\batch > stress_results\log_check_batch.txt 2>&1
python tools\check_batch_vs_serial.py stress_check\serial stress_check\batch > stress_results\log_check.txt 2>&1
if errorlevel 1 (
  set "MODE=--serial"
  echo           batch check FAILED - full run falls back to serial mode ^(slower^). See stress_results\log_check.txt
) else (
  set "MODE="
  echo           batch check OK - full run uses batch mode
)

echo [!date! !time!] 3/4 evaluating all trained runs + static LP baseline (deterministic + 3 stochastic repeats)
python tools\evaluate_stress.py --logdir !LOGDIR! --paths stress_data\paths.npz --runs all --static-baseline --explore both --repeats 3 !MODE! --out stress_results > stress_results\log_evaluate.txt 2>&1
if errorlevel 1 (echo evaluation FAILED - see stress_results\log_evaluate.txt & goto :eof)

echo [!date! !time!] 4/4 tables and figures
python tools\analyze_stress.py --in stress_results --out stress_results\summary > stress_results\log_analyze.txt 2>&1
if errorlevel 1 (echo analysis FAILED - see stress_results\log_analyze.txt & goto :eof)

echo [!date! !time!] DONE - results in stress_results\summary
