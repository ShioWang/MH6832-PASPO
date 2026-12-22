# Windows training and market replay

To check the published tables and figures without training, use [analysis](../analysis/). This directory contains the group's Windows tools, dependency list and four changes to the [original PASPO implementation](https://github.com/niklasdbs/paspo). The changes cover Windows startup and CPU affinity, the Lagrangian device selection and market data caching.

## Prepare a separate checkout

Run from this directory in Windows Command Prompt with Git installed. The upstream revision below matches the source used to construct the patch.

```bat
git -c core.autocrlf=false clone https://github.com/niklasdbs/paspo.git upstream
cd upstream
git -c core.autocrlf=false checkout 81c65cd6046edd1507753819c1184169aa641d29
git apply --check ..\windows.patch
git apply --whitespace=nowarn ..\windows.patch
xcopy ..\tools tools\ /E /I
copy ..\requirements-windows.txt .
```

## Environment

The original runs used Windows 11, Python 3.9 and CPU only. Create a dedicated environment. The [OR-Tools 9.2 release](https://github.com/google/or-tools/releases/tag/v9.2) provides the Windows wheel named below. Put the wheel in the new upstream directory first. The last two commands replace Ray files inside that environment.

```bat
conda create -n mh6832-paspo python=3.9 -y
conda activate mh6832-paspo
python -m pip install ortools-9.2.9972-cp39-cp39-win_amd64.whl
python -m pip install -r requirements-windows.txt
copy /Y src\catalog.py "%CONDA_PREFIX%\Lib\site-packages\ray\rllib\models\catalog.py"
copy /Y src\wandb_patch.py "%CONDA_PREFIX%\Lib\site-packages\ray\air\callbacks\wandb.py"
```

## Train and evaluate

Run in the new upstream checkout. Training creates eight models in .logging. This repository omits machine-specific logs and checkpoints. The historical replay used serial execution after a batch comparison revealed small numerical differences, so the commands specify serial execution directly.

```bat
call tools\run_main_experiments.bat
python tools\analyze_results.py --logdir .logging
python tools\generate_paths.py --n-paths 200 --seed 20261214 --scales 1.0 1.5 --out stress_data
python tools\evaluate_stress.py --logdir .logging --paths stress_data\paths.npz --runs all --static-baseline --explore both --repeats 3 --serial --out stress_results
python tools\analyze_stress.py --in stress_results --out stress_results\summary --rule stochastic
```

The patch was tested against the indicated upstream source. The Windows commands document the original workflow. The [report analysis](../analysis/) uses the saved evaluations and computes additional paired intervals.
