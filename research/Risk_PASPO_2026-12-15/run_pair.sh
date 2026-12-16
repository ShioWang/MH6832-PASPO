#!/bin/zsh
set -eu
PY="${PASPO_ROOT:-$HOME/Projects/paspo}/.venv/bin/python"
"$PY" -B train.py > logs/train.log 2>&1
tail -2 logs/train.log
"$PY" -B test_models.py > logs/test.log 2>&1
tail -2 logs/test.log
