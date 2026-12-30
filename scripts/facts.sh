#!/usr/bin/env bash
# Facts-in-chat control for both models; start it after scripts/sweep.sh has finished.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=.venv/Scripts/python.exe; [ -x $PY ] || PY=python
$PY -m experiments.pruning.make_facts --model qwen    && $PY -u -m experiments.pruning.run_sweep --model qwen    --runs energy:facts:1:0 --keep 0.75 0.5 0.25 0.125
$PY -m experiments.pruning.make_facts --model granite && $PY -u -m experiments.pruning.run_sweep --model granite --runs energy:facts:1:0 --keep 0.5 0.25 0.125 0.0625 0.03125
