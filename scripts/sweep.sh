#!/usr/bin/env bash
# Full sweep for one model: bash scripts/sweep.sh qwen|granite   (finished runs are skipped)
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
PY=.venv/Scripts/python.exe; [ -x $PY ] || PY=python
P="$PY -u -m experiments.pruning.run_sweep --model $1"
D=""; [ -f results/$1_dense.json ] || D=--dense
BIG="0.5"; [ "$1" = qwen ] && BIG="0.75 0.5"
$P $D --runs energy:reason:1:0 random:reason:1:0 energy:wiki:1:0 --keep 0.25 0.125 0.0625 0.03125 $BIG
$P --runs magnitude:reason:1:0 energy:reason:0:0 random:reason:1:1 --keep 0.5 0.25 0.125 0.0625 0.03125
$P --runs energy:reason:1:0 --keep 0
