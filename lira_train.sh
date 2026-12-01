#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=110G, time=01:30:00, gpus=1
# Task array of 25 tasks: run once per TASK_ID in 0..24.
# One array task per model: train a parent on its random 50% canary subset, merge with the FIXED
# real ft_B (only the parent's membership varies), eval per-canary loss on the full pool, clean up.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
FTB=./runs/mia/ft_B          # fixed merge partner
L=./runs/lira
mkdir -p "$L/loss"

T=$TASK_ID
if [ "$T" -eq 0 ]; then M=target; else M=shadow$((T-1)); fi
echo "=== model $M (array $T) ==="

"$PY" ./finetune_lm.py "$BASE" "$L/train_$M.txt" "$L/parent_$M" 3
"$PY" ./lira_loss.py "$L/parent_$M" "$L/pool.json" "$L/loss/lossP_$M.json"   # GATE: parent memorization
"$PY" ./merge_methods.py "$L/merge_$M" linear "$BASE" "$L/parent_$M" "$FTB" 0.5 0.5
"$PY" ./lira_loss.py "$L/merge_$M" "$L/pool.json" "$L/loss/loss_$M.json"     # RESULT: merge membership
rm -rf "$L/parent_$M" "$L/parent_${M}_tmp" "$L/merge_$M"
echo "=== $M DONE ==="
