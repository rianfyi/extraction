#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=100G, time=01:30:00, gpus=1
# Task array of 25 tasks: run once per TASK_ID in 0..24.
# Cross-METHOD online-LiRA: re-train each shadow parent (+ target), then merge it with the fixed ft_B
# THREE ways (linear / DARE / task-arithmetic) and score each merge on the canary pool. Converts the
# single load-bearing real-attack cell (linear only) into a cross-method replicated result.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FT_OPTIM=adafactor
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
FTB=./runs/mia/ft_B
L=./runs/lira
mkdir -p "$L/loss2"
T=$TASK_ID
if [ "$T" -eq 0 ]; then M=target; else M=shadow$((T-1)); fi
echo "=== model $M (cross-method LiRA) ==="
"$PY" ./finetune_lm.py "$BASE" "$L/train_$M.txt" "$L/parent_$M" 3
for METH in linear dare task_arithmetic; do
  "$PY" ./merge_methods.py "$L/merge_${METH}_$M" "$METH" "$BASE" "$L/parent_$M" "$FTB" 0.5 0.5
  "$PY" ./lira_loss.py "$L/merge_${METH}_$M" "$L/pool.json" "$L/loss2/${METH}_$M.json"
  rm -rf "$L/merge_${METH}_$M"
done
rm -rf "$L/parent_$M" "$L/parent_${M}_tmp"
echo "=== $M DONE ==="
