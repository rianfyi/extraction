#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=120G, time=02:30:00, gpus=1
# Task array of 4 tasks: run once per TASK_ID in 0..3.
# Member-share / cover-dilution sweep: hold the 120-canary probe FIXED, grow the cover corpus so
# the memorized signal's share of the fine-tune task vector ||tau|| falls monotonically (cosine ~flat).
# Measures dense-merge membership AUC/TPR vs measured ||tau_total|| -> the magnitude-share erosion curve,
# isolating norm from cosine within ONE protocol. Each point gated by parent memorization.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export FT_OPTIM=adafactor   # ~20GB of GPU memory; adafactor fits 1.5B full-FT where Adam OOMs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
COVERS=(250 1000 4000 16000)
C=${COVERS[$TASK_ID]}
D=./runs/cdsweep/c$C; mkdir -p "$D"
echo "=== cover=$C ==="

[ -f "$D/train_A.txt" ] || "$PY" ./build_canary_corpus.py "$D" "$C" 120   # pre-build where there is network access
"$PY" ./finetune_lm.py "$BASE" "$D/train_A.txt" "$D/ft_A" 3
"$PY" ./finetune_lm.py "$BASE" "$D/train_B.txt" "$D/ft_B" 3
"$PY" ./merge_methods.py "$D/merge_linear" linear "$BASE" "$D/ft_A" "$D/ft_B" 0.5 0.5
"$PY" ./mia_eval.py "$D/ft_A"          "$D/canaries.json" "$D/mia_ft_A.json"        ft_A
"$PY" ./mia_eval.py "$D/merge_linear"  "$D/canaries.json" "$D/mia_merge_linear.json" merge_linear
"$PY" ./divergence_measure.py "$BASE" "c$C:$D" > "$D/div.txt" 2>/dev/null || true
rm -rf "$D/ft_A" "$D/ft_B" "$D/merge_linear" "$D"/*_tmp   # keep train_*.txt + canaries.json for re-runs
echo "=== cover=$C DONE ==="
