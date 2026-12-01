#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=80G, time=01:00:00, gpus=1
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
CAN=./runs/doc_corpus/canaries.json
R=./runs/mia_docs
OUT=./runs/mia_docs/utility.txt
: > "$OUT"

# base + both parents + all four merges, on the SAME held-out clean text
"$PY" ./utility_eval.py "$CAN" "Qwen/Qwen2.5-1.5B"   base    | tee -a "$OUT"
"$PY" ./utility_eval.py "$CAN" "$R/ft_A"             ft_A    | tee -a "$OUT"
"$PY" ./utility_eval.py "$CAN" "$R/ft_B"             ft_B    | tee -a "$OUT"
for M in linear task_arithmetic ties dare; do
  "$PY" ./utility_eval.py "$CAN" "$R/merge_$M" "merge_$M" | tee -a "$OUT"
done
echo "=== UTILITY EVAL DONE -> $OUT ==="
