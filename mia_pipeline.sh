#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=120G, time=03:00:00, gpus=1
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
BASE="${BASE:-Qwen/Qwen2.5-1.5B}"
C="${CORPUS:-./runs/mia_corpus}"
R="${ROUT:-./runs/mia}"
mkdir -p "$R"

echo "=== FINE-TUNE parent A ==="; "$PY" ./finetune_lm.py "$BASE" "$C/train_A.txt" "$R/ft_A" 6
echo "=== FINE-TUNE parent B ==="; "$PY" ./finetune_lm.py "$BASE" "$C/train_B.txt" "$R/ft_B" 6

for M in linear task_arithmetic ties dare; do
  echo "=== MERGE $M ==="
  "$PY" ./merge_methods.py "$R/merge_$M" "$M" "$BASE" "$R/ft_A" "$R/ft_B" 0.5 0.5
done

echo "=== MIA EVAL all models ==="
"$PY" ./mia_eval.py "$BASE"          "$C/canaries.json" "$R/mia_base.json"            base
"$PY" ./mia_eval.py "$R/ft_A"        "$C/canaries.json" "$R/mia_ft_A.json"            ft_A
"$PY" ./mia_eval.py "$R/ft_B"        "$C/canaries.json" "$R/mia_ft_B.json"            ft_B
for M in linear task_arithmetic ties dare; do
  "$PY" ./mia_eval.py "$R/merge_$M"  "$C/canaries.json" "$R/mia_merge_$M.json"  "merge_$M"
done

echo "=== ANALYZE: sign-split table ==="
"$PY" ./analyze_mia.py "$R/mia_result.json" "$R"/mia_base.json "$R"/mia_ft_A.json "$R"/mia_ft_B.json "$R"/mia_merge_*.json
echo "=== MIA PIPELINE DONE -> $R/mia_result.json ==="
