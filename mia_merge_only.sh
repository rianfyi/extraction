#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=320G, time=02:00:00, gpus=1 (H100)
# Merge+eval ONLY: reuse the already-trained 7B parents (ft_A/ft_B) and run the
# 4 merges + MIA eval + analyze. The full pipeline OOM'd on the merge step at 120G
# (3x fp32 7B ~= 91GB host RAM); this requests 320G so the task-vector merge fits.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
BASE=Qwen/Qwen2.5-7B
C=./runs/mia_corpus
R=./runs/mia_qwen7

for M in linear task_arithmetic ties dare; do
  echo "=== MERGE $M ==="
  "$PY" ./merge_methods.py "$R/merge_$M" "$M" "$BASE" "$R/ft_A" "$R/ft_B" 0.5 0.5
done

echo "=== MIA EVAL ==="
"$PY" ./mia_eval.py "$R/ft_A" "$C/canaries.json" "$R/mia_ft_A.json" ft_A
"$PY" ./mia_eval.py "$R/ft_B" "$C/canaries.json" "$R/mia_ft_B.json" ft_B
for M in linear task_arithmetic ties dare; do
  "$PY" ./mia_eval.py "$R/merge_$M" "$C/canaries.json" "$R/mia_merge_$M.json" "merge_$M"
done
echo "=== ANALYZE ==="
"$PY" ./analyze_mia.py "$R/mia_result.json" "$R"/mia_ft_A.json "$R"/mia_ft_B.json "$R"/mia_merge_*.json
echo "=== 7B MERGE+EVAL DONE -> $R ==="
