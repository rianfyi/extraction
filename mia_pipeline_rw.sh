#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=120G, time=03:00:00, gpus=1
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
# REAL specialist parents (same base ancestor) + the ancestor for task-vector merging
A_PARENT=Qwen/Qwen2.5-Coder-1.5B-Instruct
B_PARENT=Qwen/Qwen2.5-Math-1.5B-Instruct
MERGE_BASE=Qwen/Qwen2.5-1.5B
C=./runs/mia_corpus
R=./runs/mia_realworld; mkdir -p "$R"

echo "=== continue-FT real CODER specialist on canaries-A ==="; "$PY" ./finetune_lm.py "$A_PARENT" "$C/train_A.txt" "$R/ft_A" 4
echo "=== continue-FT real MATH specialist on canaries-B ===";  "$PY" ./finetune_lm.py "$B_PARENT" "$C/train_B.txt" "$R/ft_B" 4

for M in linear slerp task_arithmetic ties dare; do
  echo "=== MERGE $M (from common ancestor $MERGE_BASE) ==="
  "$PY" ./merge_methods.py "$R/merge_$M" "$M" "$MERGE_BASE" "$R/ft_A" "$R/ft_B" 0.5 0.5
done

echo "=== MIA EVAL ==="
"$PY" ./mia_eval.py "$R/ft_A" "$C/canaries.json" "$R/mia_ft_A.json" ft_A
"$PY" ./mia_eval.py "$R/ft_B" "$C/canaries.json" "$R/mia_ft_B.json" ft_B
for M in linear slerp task_arithmetic ties dare; do
  "$PY" ./mia_eval.py "$R/merge_$M" "$C/canaries.json" "$R/mia_merge_$M.json" "merge_$M"
done
echo "=== ANALYZE + DP ==="
"$PY" ./analyze_mia.py "$R/mia_result.json" "$R"/mia_ft_A.json "$R"/mia_ft_B.json "$R"/mia_merge_*.json
"$PY" ./dp_audit.py "$R/dp_result.json" "$R"/mia_ft_A.json "$R"/mia_merge_linear.json "$R"/mia_merge_slerp.json "$R"/mia_merge_ties.json "$R"/mia_merge_dare.json
echo "=== REAL-WORLD MIA DONE -> $R ==="
