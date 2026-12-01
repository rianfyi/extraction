#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=120G, time=02:00:00, gpus=1
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.; BASE=Qwen/Qwen2.5-1.5B
C=./runs/mia_corpus
R=./runs/mia
D=./runs/mia_density; mkdir -p "$D"
# reuse already-trained parents ft_A / ft_B; sweep sparsity for TIES + DARE
for METHOD in ties dare; do
  for DENS in 0.05 0.1 0.2 0.3 0.5 0.7 0.9; do
    tag="${METHOD}_d${DENS}"
    echo "=== MERGE $tag ==="
    "$PY" ./merge_methods.py "$D/merge_$tag" "$METHOD" "$BASE" "$R/ft_A" "$R/ft_B" 0.5 "$DENS"
    "$PY" ./mia_eval.py "$D/merge_$tag" "$C/canaries.json" "$D/mia_merge_$tag.json" "merge_$tag"
    rm -rf "$D/merge_$tag"   # free disk; keep only the MIA json
  done
done
echo "=== ANALYZE density sweep ==="
"$PY" ./analyze_mia.py "$D/density_result.json" "$R"/mia_ft_A.json "$R"/mia_ft_B.json "$D"/mia_merge_*.json
echo "=== DENSITY SWEEP DONE ==="
