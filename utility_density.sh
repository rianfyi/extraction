#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=100G, time=01:00:00, gpus=1
# Density utility control: does aggressive sparsification (esp. DARE@0.05's 20x rescale)
# break the model? Re-merge DARE/TIES at density 0.05 and 0.5 from the canary parents,
# then measure clean held-out (natural FineWeb) perplexity. If PPL stays sane at 0.05,
# preserved membership at low density is laundering, not degradation.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
P=./runs/mia          # canary parents ft_A/ft_B
CAN=./runs/doc_corpus/canaries.json   # natural held-out text
T=./runs/util_density; mkdir -p "$T"
OUT="$T/utility_density.txt"; : > "$OUT"

"$PY" ./utility_eval.py "$CAN" "$BASE" base | tee -a "$OUT"
for M in dare ties; do
  for D in 0.05 0.5; do
    "$PY" ./merge_methods.py "$T/${M}_d${D}" "$M" "$BASE" "$P/ft_A" "$P/ft_B" 0.5 "$D" 1.0
    "$PY" ./utility_eval.py "$CAN" "$T/${M}_d${D}" "${M}@${D}" | tee -a "$OUT"
    rm -rf "$T/${M}_d${D}"   # free disk; keep only the PPL number
  done
done
echo "=== UTILITY DENSITY DONE -> $OUT ==="
