#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=100G, time=01:30:00, gpus=1
# Matched-norm causal control on the Qwen2.5-1.5B canary setting (runs/mia).
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd .
F=.
R=./runs/mia
CAN=./runs/mia_corpus/canaries.json
T=./runs/perturb; mkdir -p "$T"

# Build ft_A + matched-norm random noise (matched to the linear merge's displacement from ft_A),
# 3 noise seeds so the control is not a single random draw.
for S in 0 1 2; do
  "$PY" ./perturb_eval.py "$R/ft_A" "$R/merge_linear" "$T/noise_s$S" "$S"
  "$PY" ./mia_eval.py "$T/noise_s$S" "$CAN" "$T/mia_noise_s$S.json" "noise_s$S"
done

echo "=== DP AUDIT: ft_A vs merge_linear vs noise-matched (3 seeds) ==="
"$PY" ./dp_audit.py "$T/dp_perturb.json" \
  "$R/mia_ft_A.json" "$R/mia_merge_linear.json" \
  "$T/mia_noise_s0.json" "$T/mia_noise_s1.json" "$T/mia_noise_s2.json"
echo "=== PERTURB CONTROL DONE -> $T ==="
