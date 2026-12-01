#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=100G, time=01:00:00, gpus=1
# 0.5*tau_A control (Qwen2.5-1.5B canary): scale the parent's OWN update by 0.5 (no B content),
# audit extraction+membership, and DP-compare vs ft_A and the real linear merge.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
R=./runs/mia
CAN=./runs/mia_corpus/canaries.json
T=./runs/halfctrl; mkdir -p "$T"

"$PY" ./scale_taskvec.py "$BASE" "$R/ft_A" "$T/half_A" 0.5
"$PY" ./mia_eval.py "$T/half_A" "$CAN" "$T/mia_half_A.json" half_A
echo "=== DP: ft_A vs merge_linear vs 0.5*tau_A ==="
"$PY" ./dp_audit.py "$T/dp_half.json" "$R/mia_ft_A.json" "$R/mia_merge_linear.json" "$T/mia_half_A.json"
rm -rf "$T/half_A"
echo "=== HALF CONTROL DONE -> $T ==="
