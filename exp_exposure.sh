#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=64G, time=03:00:00, gpus=1
# Secret-Sharer EXPOSURE demo (inference-only; reuses the existing Qwen2.5-1.5B canary parents):
# per-canary rank/exposure canary audit + token-length-aware greedy/beam/best-of-8 sampling
# extraction on parent_A, the Linear merge, and the alpha=0.5 half-vector. Shows a single-model
# rank/exposure canary audit still FIRES on a merge whose greedy verbatim extraction reads ~0,
# and tests whether stronger decoding recovers what greedy misses.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
R=./runs/mia
CAN=./runs/mia_corpus/canaries.json
T=./runs/exp_exposure; mkdir -p "$T"

echo "############ build Linear merge + alpha=0.5 half-vector ############"
"$PY" ./merge_methods.py "$T/merge_linear" linear "$BASE" "$R/ft_A" "$R/ft_B" 0.5
"$PY" ./merge_methods.py "$T/half_0.5" linear "$BASE" "$R/ft_A" "$BASE" 0.5

echo "############ exposure + multi-decoding extraction ############"
"$PY" ./exposure_score.py "$R/ft_A"         "$CAN" "$T/expo_parentA.json" parentA
"$PY" ./exposure_score.py "$T/merge_linear" "$CAN" "$T/expo_merge.json"    merge_linear
"$PY" ./exposure_score.py "$T/half_0.5"     "$CAN" "$T/expo_half.json"     half_0.5

rm -rf "$T/merge_linear" "$T/half_0.5"
echo "EXP_EXPOSURE_DONE"
