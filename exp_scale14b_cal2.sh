#!/usr/bin/env bash
# Resource requirements: cpus=12, mem=340G, time=04:00:00, gpus=1 (H100)
# Properly-calibrated 14B: cover corpus + canaries at LOWER tiers (1/2/4/8) so the 14B parent lands in
# the intermediate-memorization regime (the default 1/4/32/256 over-memorizes at 14B; a canaries-only
# rebuild under-trains). Show the clean false-clear returns at 14B: extraction ->0, membership high.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_OPTIM=adafactor FT_BATCH=2 MERGE_DTYPE=bfloat16
cd .
F=.
BASE=Qwen/Qwen2.5-14B
COR=./runs/mia_corpus_lo
T=./runs/exp_14b_cal2; mkdir -p "$T"

echo "############ 14B calibrated (cover + canary tiers 1/2/4/8) ############"
"$PY" ./finetune_lm.py "$BASE" "$COR/train_A.txt" "$T/ft_A" 3
"$PY" ./finetune_lm.py "$BASE" "$COR/train_B.txt" "$T/ft_B" 3
echo "---- gate: parent memorization (want intermediate) ----"
"$PY" ./mia_eval.py "$T/ft_A" "$COR/canaries.json" "$T/mia_ft_A.json" cal2_14A
"$PY" ./merge_audit.py "$T/mia_ft_A.json" --parents A || true
for M in linear dare ties; do
  echo "---- 14B calibrated merge: $M ----"
  "$PY" ./merge_methods.py "$T/merge_$M" "$M" "$BASE" "$T/ft_A" "$T/ft_B" 0.5
  "$PY" ./mia_eval.py "$T/merge_$M" "$COR/canaries.json" "$T/mia_merge_$M.json" "cal2_merge_$M"
  "$PY" ./merge_audit.py "$T/mia_merge_$M.json" --parents A B || true
  rm -rf "$T/merge_$M"
done
rm -rf "$T/ft_A" "$T/ft_B" "$T/ft_A_tmp" "$T/ft_B_tmp"
echo "EXP_14B_CAL2_DONE"
