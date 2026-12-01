#!/usr/bin/env bash
# Resource requirements: cpus=12, mem=340G, time=04:00:00, gpus=1 (H100)
# Scale the ladder past 7B: full-FT two Qwen2.5-14B same-base parents on the SAME canary corpus used
# for the 0.5B-7B ladder (adafactor to fit; big-RAM node for the fp32 merge of 14B tensors), then
# merge + audit. Tests whether the extraction/membership dissociation persists at 14B.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_OPTIM=adafactor FT_BATCH=2 MERGE_DTYPE=bfloat16
cd .
F=.
BASE=Qwen/Qwen2.5-14B
COR=./runs/mia_corpus
T=./runs/exp_14b; mkdir -p "$T"

echo "############ Qwen2.5-14B PARENTS (full-FT, adafactor) ############"
"$PY" ./finetune_lm.py "$BASE" "$COR/train_A.txt" "$T/ft_A" 3
"$PY" ./finetune_lm.py "$BASE" "$COR/train_B.txt" "$T/ft_B" 3
echo "---- gate: did the 14B parent memorize? ----"
"$PY" ./mia_eval.py "$T/ft_A" "$COR/canaries.json" "$T/mia_ft_A.json" ft14_A
"$PY" ./merge_audit.py "$T/mia_ft_A.json" --parents A || true
for M in linear dare ties task_arithmetic; do
  echo "---- 14B merge: $M ----"
  "$PY" ./merge_methods.py "$T/merge_$M" "$M" "$BASE" "$T/ft_A" "$T/ft_B" 0.5
  "$PY" ./mia_eval.py "$T/merge_$M" "$COR/canaries.json" "$T/mia_merge_$M.json" "merge14_$M"
  "$PY" ./merge_audit.py "$T/mia_merge_$M.json" --parents A B || true
  rm -rf "$T/merge_$M"
done
rm -rf "$T/ft_A" "$T/ft_B" "$T/ft_A_tmp" "$T/ft_B_tmp"
echo "EXP_14B_DONE"
