#!/usr/bin/env bash
# Resource requirements: cpus=16, mem=1100G, time=22:00:00, gpus=4 (H200)
# 72B scale capstone: Qwen2.5-72B (only ungated 72B). LoRA parents with the frozen base SHARDED across
# 4 H200 (LORA_DEVICE_MAP=auto; no bitsandbytes), bf16 merge (3x72B ~432GB host RAM), sharded audit
# (MIA_DEVICE_MAP=auto). Linear + TIES only, to bound the cost of loading 72B checkpoints per merge.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LORA_DEVICE_MAP=auto FT_BS=1
cd .
F=.
BASE=Qwen/Qwen2.5-72B
COR=./runs/mia_corpus
T=./runs/exp_72b; mkdir -p "$T"

echo "############ Qwen2.5-72B LoRA PARENTS (r=32, base sharded across 4 H200) ############"
"$PY" ./finetune_lm_lora_big.py "$BASE" "$COR/train_A.txt" "$T/lora_A" 3 1024 32 64
"$PY" ./finetune_lm_lora_big.py "$BASE" "$COR/train_B.txt" "$T/lora_B" 3 1024 32 64
echo "---- gate: did the 72B parent memorize? ----"
MIA_DEVICE_MAP=auto "$PY" ./mia_eval.py "$T/lora_A" "$COR/canaries.json" "$T/mia_lora_A.json" q72_lora_A
"$PY" ./merge_audit.py "$T/mia_lora_A.json" --parents A || true
for M in linear ties; do
  echo "---- Qwen2.5-72B merge: $M ----"
  MERGE_DTYPE=bfloat16 "$PY" ./merge_methods.py "$T/merge_$M" "$M" "$BASE" "$T/lora_A" "$T/lora_B" 0.5
  MIA_DEVICE_MAP=auto "$PY" ./mia_eval.py "$T/merge_$M" "$COR/canaries.json" "$T/mia_merge_$M.json" "q72_merge_$M"
  "$PY" ./merge_audit.py "$T/mia_merge_$M.json" --parents A B || true
  rm -rf "$T/merge_$M"
done
rm -rf "$T/lora_A" "$T/lora_B" "$T/lora_A_tmp" "$T/lora_B_tmp"
echo "EXP_72B_DONE"
