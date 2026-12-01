#!/usr/bin/env bash
# Resource requirements: cpus=12, mem=450G, time=04:00:00, gpus=1 (H100)
# Newer-architecture large-scale point: Qwen3-32B (Qwen3ForCausalLM, newer than the Qwen2.5 ladder).
# LoRA parents on the SAME canary corpus, merged (bf16 to fit host RAM) + audited.
# Requires one H100-class GPU with at least 64GB of VRAM.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_BS=1
cd .
F=.
BASE=Qwen/Qwen3-32B
COR=./runs/mia_corpus
T=./runs/exp_q3_32b; mkdir -p "$T"

echo "############ Qwen3-32B LoRA PARENTS (r=32) ############"
"$PY" ./finetune_lm_lora_big.py "$BASE" "$COR/train_A.txt" "$T/lora_A" 3 1024 32 64
"$PY" ./finetune_lm_lora_big.py "$BASE" "$COR/train_B.txt" "$T/lora_B" 3 1024 32 64
echo "---- gate: did the Qwen3-32B parent memorize? ----"
"$PY" ./mia_eval.py "$T/lora_A" "$COR/canaries.json" "$T/mia_lora_A.json" q3_lora_A
"$PY" ./merge_audit.py "$T/mia_lora_A.json" --parents A || true
for M in linear dare ties task_arithmetic; do
  echo "---- Qwen3-32B merge: $M ----"
  MERGE_DTYPE=bfloat16 "$PY" ./merge_methods.py "$T/merge_$M" "$M" "$BASE" "$T/lora_A" "$T/lora_B" 0.5
  "$PY" ./mia_eval.py "$T/merge_$M" "$COR/canaries.json" "$T/mia_merge_$M.json" "q3_merge_$M"
  "$PY" ./merge_audit.py "$T/mia_merge_$M.json" --parents A B || true
  rm -rf "$T/merge_$M"
done
rm -rf "$T/lora_A" "$T/lora_B" "$T/lora_A_tmp" "$T/lora_B_tmp"
echo "EXP_Q3_32B_DONE"
