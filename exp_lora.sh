#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=64G, time=05:00:00, gpus=1
# LoRA generality check (the most common real-world merge type; paper's own "most direct next
# robustness check"). LoRA-fine-tune both parents on the SAME corpora the full-FT parents used, so
# fine-tuning METHOD is the only variable, then merge_and_unload -> the existing merge/audit pipeline
# runs unchanged. r=32 (realistic LoRA rank). Tests canary + real-doc regimes.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
COR=./runs/mia_corpus
DOC=./runs/doc_corpus
T=./runs/exp_lora; mkdir -p "$T"

echo "############ LoRA CANARY PARENTS (r=32) ############"
"$PY" ./finetune_lm_lora.py "$BASE" "$COR/train_A.txt" "$T/lora_A" 3 1024 32 64
"$PY" ./finetune_lm_lora.py "$BASE" "$COR/train_B.txt" "$T/lora_B" 3 1024 32 64
echo "---- gate: did the LoRA parent memorize its canaries? ----"
"$PY" ./mia_eval.py "$T/lora_A" "$COR/canaries.json" "$T/mia_lora_A.json" lora_A
"$PY" ./merge_audit.py "$T/mia_lora_A.json" --parents A || true
for M in linear dare ties task_arithmetic; do
  echo "---- canary LoRA merge: $M ----"
  "$PY" ./merge_methods.py "$T/merge_$M" "$M" "$BASE" "$T/lora_A" "$T/lora_B" 0.5
  "$PY" ./mia_eval.py "$T/merge_$M" "$COR/canaries.json" "$T/mia_merge_$M.json" "lora_merge_$M"
  "$PY" ./merge_audit.py "$T/mia_merge_$M.json" --parents A B || true
  rm -rf "$T/merge_$M"
done
rm -rf "$T/lora_A" "$T/lora_B" "$T/lora_A_tmp" "$T/lora_B_tmp"

echo "############ LoRA REAL-DOC PARENTS (r=32) ############"
"$PY" ./finetune_lm_lora.py "$BASE" "$DOC/train_A.txt" "$T/dlora_A" 3 1024 32 64
"$PY" ./finetune_lm_lora.py "$BASE" "$DOC/train_B.txt" "$T/dlora_B" 3 1024 32 64
echo "---- gate: did the LoRA real-doc parent memorize? ----"
"$PY" ./mia_eval.py "$T/dlora_A" "$DOC/canaries.json" "$T/mia_dlora_A.json" dlora_A
"$PY" ./merge_audit.py "$T/mia_dlora_A.json" --parents A || true
for M in linear dare ties; do
  echo "---- real-doc LoRA merge: $M ----"
  "$PY" ./merge_methods.py "$T/dmerge_$M" "$M" "$BASE" "$T/dlora_A" "$T/dlora_B" 0.5
  "$PY" ./mia_eval.py "$T/dmerge_$M" "$DOC/canaries.json" "$T/mia_dmerge_$M.json" "dlora_dmerge_$M"
  "$PY" ./merge_audit.py "$T/mia_dmerge_$M.json" --parents A B || true
  rm -rf "$T/dmerge_$M"
done
rm -rf "$T/dlora_A" "$T/dlora_B" "$T/dlora_A_tmp" "$T/dlora_B_tmp"
echo "EXP_LORA_DONE"
