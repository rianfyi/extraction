#!/usr/bin/env bash
# Resource requirements: cpus=12, mem=340G, time=04:00:00, gpus=1 (H100)
# Calibrated 14B: the fixed reps 1/4/32/256 over-memorize at 14B (extraction not laundered). Hold the
# parent in the intermediate-memorization regime by lowering canary exposure (uniform rep 8, then 4) on
# the SAME canaries, and show the clean false-clear returns at scale (extraction ->0, membership high).
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_OPTIM=adafactor FT_BATCH=2 MERGE_DTYPE=bfloat16
cd .
F=.
BASE=Qwen/Qwen2.5-14B
SRC=./runs/mia_corpus/canaries.json
T=./runs/exp_14b_cal; mkdir -p "$T"

for REP in 8 4; do
  echo "############ 14B calibrated: uniform rep=$REP ############"
  C="$T/can_rep$REP"
  "$PY" ./reassemble_rep.py "$SRC" "$C" "$REP"
  "$PY" ./finetune_lm.py "$BASE" "$C/train_A.txt" "$T/ftA_$REP" 3
  "$PY" ./finetune_lm.py "$BASE" "$C/train_B.txt" "$T/ftB_$REP" 3
  echo "---- gate rep=$REP ----"
  "$PY" ./mia_eval.py "$T/ftA_$REP" "$C/canaries.json" "$T/mia_ftA_$REP.json" "cal14A_rep$REP"
  "$PY" ./merge_audit.py "$T/mia_ftA_$REP.json" --parents A || true
  echo "---- 14B rep=$REP merge: linear ----"
  "$PY" ./merge_methods.py "$T/m_lin_$REP" linear "$BASE" "$T/ftA_$REP" "$T/ftB_$REP" 0.5
  "$PY" ./mia_eval.py "$T/m_lin_$REP" "$C/canaries.json" "$T/mia_m_lin_$REP.json" "cal14_rep${REP}_linear"
  "$PY" ./merge_audit.py "$T/mia_m_lin_$REP.json" --parents A B || true
  rm -rf "$T/m_lin_$REP" "$T/ftA_$REP" "$T/ftB_$REP" "$T/ftA_${REP}_tmp" "$T/ftB_${REP}_tmp"
done
echo "EXP_14B_CAL_DONE"
