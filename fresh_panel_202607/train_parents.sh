#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=110G, time=04:00:00, gpus=1 (H100)
# Task array of 12 tasks: run once per TASK_ID in 0..11.

# Twelve immutable parent-training tasks (six pairs x A/B).  This file submits
# exactly one task; panel_driver.sh or the operator must invoke it once per TASK_ID.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
: "${RUN_ROOT:?set RUN_ROOT to a new fresh-panel run directory}"
: "${PANEL_DIR:?set PANEL_DIR to the copied fresh_panel_202607 directory}"
test -f "$RUN_ROOT/stage_a_lock.json" || { echo "Stage-A lock missing" >&2; exit 2; }
PY=${PYTHON_BIN:-python3}
export HF_HOME=${HF_HOME:-"$PWD/.cache/huggingface"}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${NUM_CPUS:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=42
export FT_BATCH=4 FT_OPTIM=adamw_torch
"$PY" "$PANEL_DIR/verify_stage_a.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
LINE=$(sed -n "$((TASK_ID + 1))p" "$RUN_ROOT/manifests/parents.tsv")
IFS=$'\t' read -r PAIR FAMILY BASE REVISION SOURCE TRAIN OUT <<< "$LINE"
test -n "$OUT" || { echo "manifest row missing for task $TASK_ID" >&2; exit 2; }
test ! -e "$OUT" || { echo "refusing to reuse checkpoint path $OUT" >&2; exit 2; }
BASE_CACHE="$HF_HOME/hub/models--${BASE//\//--}/snapshots/$REVISION"
test -d "$BASE_CACHE" || { echo "frozen revision missing from offline cache: $BASE_CACHE" >&2; exit 2; }
echo "TRAIN pair=$PAIR family=$FAMILY source=$SOURCE base=$BASE revision=$REVISION"
"$PY" "$PANEL_DIR/../finetune_lm.py" "$BASE_CACHE" "$TRAIN" "$OUT" 3 512
echo "PARENT_DONE $PAIR $SOURCE"
