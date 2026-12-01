#!/usr/bin/env bash
# Resource requirements: cpus=4, mem=32G, time=02:00:00, gpus=1
# Task array of 72 tasks: run once per TASK_ID in 0..71.

# Default array for this frozen spec: 72 parents = 12 blocks x 3 exposures x A/B.
# panel_driver.sh derives and overrides this bound from panel_spec.json.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
: "${RUN_ROOT:?set RUN_ROOT to a new fresh-panel run directory}"
: "${PANEL_DIR:?set PANEL_DIR to fresh_panel_nonsat_powered_202607}"
test -f "$RUN_ROOT/stage_a_lock.json" || { echo "Stage-A lock missing" >&2; exit 2; }
PY=${PYTHON_BIN:-python3}
export HF_HOME=${HF_HOME:-./cache/hf}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${NUM_CPUS:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=42
export FT_BATCH=4 FT_OPTIM=adamw_torch
"$PY" "$PANEL_DIR/verify_stage_a.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
LINE=$(sed -n "$((TASK_ID + 1))p" "$RUN_ROOT/manifests/parents.tsv")
IFS=$'\t' read -r CELL PAIR FAMILY BASE REVISION REPEAT TRAIN_SEED SOURCE TRAIN OUT <<< "$LINE"
test -n "$OUT" || { echo "manifest row missing for task $TASK_ID" >&2; exit 2; }
test ! -e "$OUT" || { echo "refusing to reuse checkpoint path $OUT" >&2; exit 2; }
BASE_CACHE="$HF_HOME/hub/models--${BASE//\//--}/snapshots/$REVISION"
test -d "$BASE_CACHE" || { echo "frozen revision missing from offline cache: $BASE_CACHE" >&2; exit 2; }
echo "TRAIN cell=$CELL pair=$PAIR family=$FAMILY repeat=$REPEAT source=$SOURCE seed=$TRAIN_SEED base=$BASE revision=$REVISION"
"$PY" "$PANEL_DIR/finetune_lm.py" "$BASE_CACHE" "$TRAIN" "$OUT" 3 512 --seed "$TRAIN_SEED"
echo "PARENT_DONE $CELL $SOURCE"
