#!/usr/bin/env bash
# Resource requirements: cpus=4, mem=32G, time=02:00:00, gpus=1
# Task array of 36 tasks: run once per TASK_ID in 0..35.

# Stage S reads only the immutable 100-record screening split.  Confirmatory
# endpoints and every merged model remain untouched until this array is sealed.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
: "${RUN_ROOT:?set RUN_ROOT to the new non-saturated-panel run directory}"
: "${PANEL_DIR:?set PANEL_DIR to fresh_panel_nonsat_powered_202607}"
PY=${PYTHON_BIN:-python3}
export HF_HOME=${HF_HOME:-./cache/hf}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${NUM_CPUS:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=42
"$PY" "$PANEL_DIR/verify_stage_a.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
"$PY" "$PANEL_DIR/score_exposure_levels.py" \
  --run-root "$RUN_ROOT" --cell-index "$TASK_ID"
