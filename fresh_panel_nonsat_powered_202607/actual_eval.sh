#!/usr/bin/env bash
# Resource requirements: cpus=4, mem=32G, time=04:00:00, gpus=1
# Task array of 36 tasks: run once per TASK_ID in 0..35.

# Each task evaluates all nine weights for one exposure cell. The default is
# 36 cells; panel_driver.sh derives the bound from the spec. The
# Python guard hard-fails before any base/parent load or merge unless Stage A,
# the all-cell Stage-S lock, and the all-cell Stage-B seal are intact.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
: "${RUN_ROOT:?set RUN_ROOT}"
: "${PANEL_DIR:?set PANEL_DIR}"
test -f "$RUN_ROOT/stage_b/stage_b_lock.json" || { echo "ACTUAL_EVALUATION_BLOCKED: Stage-B lock missing" >&2; exit 2; }
PY=${PYTHON_BIN:-python3}
export HF_HOME=${HF_HOME:-./cache/hf}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${NUM_CPUS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" "$PANEL_DIR/evaluate_after_stage_b.py" --run-root "$RUN_ROOT" --cell-index "$TASK_ID"
