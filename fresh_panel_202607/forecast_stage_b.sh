#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=110G, time=04:00:00, gpus=1 (H100)
# Task array of 6 tasks: run once per TASK_ID in 0..5.

# Endpoint-only forecasts.  No base model or merge code is invoked here.
set -euo pipefail
: "${TASK_ID:?set TASK_ID to one index in the range documented above}"
: "${RUN_ROOT:?set RUN_ROOT}"
: "${PANEL_DIR:?set PANEL_DIR}"
PY=${PYTHON_BIN:-python3}
export HF_HOME=${HF_HOME:-"$PWD/.cache/huggingface"}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" "$PANEL_DIR/forecast_stage_b.py" --run-root "$RUN_ROOT" --pair-index "$TASK_ID"
