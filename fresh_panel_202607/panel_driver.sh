#!/usr/bin/env bash
# Explicit helper; it prints submission commands unless --submit is supplied.
set -euo pipefail

usage() {
  echo "usage: $0 prepare|train|forecast|seal|actual|analyze --run-root PATH [--prior-manifest PATH ...] [--submit]" >&2
  exit 2
}

MODE=${1:-}; shift || true
RUN_ROOT=; SUBMIT=0; PRIOR=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-root) RUN_ROOT=${2:-}; shift 2 ;;
    --prior-manifest) PRIOR+=("${2:-}"); shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    *) usage ;;
  esac
done
[ -n "$MODE" ] && [ -n "$RUN_ROOT" ] || usage
PANEL_DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON_BIN:-python3}

submit_or_print() {
  if [ "$SUBMIT" -eq 1 ]; then "$@"; else printf 'NOT SUBMITTED: '; printf '%q ' "$@"; printf '\n'; fi
}

case "$MODE" in
  prepare)
    [ "${#PRIOR[@]}" -gt 0 ] || { echo "prepare requires every --prior-manifest" >&2; exit 2; }
    cmd=("$PY" "$PANEL_DIR/build_fresh_manifests.py" --output "$RUN_ROOT/manifests")
    for p in "${PRIOR[@]}"; do cmd+=(--prior-manifest "$p"); done
    "${cmd[@]}"
    "$PY" "$PANEL_DIR/freeze_stage_a.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
    ;;
  train) for i in $(seq 0 11); do submit_or_print env RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/train_parents.sh"; done ;;
  forecast) for i in $(seq 0 5); do submit_or_print env RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/forecast_stage_b.sh"; done ;;
  seal) "$PY" "$PANEL_DIR/seal_stage_b.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR" ;;
  actual) for i in $(seq 0 5); do submit_or_print env RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/actual_eval.sh"; done ;;
  analyze) "$PY" "$PANEL_DIR/analyze_panel.py" --run-root "$RUN_ROOT" ;;
  *) usage ;;
esac
