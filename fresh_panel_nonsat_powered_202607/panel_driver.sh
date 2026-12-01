#!/usr/bin/env bash
# Explicit workflow helper. GPU modes print commands unless --submit is given.
set -euo pipefail

usage() {
  echo "usage: $0 prepare|train|screen|seal-screen|forecast|seal-forecast|actual|analyze --run-root PATH [--submit]" >&2
  exit 2
}

MODE=${1:-}
shift || true
RUN_ROOT=
SUBMIT=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-root) RUN_ROOT=${2:-}; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    *) usage ;;
  esac
done
[ -n "$MODE" ] && [ -n "$RUN_ROOT" ] || usage
PANEL_DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON_BIN:-python3}

submit_or_print() {
  if [ "$SUBMIT" -eq 1 ]; then
    "$@"
  else
    printf 'NOT SUBMITTED: '
    printf '%q ' "$@"
    printf '\n'
  fi
}

array_end() {
  local field=$1 count
  count=$("$PY" "$PANEL_DIR/panel_counts.py" --panel-dir "$PANEL_DIR" --field "$field")
  [ "$count" -gt 0 ] || { echo "non-positive $field: $count" >&2; exit 2; }
  echo $((count - 1))
}

submit_array_or_print() {
  local field=$1 script=$2 end i
  end=$(array_end "$field")
  # One invocation per task index.  Replace this sequential loop with a parallel
  # launcher if desired; the tasks are independent.
  for i in $(seq 0 "$end"); do
    submit_or_print env RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" \
      "$PANEL_DIR/$script"
  done
}

case "$MODE" in
  prepare)
    : "${PRIOR_INVENTORY:?set immutable preregistered prior inventory}"
    env RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" PYTHON_BIN="$PY" \
      PRIOR_INVENTORY="$PRIOR_INVENTORY" bash "$PANEL_DIR/prepare_production.sh"
    ;;
  train) submit_array_or_print parent_count train_parents.sh ;;
  screen) submit_array_or_print cell_count score_stage_s.sh ;;
  seal-screen) "$PY" "$PANEL_DIR/freeze_level_selection.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR" ;;
  forecast) submit_array_or_print cell_count forecast_stage_b.sh ;;
  seal-forecast) "$PY" "$PANEL_DIR/seal_stage_b.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR" ;;
  actual) submit_array_or_print cell_count actual_eval.sh ;;
  analyze) "$PY" "$PANEL_DIR/analyze_panel.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR" ;;
  *) usage ;;
esac
