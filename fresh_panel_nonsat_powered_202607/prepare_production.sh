#!/usr/bin/env bash
# Build and freeze this panel only after its local preregistration is finalized.
# This script never trains, submits, scores, forecasts, or merges.
set -euo pipefail

: "${RUN_ROOT:?set RUN_ROOT to a new experiment directory}"
: "${PANEL_DIR:?set PANEL_DIR to fresh_panel_nonsat_powered_202607}"
: "${PRIOR_INVENTORY:?set PRIOR_INVENTORY to the immutable preregistered inventory}"

PYTHON_BIN=${PYTHON_BIN:-python3}
test -f "$PRIOR_INVENTORY" || { echo "prior inventory unavailable: $PRIOR_INVENTORY" >&2; exit 2; }
mkdir -p "$RUN_ROOT"
DESTINATION_INVENTORY="$RUN_ROOT/prior_inventory.json"
test ! -e "$DESTINATION_INVENTORY" || {
  echo "refusing to replace frozen prior inventory: $DESTINATION_INVENTORY" >&2
  exit 2
}

# build_fresh_manifests.py is the corpus-selection gate: it exits before
# opening a source stream unless the local preregistration is finalized and
# checksumed, with twelve unique starts and an immutable inventory count.
cp "$PRIOR_INVENTORY" "$DESTINATION_INVENTORY"
chmod a-w "$DESTINATION_INVENTORY"
"$PYTHON_BIN" "$PANEL_DIR/panel_counts.py" --panel-dir "$PANEL_DIR"
"$PYTHON_BIN" "$PANEL_DIR/build_fresh_manifests.py" \
  --output "$RUN_ROOT/manifests" \
  --panel-dir "$PANEL_DIR" \
  --prior-inventory "$DESTINATION_INVENTORY"
"$PYTHON_BIN" "$PANEL_DIR/verify_tokenizer_boundaries.py" \
  --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"

if [ "${BUILD_ONLY:-0}" = "1" ]; then
  echo "MANIFEST_AND_TOKENIZER_AUDITS_COMPLETE; Stage A deliberately not frozen"
  exit 0
fi

"$PYTHON_BIN" "$PANEL_DIR/freeze_stage_a.py" \
  --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
"$PYTHON_BIN" "$PANEL_DIR/verify_stage_a.py" \
  --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
