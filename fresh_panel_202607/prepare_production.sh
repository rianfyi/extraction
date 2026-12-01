#!/usr/bin/env bash
# Build the production manifests from the preregistered source, audit overlap
# against every earlier natural-document corpus, and freeze Stage A.
set -euo pipefail

: "${RUN_ROOT:?set RUN_ROOT to the new experiment directory}"
: "${PANEL_DIR:?set PANEL_DIR to fresh_panel_202607}"
: "${FAILED_QC_ROOT:?set FAILED_QC_ROOT to the preserved v1 QC directory}"

PYTHON_BIN=${PYTHON_BIN:-python3}
: "${RUNS_ROOT:?set RUNS_ROOT to the directory containing all prior natural-document runs}"

prior_roots=(
  "$RUNS_ROOT/doc_corpus"
  "$RUNS_ROOT/doc_corpus_s1"
  "$RUNS_ROOT/doc_corpus_s2"
  "$RUNS_ROOT/spec_corpus"
  "$RUNS_ROOT/spec_corpus2"
  "$RUNS_ROOT/spec_corpus3"
  "$RUNS_ROOT/spec_corpus4"
  "$RUNS_ROOT/spec_smoke"
)

prior_manifests=()
for root in "${prior_roots[@]}"; do
  while IFS= read -r path; do
    prior_manifests+=("$path")
  done < <(
    find "$root" -type f \
      \( -name canaries.json -o -name "*.jsonl" \) \
      -print 2>/dev/null | sort
  )
done

if [ "${#prior_manifests[@]}" -lt 155 ]; then
  echo "expected at least 155 prior natural-document manifests, found ${#prior_manifests[@]}" >&2
  exit 1
fi

command=(
  "$PYTHON_BIN" "$PANEL_DIR/build_fresh_manifests.py"
  --output "$RUN_ROOT/manifests"
  --panel-dir "$PANEL_DIR"
)
for path in "${prior_manifests[@]}"; do
  command+=(--prior-manifest "$path")
done

"${command[@]}"
"$PYTHON_BIN" "$PANEL_DIR/freeze_stage_a.py" \
  --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR" \
  --failed-qc-root "$FAILED_QC_ROOT"
"$PYTHON_BIN" "$PANEL_DIR/verify_stage_a.py" \
  --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
