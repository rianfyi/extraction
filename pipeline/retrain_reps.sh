#!/bin/bash
# Rebuild member-repeated train files, retrain the 16 round-1 parents
# (memorization-inducing), then chain run_family. This is the step that made
# the round-1 parents the paper parents; without it a rerun silently trains
# the wrong (~0-recall) regime.
# Public release, sanitized from oral_swing/retrain_reps.sh.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-$REPO_ROOT/cache/hf}
CORP=${SPEC_CORP:-$REPO_ROOT/runs/spec_corpus}
TRAIN=${SPEC_TRAIN:-$REPO_ROOT/runs/spec_train}
RES=${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
REPS=8 CORP="$CORP" "$PY" "$SCRIPT_DIR/add_member_reps.py"
SPEC_CORP="$CORP" SPEC_TRAIN="$TRAIN" "$PY" "$SCRIPT_DIR/gen_manifest.py"
rm -rf "$TRAIN"/qwen25_15b_* "$TRAIN"/pythia_14b_* "$TRAIN"/olmo2_1b_* "$TRAIN"/gemma2_2b_*
rm -f "$RES"/*.json "$RES"/cells.jsonl "$RES"/stageB_lock.json
echo "SUBMIT pipeline/train_parents.sbatch, then pipeline/run_family.sbatch (after training completes)"
