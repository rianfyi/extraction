#!/bin/bash
# Build all 4 specialist domain corpora sequentially on a machine with internet
# access (compute nodes without it cannot stream the HF datasets).
# Public release, sanitized from oral_swing/build_all_corpus.sh:
# paths come from $SPEC_CORP / $HF_HOME / $HF_DATASETS_CACHE / $PYTHON.
# Adjust the #SBATCH lines in pipeline/train_parents.sbatch to your cluster.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PY=${PYTHON:-python3}
# Fixed hash seed: build_specialist_corpus.py dedups with hash(); the original runs left it unset (non-reproducible).
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export HF_HOME=${HF_HOME:-$REPO_ROOT/cache/hf}
export HF_HUB_OFFLINE=0
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
export TOKENIZERS_PARALLELISM=false
OUT=${SPEC_CORP:-$REPO_ROOT/runs/spec_corpus}
for D in biomed cs legal news; do
  echo "==== BUILD_$D $(date +%H:%M:%S) ===="
  "$PY" "$SCRIPT_DIR/build_specialist_corpus.py" "$OUT" "$D" || echo "FAILED_$D"
done
echo "ALL_CORPUS_DONE $(date +%H:%M:%S)"
"$PY" "$SCRIPT_DIR/gen_manifest.py"
echo "Next: submit pipeline/train_parents.sbatch, then pipeline/run_family.sbatch"
