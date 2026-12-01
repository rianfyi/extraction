#!/usr/bin/env bash
# Build specialist corpora for the 4 round-3 small families -> spec_corpus3.
# Public release, sanitized from oral_swing/build_corpus3.sh.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PY=${PYTHON:-python3}
# Fixed hash seed: build_specialist_corpus.py dedups with hash(); the original runs left it unset (non-reproducible).
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export HF_HOME=${HF_HOME:-$REPO_ROOT/cache/hf}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export TOKENIZERS_PARALLELISM=false
export FAMILIES=pythia_1b,gpt2_large,tinyllama_11b,qwen25_05b
CORP=${SPEC_CORP3:-$REPO_ROOT/runs/spec_corpus3}
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"
for D in biomed cs legal news; do
  nohup nice -n 15 "$PY" build_specialist_corpus.py "$CORP" "$D" > "$LOG_DIR/corpus3_$D.log" 2>&1 &
  echo "launched $D pid $!"
done
echo "CORPUS3_LAUNCHED all 4 domains -> $CORP"
