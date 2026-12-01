#!/usr/bin/env bash
# Build specialist corpora for the 6 round-2 families (disjoint members + fresh
# OUT pool) into spec_corpus2. Login-node only (HF streaming needs internet).
# Public release, sanitized from oral_swing/build_corpus2.sh.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PY=${PYTHON:-python3}
# Fixed hash seed: build_specialist_corpus.py dedups with hash(); the original runs left it unset (non-reproducible).
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export HF_HOME=${HF_HOME:-$REPO_ROOT/cache/hf}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE            # streaming datasets need network
export TOKENIZERS_PARALLELISM=false
export FAMILIES=llama32_1b,llama32_3b,qwen25_3b,smollm2_17b,phi35_mini,qwen3_17b
CORP=${SPEC_CORP2:-$REPO_ROOT/runs/spec_corpus2}
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"
for D in biomed cs legal news; do
  nohup nice -n 15 "$PY" build_specialist_corpus.py "$CORP" "$D" > "$LOG_DIR/corpus2_$D.log" 2>&1 &
  echo "launched $D pid $!"
done
echo "CORPUS2_LAUNCHED all 4 domains -> $CORP"
