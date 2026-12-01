#!/usr/bin/env bash
# Round-3 pipeline driver: wait for 16 small-family parents -> submit run_family3
# scoring -> wait. Same sanitization + refit caveat as orchestrate2.sh.
# Public release, sanitized from oral_swing/orchestrate3.sh.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/orchestrate3.log
TR=${SPEC_TRAIN3:-$REPO_ROOT/runs/spec_train3}
RES=${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
PY=${PYTHON:-python3}
NEW4="pythia_1b gpt2_large tinyllama_11b qwen25_05b"
export CALIB_FAMS=qwen25_15b,pythia_14b,gemma2_2b,llama32_3b,pythia_1b,gpt2_large
export HELD_FAMS=llama32_1b,qwen25_3b,smollm2_17b,qwen3_17b,tinyllama_11b,qwen25_05b
export OUT_TAG=3
say(){ echo "[$(date +%m-%d_%H:%M)] $*" >> "$LOG"; }
cnt(){ local n=0; for f in $NEW4; do [ -f "$RES/$f.json" ] && n=$((n+1)); done; echo $n; }

say "=== round-3 orchestrator started ==="
while squeue -u "$USER" -h -n spec_parents3 | grep -q .; do
  D=$(ls -d $TR/*/config.json 2>/dev/null | wc -l); say "train3: $D/16 parents"; sleep 180
done
say "train3 cleared queue: $(ls -d $TR/*/config.json 2>/dev/null | wc -l)/16 parents"
cd "$SCRIPT_DIR"; sbatch run_family3.sbatch >> "$LOG" 2>&1; say "submitted run_family3"; sleep 90
while squeue -u "$USER" -h -n spec_runfam3 | grep -q .; do
  say "score3: $(cnt)/4 JSONs"; sleep 180
done
say "run_family3 cleared queue: $(cnt)/4 JSONs"
say "=== ROUND3_ORCHESTRATOR_DONE (refit step omitted: fit_and_analyze2.py not released) ==="
