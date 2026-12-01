#!/usr/bin/env bash
# Round-2 pipeline driver (login-node, lightweight polling): wait for the 24-parent
# training array -> submit 6-family scoring -> wait -> refit + primary analysis.
# Public release, sanitized from oral_swing/orchestrate2.sh: paths from env,
# user from $USER. NOTE: the refit step calls fit_and_analyze2.py, the 10-family
# scale-out refit, which was NOT part of the released analysis scripts; adapt to
# your analysis before running unattended.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/orchestrate2.log
TR=${SPEC_TRAIN2:-$REPO_ROOT/runs/spec_train2}
RES=${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
PY=${PYTHON:-python3}
NEW6="llama32_3b phi35_mini llama32_1b qwen25_3b smollm2_17b qwen3_17b"
say(){ echo "[$(date +%m-%d_%H:%M)] $*" >> "$LOG"; }
cnt_json(){ local n=0; for f in $NEW6; do [ -f "$RES/$f.json" ] && n=$((n+1)); done; echo $n; }

say "=== orchestrator started ==="
while squeue -u "$USER" -h -n spec_parents2 | grep -q .; do
  D=$(ls -d $TR/*/config.json 2>/dev/null | wc -l); say "train: $D/24 parents done (array still queued/running)"; sleep 180
done
D=$(ls -d $TR/*/config.json 2>/dev/null | wc -l); say "training array cleared queue: $D/24 parents present"
cd "$SCRIPT_DIR"; sbatch run_family2.sbatch >> "$LOG" 2>&1; say "submitted run_family2"
sleep 90
while squeue -u "$USER" -h -n spec_runfam2 | grep -q .; do
  say "score: $(cnt_json)/6 JSONs (array still queued/running)"; sleep 180
done
say "scoring array cleared queue: $(cnt_json)/6 JSONs present"
say "=== ORCHESTRATOR_DONE (refit step omitted: fit_and_analyze2.py not released) ==="
