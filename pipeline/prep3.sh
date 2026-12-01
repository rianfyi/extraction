#!/usr/bin/env bash
# Round-3 prep chain (login node): wait downloads + corpus3 -> member-reps ->
# manifest -> submit training array -> launch orchestrate3.sh.
# Public release, sanitized from oral_swing/prep3.sh.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/prep3.log
PY=${PYTHON:-python3}
CORP=${SPEC_CORP3:-$REPO_ROOT/runs/spec_corpus3}
say(){ echo "[$(date +%m-%d_%H:%M)] $*" >> "$LOG"; }
cd "$SCRIPT_DIR"
say "=== prep3 started; waiting for downloads + corpus3 ==="
while ! grep -q DL_ROUND3_DONE "$LOG_DIR/dl_round3.log" 2>/dev/null; do sleep 30; done
say "downloads done: $(grep -c '^OK' "$LOG_DIR/dl_round3.log") ok, $(grep -c '^FAIL' "$LOG_DIR/dl_round3.log") fail"
while [ "$(grep -l 'DONE ->' "$LOG_DIR"/corpus3_*.log 2>/dev/null | wc -l)" -lt 4 ]; do sleep 30; done
say "corpus3 done (4 domains)"
FAMILIES=pythia_1b,gpt2_large,tinyllama_11b,qwen25_05b CORP=$CORP REPS=8 PYTHONPATH= "$PY" add_member_reps.py >> "$LOG" 2>&1
SPEC_CORP3=$CORP PYTHONPATH= "$PY" gen_manifest3.py >> "$LOG" 2>&1
say "member-reps + manifest done; submitting train_parents3"
sbatch train_parents3.sbatch >> "$LOG" 2>&1
sleep 10
setsid bash orchestrate3.sh </dev/null >/dev/null 2>&1 &
say "orchestrate3 launched"
