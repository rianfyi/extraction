#!/usr/bin/env bash
# Download the 4 round-3 small base models (login node, needs internet).
# Public release, sanitized from oral_swing/dl_round3.sh.
# NOTE: meta-llama/gemma gated models additionally require an HF access token
# (export HF_TOKEN=...); the four models below are ungated.
set -u
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG_DIR=${LOG_DIR:-$REPO_ROOT/logs}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/dl_round3.log
"$PY" - > "$LOG" 2>&1 <<'PY'
from huggingface_hub import snapshot_download
for m in ["EleutherAI/pythia-1b", "openai-community/gpt2-large", "TinyLlama/TinyLlama_v1.1", "Qwen/Qwen2.5-0.5B"]:
    try:
        p = snapshot_download(m); print("OK", m, flush=True)
    except Exception as e:
        print("FAIL", m, repr(e)[:200], flush=True)
print("DL_ROUND3_DONE", flush=True)
PY
echo "dl_round3 finished -> $LOG"
