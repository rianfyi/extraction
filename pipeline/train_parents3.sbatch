#!/usr/bin/env bash
#SBATCH --job-name=spec_parents3
#SBATCH -p secondary
#SBATCH --time=02:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-15%8
#SBATCH --requeue
# Train the 16 round-3 small-family specialist parents (<=1.1B, full-FT) -> spec_train3.
# Public release, sanitized from oral_swing/train_parents3.sbatch.
#SBATCH --output=logs/spec_parent3_%a.out
#SBATCH --error=logs/spec_parent3_%a.err
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_BATCH=4
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAN=${SPEC_TRAIN3:-$REPO_ROOT/runs/spec_train3}/parents_manifest.txt
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
read -r FAM DOM BASE TRAIN OUT <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID: $FAM/$DOM  base=$BASE -> $OUT"
if [ -f "$OUT/model.safetensors" ] || [ -f "$OUT/model.safetensors.index.json" ] || [ -f "$OUT/config.json" ]; then echo "exists, skip"; exit 0; fi
"$PY" "$REPO_ROOT/finetune_lm.py" "$BASE" "$TRAIN" "$OUT" 3 512
echo "PARENT_DONE $FAM $DOM"
