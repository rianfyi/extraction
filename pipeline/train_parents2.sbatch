#!/usr/bin/env bash
#SBATCH --job-name=spec_parents2
#SBATCH -p secondary
#SBATCH --time=03:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-23%8
#SBATCH --requeue
# Train the 24 round-2 specialist parents (full-FT, 3 epochs) -> spec_train2.
# Public release, sanitized from oral_swing/train_parents2.sbatch.
# FT_BATCH=2: 3-3.8B full-FT needs a smaller batch to fit in 80GB.
#SBATCH --output=logs/spec_parent2_%a.out
#SBATCH --error=logs/spec_parent2_%a.err
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FT_BATCH=2                      # 3-3.8B full-FT: smaller batch keeps activations in 80GB
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAN=${SPEC_TRAIN2:-$REPO_ROOT/runs/spec_train2}/parents_manifest.txt
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
read -r FAM DOM BASE TRAIN OUT <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID: $FAM/$DOM  base=$BASE -> $OUT"
if [ -f "$OUT/model.safetensors" ] || [ -f "$OUT/model.safetensors.index.json" ] || [ -f "$OUT/config.json" ]; then echo "exists, skip"; exit 0; fi
"$PY" "$REPO_ROOT/finetune_lm.py" "$BASE" "$TRAIN" "$OUT" 3 512
echo "PARENT_DONE $FAM $DOM"
