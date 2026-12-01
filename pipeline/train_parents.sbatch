#!/usr/bin/env bash
#SBATCH --job-name=spec_parents
#SBATCH -p secondary
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-15%8
# Train the 16 round-1 specialist parents (full-FT, 3 epochs).
# Public release, sanitized from oral_swing/train_parents.sbatch:
# adjust partition/account/GRES to your cluster; point SPEC_TRAIN at the
# corpus built by pipeline/build_all_corpus.sh + add_member_reps.py.
# Upstream env (HF_HOME, cache) is set below from this repo.
#SBATCH --output=logs/spec_parent_%a.out
#SBATCH --error=logs/spec_parent_%a.err
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAN=${SPEC_TRAIN:-$REPO_ROOT/runs/spec_train}/parents_manifest.txt
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN")
read -r FAM DOM BASE TRAIN OUT <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID: $FAM/$DOM  base=$BASE -> $OUT"
if [ -f "$OUT/model.safetensors" ] || [ -f "$OUT/config.json" ]; then echo "exists, skip"; exit 0; fi
"$PY" "$REPO_ROOT/finetune_lm.py" "$BASE" "$TRAIN" "$OUT" 3 512
echo "PARENT_DONE $FAM $DOM"
