#!/usr/bin/env bash
#SBATCH --job-name=spec_runfam2
#SBATCH -p secondary
#SBATCH --time=03:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-5
#SBATCH --requeue
# Score base+parents, build+score all recipe merges, geometry -> per-family JSON, for 6 round-2 families.
# Public release, sanitized from oral_swing/run_family2.sbatch.
# Pre-committed family split: llama32_3b/phi35_mini -> CALIBRATION (CALIB recipes span beta 0.25-0.8);
# llama32_1b/qwen25_3b/smollm2_17b/qwen3_17b -> HELD-OUT (HELD recipes).
#SBATCH --output=logs/spec_runfam2_%a.out
#SBATCH --error=logs/spec_runfam2_%a.err
export N_MEMBER=128
export N_OUT=800
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export CORP=${SPEC_CORP2:-$REPO_ROOT/runs/spec_corpus2}
export TRAIN=${SPEC_TRAIN2:-$REPO_ROOT/runs/spec_train2}
FAMS=(llama32_3b phi35_mini  llama32_1b qwen25_3b smollm2_17b qwen3_17b)
MODES=(calib     calib       heldout    heldout   heldout     heldout)
F=${FAMS[$SLURM_ARRAY_TASK_ID]}; M=${MODES[$SLURM_ARRAY_TASK_ID]}
cd "$REPO_ROOT"
echo "run_family $F $M"
"$PY" run_family.py "$F" "$M" ${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
