#!/usr/bin/env bash
#SBATCH --job-name=spec_runfam
#SBATCH -p secondary
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-3
#SBATCH --requeue
# Score base+parents, build+score all recipe merges, compute geometry -> per-family JSON.
# N_MEMBER=128, N_OUT=800 are what ran (the 256/1000 script defaults did NOT run).
# Public release, sanitized from oral_swing/run_family.sbatch.
#SBATCH --output=logs/spec_runfam_%a.out
#SBATCH --error=logs/spec_runfam_%a.err
export N_MEMBER=128
export N_OUT=800
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export CORP=${SPEC_CORP:-$REPO_ROOT/runs/spec_corpus}
export TRAIN=${SPEC_TRAIN:-$REPO_ROOT/runs/spec_train}
FAMS=(qwen25_15b pythia_14b olmo2_1b gemma2_2b)
MODES=(calib calib heldout heldout)
F=${FAMS[$SLURM_ARRAY_TASK_ID]}; M=${MODES[$SLURM_ARRAY_TASK_ID]}
cd "$REPO_ROOT"
echo "run_family $F $M"
"$PY" run_family.py "$F" "$M" ${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
