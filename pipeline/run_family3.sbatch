#!/usr/bin/env bash
#SBATCH --job-name=spec_runfam3
#SBATCH -p secondary
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --gres=gpu:H100:1
#SBATCH --array=0-3
#SBATCH --requeue
# Score base+parents, build+score all recipe merges, geometry -> per-family JSON, for 4 round-3 families.
# Public release, sanitized from oral_swing/run_family3.sbatch.
# pythia_1b/gpt2_large -> CALIBRATION (small-scale survival); tinyllama_11b/qwen25_05b -> HELD-OUT.
#SBATCH --output=logs/spec_runfam3_%a.out
#SBATCH --error=logs/spec_runfam3_%a.err
export N_MEMBER=128
export N_OUT=800
set -euo pipefail
PY=${PYTHON:-python3}
export HF_HOME=${HF_HOME:-./cache/hf} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export CORP=${SPEC_CORP3:-$REPO_ROOT/runs/spec_corpus3}
export TRAIN=${SPEC_TRAIN3:-$REPO_ROOT/runs/spec_train3}
FAMS=(pythia_1b gpt2_large  tinyllama_11b qwen25_05b)
MODES=(calib    calib       heldout       heldout)
F=${FAMS[$SLURM_ARRAY_TASK_ID]}; M=${MODES[$SLURM_ARRAY_TASK_ID]}
cd "$REPO_ROOT"
echo "run_family $F $M"
"$PY" run_family.py "$F" "$M" ${SPEC_RESULTS:-$REPO_ROOT/runs/tl_results}
