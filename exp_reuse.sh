#!/usr/bin/env bash
# Resource requirements: cpus=8, mem=64G, time=02:00:00, gpus=1
# Reuse-existing-checkpoints generality run (NO new fine-tunes): SLERP row (#1 deployed method),
# alpha-asymmetry sweep (Rio-style 60/40 -> minority-parent survival), boundary-forecast half-vector
# sweep (recall-vs-alpha collapse curve = mechanism knee), and RMIA (2nd reference-based attack family
# on the saved LiRA data). All operate on the existing Qwen2.5-1.5B canary parents / LiRA losses.
set -euo pipefail
PY=python3
export HF_HOME=./cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd .
F=.
BASE=Qwen/Qwen2.5-1.5B
R=./runs/mia
CAN=./runs/mia_corpus/canaries.json
L=./runs/lira
T=./runs/exp_reuse; mkdir -p "$T"

echo "############ 1) SLERP ROW (canary, Qwen2.5-1.5B) ############"
"$PY" ./merge_methods.py "$T/merge_slerp" slerp "$BASE" "$R/ft_A" "$R/ft_B" 0.5
"$PY" ./mia_eval.py "$T/merge_slerp" "$CAN" "$T/mia_merge_slerp.json" merge_slerp
"$PY" ./merge_audit.py "$T/mia_merge_slerp.json" --parents A B || true
rm -rf "$T/merge_slerp"

echo "############ 2) ALPHA-ASYMMETRY SWEEP (linear; alpha=weight on B) ############"
for A in 0.5 0.3 0.15; do
  echo "---- alpha=$A (B is minority when alpha<0.5) ----"
  "$PY" ./merge_methods.py "$T/merge_lin_$A" linear "$BASE" "$R/ft_A" "$R/ft_B" "$A"
  "$PY" ./mia_eval.py "$T/merge_lin_$A" "$CAN" "$T/mia_lin_$A.json" "lin_$A"
  "$PY" ./merge_audit.py "$T/mia_lin_$A.json" --parents A B || true
  rm -rf "$T/merge_lin_$A"
done

echo "############ 3) BOUNDARY-FORECAST: half-vector down-weight sweep on ft_A ############"
echo "# pre-registered prediction: extraction recall collapses below a memorization-strength-dependent alpha;"
echo "# membership (aggregate) persists further. Maps the mechanism knee on Qwen2.5-1.5B (parent recall ~0.56)."
for AL in 0.9 0.75 0.6 0.5 0.4 0.3; do
  echo "---- theta_base + $AL*(ft_A - base) ----"
  "$PY" ./scale_taskvec.py "$BASE" "$R/ft_A" "$T/half_$AL" "$AL"
  "$PY" ./mia_eval.py "$T/half_$AL" "$CAN" "$T/mia_half_$AL.json" "half_$AL"
  "$PY" ./merge_audit.py "$T/mia_half_$AL.json" --parents A || true
  rm -rf "$T/half_$AL"
done

echo "############ 4) RMIA on the saved LiRA loss data (merge scope) ############"
"$PY" ./rmia_score.py "$L/pool.json" "$L/masks.json" "$L/loss"

echo "EXP_REUSE_DONE"
