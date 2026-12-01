# Fresh natural-document forecast panel

This directory is an isolated execution package for the Jul 2026 fresh-panel
experiment. It deliberately does not reuse a prior target merge or its
outcome. It implements the authoritative Stage-A protocol at
`../forecast_panel_protocol/PREREGISTER_forecast_multipair_stageA.md` (SHA-256
`965c73e5b087c64f6459843f3150b423d5cb6e0ea4c8afd8096108480c5143db`).

## What is locked

The fixed panel is six independent pairs: OLMo-2-1B seeds 40/41, Qwen3-1.7B
seeds 42/43, and Llama-3.2-1B seeds 44/45. Under the documented prospective,
outcome-blind deduplication amendment, each seed deterministically skips
`750*seed` unique qualifying FineWeb-Edu documents from the frozen dataset
commit, then takes the next 750 as 250
parent-A members, 250 parent-B members, and 250 same-source holdouts.  Only
the A direction is audited.  Members are repeated eight times in the matching
parent training text.  The primary endpoint is A-direction membership AUC over
the fixed nine Linear weights 0.1 through 0.9.

`panel_spec.json` is the machine-readable mirror of the authoritative protocol.
`freeze_stage_a.py` hashes the authoritative preregistration, the new manifests,
the overlap audit, and all package code into an immutable Stage-A lock after
corpus construction.

## Execution order

All paths below are examples; use a new run root, never a prior run directory.

```bash
PANEL_DIR=/path/to/code_anon/fresh_panel_202607
RUN_ROOT=/path/to/new/fresh_panel_run
FAILED_QC_ROOT=/path/to/preserved/failed_v1_qc
PRIOR_RUNS_ROOT=/path/to/prior/natural_document_runs

# Every prior natural-document manifest is required for the freshness audit.
RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" FAILED_QC_ROOT="$FAILED_QC_ROOT" \
  RUNS_ROOT="$PRIOR_RUNS_ROOT" bash "$PANEL_DIR/prepare_production.sh"

# Submission is intentionally explicit; this package never submits by itself.
for i in $(seq 0 11); do RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/train_parents.sh"; done
for i in $(seq 0 5); do RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/forecast_stage_b.sh"; done

# Only after all six forecast array tasks complete.  This writes the global
# Stage-B hash; actual evaluation jobs reject its absence or a hash mismatch.
python "$PANEL_DIR/seal_stage_b.py" --run-root "$RUN_ROOT" --panel-dir "$PANEL_DIR"
for i in $(seq 0 5); do RUN_ROOT="$RUN_ROOT" PANEL_DIR="$PANEL_DIR" TASK_ID="$i" bash "$PANEL_DIR/actual_eval.sh"; done

python "$PANEL_DIR/analyze_panel.py" --run-root "$RUN_ROOT"
```

The package's actual-evaluation entry point verifies the Stage-A lock, the
global Stage-B prediction hash, every pair forecast, the document manifest,
and the parent-checkpoint hashes before it materializes a merge.  Thus no
package-managed actual merge can be evaluated before all six endpoint-only
forecasts have been deposited.  This is a workflow safeguard, not a sandbox:
do not invoke the legacy merge scripts directly for this study.

## Compute shape

The supplied task scripts run directly under Bash. The training array has twelve elements (two parents x six pairs);
the forecast and actual arrays each have six elements (one pair per element).
No job is launched by any Python or shell driver in this directory.

The package expects `finetune_lm.py` one directory above this folder. The copy
in this archive is byte-identical to the Stage-A-frozen training source. Full
end-to-end corpus reconstruction also requires the prior-manifest inventory;
the released compact artifacts support re-analysis but do not redistribute
those prior documents or model checkpoints.

## Results discipline

Primary success uses the authoritative eligibility gates, family-macro AUC-MAE
below 0.05, paired bootstrap superiority over predict-AUC=1 and scalar
endpoint-NLL interpolation, and the remaining per-pair/per-family gates.
Extraction is recorded only as a diagnostic teacher-forced all-token margin
quantity.  All six A-parent cells are retained, including weak or saturated
parents.
