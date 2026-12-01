# Fresh six-pair natural-document forecast panel

This directory contains the compact audit trail for the prospectively amended,
outcome-blind panel registered in
`../forecast_panel_protocol/PREREGISTER_forecast_multipair_stageA.md`. The exact-document deduplication
amendment and the permanently excluded first corpus draw are recorded in
`../forecast_panel_protocol/AMENDMENT_forecast_multipair_stageA_dedup.md` and
`../forecast_panel_protocol/FAILED_STAGE_A_QC_v1.md`.

## Registered membership result

All six independent parent pairs were eligible, representing two pairs each
from OLMo-2-1B, Qwen3-1.7B, and Llama-3.2-1B. Every frozen primary gate passed:

- family-macro full-logit AUC-MAE: **0.015292**;
- scalar endpoint-NLL AUC-MAE: **0.040636**;
- fixed AUC=1 predictor MAE: **0.092410**;
- one-sided hierarchical-bootstrap upper 95% bound for full minus scalar:
  **-0.017480**;
- corresponding bound for full minus fixed-1: **-0.044690**;
- full-logit transport beat scalar-NLL in **6/6** independent pairs; and
- the largest family-mean full-logit MAE was **0.015932**.

All six parent-A endpoint AUCs exceeded 0.95. The separately registered
non-saturated-value gate was therefore unavailable and is recorded as failed;
this panel establishes replicated cross-family prospective forecasting, not a
new non-saturated value-tracking result.

## Secondary extraction result

The affine margin extraction diagnostic remains secondary and did not show
uniform generality. Its per-pair MAE ranged from 0.000889 to 0.037778, but the
registered conservative-direction count ranged from 2/9 to 8/9. These outcomes
do not alter the membership primary endpoint.

## Integrity notes

The Stage-A corpus lock preceded all parent training. The Stage-B lock and all
endpoint-only predictions preceded every target-merge construction or forward
pass. The first registered-analysis invocation failed before producing metrics
because one JSON weight key was addressed as a float rather than a string. The
original analysis source and failed log are preserved under
`../analysis_repair/`; a separate mechanical repair cast the first weight to a
string and used that key for both initial A and holdout lookups. The repaired
program was then run once with unchanged data, formulas, decision rules,
bootstrap seed, and inputs.

`stage_a_lock.json`, `overlap_audit.json`, `stage_b_lock.json`, and
`stage_b_predictions.json` preserve the two-stage deposit. `actual/` contains
all six observed nine-weight curves, and
`analysis/registered_analysis.json` contains the complete registered decision.
`ORIGINAL_SHA256SUMS` in the archive root records the hashes of the
authoritative unsanitized artifacts. `RELEASE_SHA256SUMS` authenticates the
sanitized release copies; path-only sanitization necessarily changes some
artifact bytes.
