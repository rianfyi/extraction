# Preregistration Addendum — Scale-Out (family-coverage fix)

**Status at deposit:** the 4-family decisive run is complete and FALSIFIED (family-macro BA 0.44).
The 24 new-family parents are training; **no new-family forecast or held-out label exists yet.** This
addendum pre-commits the scale-out family split and inclusion criterion before any of that data is
observed. It amends `PREREGISTER_transport_law.md` (sha256 dff81d0277e8927bd7f099184343cf7012e68bd04a5ed9af63194ab642d79a2e); the endpoint, the 4-parameter law, and the success/falsification gates are UNCHANGED.

## Why (diagnosis of the 4-family falsification — from EXISTING data, no new fitting)
Measured parent self-recall (verbatim greedy exact) by family:
- olmo2_1b: 0.00–0.02  (memorized ~nothing — degenerate; nothing to transport)
- qwen25_15b: 0.29–0.45 ; pythia_14b: 0.34–0.55  (intermediate)
- gemma2_2b: 0.93–0.96  (saturated)

The 4-family run fit the law on the two INTERMEDIATE families and tested on the two DEGENERATE
EXTREMES (a family that never memorizes → only trivial negatives; a family that saturates). A
predictor bake-off on the existing held-out family (gemma) shows the law **captures the
recipe-dilution ORDERING of membership survival out-of-family (Spearman 0.85)** but **under-predicts
the LEVEL** (mean predicted TPR 0.11 vs measured 0.45), because the near-full-survival regime is
absent from the intermediate-only calibration. margin-MIA and loss-MIA agree (corr 0.915). This is a
calibration-COVERAGE deficiency, not a predictor-form deficiency (per-token, per-record mean-NLL, and
margin variants under-predict identically). The fix is to make calibration SPAN the memorization axis
and to test on the realistic INTERMEDIATE regime — NOT to add predictor parameters.

## Pre-committed family split (a-priori; no peeking at new-family memorization or any forecast)
- **CALIBRATION (fit the 4 params):** qwen25_15b, pythia_14b, gemma2_2b, llama32_3b, phi35_mini
  (brackets the memorization axis: two known-intermediate, one known-saturated, two larger new families).
- **HELD-OUT (forecast, then measure):** llama32_1b, qwen25_3b, smollm2_17b, qwen3_17b (the intermediate
  size regime; membership survival should show real variation across recipes here).
- **EXCLUDED:** olmo2_1b (fails the inclusion criterion below).

The law is recipe-agnostic (it consumes β, ρ, and pre-merge margins/log-probs only), so calibration
families carrying different recipe sets pool without special handling. No held-out recalibration.

## Pre-committed inclusion criterion (degenerate cells out of scope)
A (family, source-domain) cell is IN SCOPE iff that family's source-domain parent memorized:
**parent self-recall (greedy exact) ≥ 0.10.** This is decided on the parent's OWN self-recall —
measured before any merge is built and before any forecast — so it cannot select on the outcome. A
parent that memorized nothing has no membership/extraction to transport; such cells are excluded from
both the fit and the held-out endpoint. (olmo2_1b fails this on all four domains.)

## Unchanged from the primary prereg
- Dissociation label D = [parent visible: self-exact ≥ 0.25 ∧ parent loss-MIA TPR ≥ 0.50] ∧
  [merge extraction laundered: merge exact ≤ 0.05] ∧ [merge membership survives: merge loss-MIA TPR ≥ 0.20].
- Forecast D̂ uses the SAME rule on the LOCKED-parameter forecasts (X̂ = 1[min_t m̂ > 0]; predicted
  loss-MIA on transported log-probs). **No new free parameters.**
- Endpoint: family-macro balanced accuracy of D̂ vs D. PASS ≥ 0.80 (with 95% hier-bootstrap LCB ≥ 0.70,
  per-family BA ≥ 0.75, exact-MAE ≤ 0.08, tpr-MAE ≤ 0.10, ≥8 pos & ≥8 neg). FALSIFY ≤ 0.60.
- Stage-B lock (`stageB_lock2.json`) deposits the frozen params before held-out labeling.

## Honesty conditions
- If the level gap persists (BA still fails) with a memorization-spanning calibration, the transport
  law does NOT predict membership survival and the paper claims only the extraction-laundering result
  plus the (descriptive) survival-ORDERING finding. No further calibration reshuffling to chase a pass.
- The extraction-laundering positive (out-of-family exact-MAE 0.017 on the 4-family run) stands
  independently of the membership outcome.
