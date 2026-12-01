# REGISTRATION RECORD AND OUTCOMES — endpoint-only membership+extraction forecast (Exp B)

Status: This is a chronological registration record. The original protocol was frozen before its
held-out outcomes; subsequent sections explicitly append outcomes and later registrations. The
authoritative fresh-panel artifacts are `PREREGISTER_forecast_multipair_stageA.md` (SHA-256
`965c73e5b087c64f6459843f3150b423d5cb6e0ea4c8afd8096108480c5143db`) and
`AMENDMENT_forecast_multipair_stageA_dedup.md` (SHA-256
`60cfda4917f54aff9a917e80ddbf23b698d51e60182fcb0ae57f0ab886e5a0ad`).

Frozen 2026-07-23, BEFORE observing any held-out cell's actuals (TOFU disjoint cell was the method-validation
cell; its numbers are already seen and are NOT counted as held-out).

## Method (FROZEN, parameter-free — nothing is fitted)
For an audited memorized parent A and a partner B (same base), forecast merged behavior at weight w from the
ENDPOINT parent logits alone, never forwarding the merged model:
- Teacher-forced per-token logit blocks z^A, z^B on member + same-distribution nonmember records.
- Transport FULL logits affinely: Z(w) = (1-w) z^A + w z^B.
- Forecast per-record NLL = mean_t [ logsumexp(Z_t) - Z_t[y_t] ]  (softmax-NLL, NOT top-1 margin).
- Forecast MIA AUC(w) = P(member NLL < nonmember NLL); TPR@~1%FPR from the nonmember-NLL 1st percentile (equivalently, the 99th percentile after negating NLL into a member-likeness score).
- Forecast full-answer extraction = fraction of members with all per-token transported margins > 0.
ACTUAL = same statistics computed by forwarding the true weight-merge theta(w) = (1-w) theta_A + w theta_B.

## Held-out cells (predictions frozen before seeing actuals)
- Cell 2: Qwen2.5-1.5B canary (ft_A audited, ft_B disjoint partner) — CROSS-FAMILY, cross-data, same metrics.
- Cell 3 (if feasible): a target-OPPOSING / forgotten partner (MUSE News target x retrain, or a TOFU forget model)
  — the PARTNER-STATE axis; tests that the forecaster predicts the forgotten partner crosses the threshold.

## Success criteria (FROZEN)
Per held-out cell: (1) forecast MIA-AUC MAE < 0.05 across the 9-point w sweep; (2) forecast BEATS both
{predict-AUC=1.0, best-constant} baselines on AUC-MAE; (3) forecast extraction MAE < 0.10 and stays a
conservative lower bound (pred <= actual at >= 7/9 points). Report EVERY cell including misses; no cell dropped.
Falsifier: if the forecast fails (2) on a held-out family, report B as a within-family regularity that does NOT
transfer, and do not claim a cross-family predictive law.

## Baselines (the shelved transport line lost to these)
predict-AUC=1.0 (membership-near-universal trivial predictor); best-constant = mean of actual AUC (post-hoc,
generous). A forecast that does not beat both is trivial.
Post-outcome label clarification (numbers unchanged): this is a post-hoc **mean-constant**, not the
MAE-optimal constant (which would use a median). The paper uses the corrected label.

## Validation-cell result (TOFU disjoint, method development, NOT counted as held-out)
AUC-MAE 0.014 (vs 0.104 predict-1.0, 0.106 mean-const): membership PASS. Extraction-MAE 0.046, but
conservative at only 6/9 points: direction criterion MISS. Proceeded to the held-out membership test.

## OUTCOME (Cell 2, Qwen2.5 canary, held-out cross-family — frozen method, zero-shot)
- MEMBERSHIP: AUC-MAE **0.031** (< 0.05), beats predict-1.0 (0.154) and best-const (0.132) by 4-5x. PASS.
  Forecast tracks the full erosion 0.997->0.903->0.555. Cross-family membership forecast CONFIRMED (2 families).
- EXTRACTION: MAE 0.127 (> 0.10) FAIL — forecast is conservative (pred<=actual everywhere) but TOO conservative
  on random-token canaries: the full-answer min over 16 high-entropy tokens amplifies the interpolation residual
  (predicts ~0 vs actual 0.46). Honest scope: TOFU had low MAE but missed the 7/9 direction criterion; the
  extraction forecast is diagnostic and does not pass its generality test.
- B DELIVERABLE (locked): parameter-free full-logit transport FORECASTS membership AUC prospectively, cross-family
  (MAE 0.01-0.03, beats baselines 4-8x), no merged-model access; report extraction misses in full.
- Cell 3 (partner-state / MUSE-forgotten forecast): optional stretch; partner-state axis already empirical in-paper.

## SEQUENTIAL EXTENSION (2026-07-23): NATURAL-DOCUMENT held-out cells
Registered after observing Cell 2, but before either natural-document actual. This is not part of the original
pre-Cell-2 registry. Same parameter-free method; membership predictions frozen before each new actual.
- Cell 4 (Qwen2.5 REAL-DOC, natural FineWeb-Edu docs): audited ft_A, partner ft_B (mia_docs), members = doc_corpus
  set A (250 natural docs), nonmembers = holdout (250, same-distribution) => PROPER same-domain MIA. Two-parent merge.
- Cell 5 (NEW FAMILY natural-doc, if Cell 4 holds): train 2 disjoint OLMo-2-1B parents on doc_corpus A/B, merge,
  forecast. New family + natural docs + proper same-domain MIA + two-parent -> the strongest possible held-out cell.
- Membership success: AUC-MAE < 0.05 AND beat predict-1.0 + mean-constant. The original extraction criteria remain
  diagnostic; report all cells + misses.

## OUTCOME (last lever)
- Cell 4 (Qwen2.5 REAL-DOC, natural FineWeb, proper same-domain MIA): membership AUC-MAE **0.006** (vs predict-1.0
  0.066, mean-const 0.082) -> beats baselines ~10-13x, tracks 1.000->0.991->0.684. MEMBERSHIP PASS.
  Extraction MAE **0.202** (>0.10), conservative 9/9: EXTRACTION FAIL (too conservative).
- Cell 5 (Llama-3.2-1B NEW FAMILY, natural docs, proper same-domain MIA): membership AUC-MAE **0.003** (vs
  predict-1.0 0.235, mean-const 0.079) -> beats baselines ~30-90x, tracks 0.886->0.609 near-EXACTLY. MEMBERSHIP PASS.
  Extraction MAE **0.000**, conservative 9/9, but both forecast and actual are zero at all weights: DEGENERATE,
  not evidence of extraction-forecast skill. (env fix: Llama-3.2
  llama3 rope_scaling unparseable by a legacy environment's tf4.40 -> symlink weights + rope-stripped local config, irrelevant
  for <=1024-tok seqs.)
- Execution detail/deviation: both natural-document corpus splits contained the planned 250 members/250
  non-members, but the full-logit script evaluated the deterministic first 60/60 records with answers capped
  at 64 tokens for memory. The paper reports this subset; the frozen transport and success criteria did not change.
- B now spans 3 regimes (random canary / author facts / natural docs) x 3 families (Qwen2.5, Llama-2, Llama-3.2),
  membership AUC-MAE 0.006-0.031, all beating baselines.

## POST-OUTCOME COMPLETE-SAMPLE ROBUSTNESS CHECK
This is a sample-size check on the same sequential-extension parent pairs, not a new prospective replication.
Evaluating all 250 members and 250 same-source non-members gives:
- Qwen2.5 natural documents: full-logit AUC-MAE **0.013** vs scalar-NLL **0.065** and predict-1 **0.074**.
- Llama-3.2 natural documents: full-logit AUC-MAE **0.004** vs scalar-NLL **0.026** and predict-1 **0.271**.
Paired 10,000-replicate record-bootstrap intervals for full-minus-scalar exclude zero in both cells.

## SEPARATE FRESH SIX-PAIR PANEL (registered 2026-07-24)
The full registration, amendment, failed-QC record, locks, and registered analysis accompany this file. This
panel was frozen separately after the cells above and does not retroactively enlarge their registration.

- Design: six independent natural-document parent pairs, two each for OLMo-2-1B, Qwen3-1.7B, and
  Llama-3.2-1B; 250 A-members, 250 B-documents, and 250 same-source non-members per pair; nine weights.
- Integrity: the first corpus-only draw failed exact-duplicate QC and was permanently excluded before any
  Stage-A lock or model-derived quantity existed. A timestamped, outcome-blind amendment globally deduplicated
  exact normalized documents before the qualifying index, pinned the dataset commit, and expanded the prior
  overlap audit. The panel is therefore **prospectively amended, outcome-blind**, not unamended.
- Firewall: all endpoint-only predictions and logits were hashed in Stage B before any target merge was
  constructed or forwarded.
- Registered outcome: all 6/6 pairs were eligible across all three families. Family-macro full-logit AUC-MAE
  was **0.015292**, versus scalar endpoint-NLL **0.040636** and fixed AUC=1 **0.092410**. One-sided
  hierarchical-bootstrap upper-95% paired differences were **-0.017480** and **-0.044690**; full logits beat
  scalar-NLL in **6/6** pairs; every frozen primary gate passed.
- Boundary: all six parent-A endpoint AUCs exceeded 0.95, so the separately registered non-saturated-value gate
  was unavailable. The panel establishes independent-pair/cross-family replication, not a new non-saturated
  value result.
- Extraction: the secondary affine-margin diagnostic remained non-uniform (2/9 to 8/9 conservative points)
  and is not promoted as a general extraction forecaster.
- Mechanical analysis repair: the first registered-analysis invocation produced no metrics because its two
  initial dictionary lookups used a numeric weight against JSON string keys. The original source/log are
  preserved; a separate repair cast the first weight to a string and used that key for both A and holdout
  lookups. The repaired program was run once with unchanged data, formulas, gates, and bootstrap seed.

## POWERED 12-PAIR NON-SATURATED PANEL (registered outcome)
This was a separate, prospectively sealed panel with four pairs per OLMo-2-1B, Qwen3-1.7B, and
Llama-3.2-1B family. Its registered analysis artifact has SHA-256
`23818dee5b6ab501b84a2d0eb31c07f4b7f3ba6b35a3e1075b499706c832cf26`.

- Registered decision: **underinformative**, neither success nor numerical falsification. The frozen support
  rule required at least 3/4 endpoint-supported blocks in every family; OLMo and Qwen each had 4/4, whereas
  Llama had 2/4. All 12 pairs remain in the estimand.
- All prespecified numerical gates nevertheless passed: family-macro full-logit AUC-MAE **0.002582**
  (one-sided bootstrap U95 **0.003310**) versus scalar endpoint-NLL **0.019165**,
  endpoint-AUC interpolation **0.029134**, and fixed AUC=1 **0.315479**.
- Full-logit transport beat both nontrivial interpolation baselines in 12/12 pairs. Paired U95 differences
  were **-0.015581**, **-0.024409**, and **-0.290942**, respectively; per-family full-logit MAEs were
  **0.001017** (OLMo), **0.002020** (Qwen), and **0.004710** (Llama).

The support miss is not rescued or relabeled by those numerical results. Before opening this global
registered analysis, a separate calibration-then-confirmation follow-up was finalized on disjoint blocks;
its outcome, when available, is governed only by its own frozen calibration and confirmation rules.
