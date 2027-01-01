# Headline trace

This is a compact, artifact-first trace for the numerical headlines in the
public supplement.  It was prepared from completed local result artifacts
and completed artifacts recovered from the retained execution-output trees.  A
claim is marked **not traced** when this release contains only manuscript
prose, a protocol, or executable code for it; those are not treated as outcome
evidence.

The compact files in `headline_trace_data/` contain released numeric results
and minimal trace metadata. They contain no examples, prompts, document text,
account details, or external links.

## Verified completed artifacts

| Result | Compact record | Completed source artifact | SHA-256 of source |
|---|---|---|---|
| Controlled loss-MIA / real-document rows | `headline_trace_data/core_audit_rows.csv` | `results.csv` | `84c534852c44eba5b708290e614891ff6dec330199ac36105dd8b8f9311fa007` |
| Controlled generation/exposure spectrum | `headline_trace_data/audit_spectrum.json` | `figs/expo_data/expo_parentA.json` | `1e0281b22c340db1ce598066b04611f1c8faa044c5a1e319975364b3c3a90ef8` |
| Controlled generation/exposure spectrum | `headline_trace_data/audit_spectrum.json` | `figs/expo_data/expo_merge.json` | `1bcd50f37b14186d932b2f2f38bf649180922c686196d20834f9aa3c12e37095` |
| TOFU development curve (nine weights) | `headline_trace_data/tofu_development_curve.json` | `figs/forecast_data/forecast.json` | `6fa7798891557945957afc899a63da910c40d2b8c9e8241e382b540fac8c7d18` |
| Mechanism and teacher-forced proxy | `headline_trace_data/mechanism_trace_20260724.json` | `tl_results/` (nine named family JSONs) | Trace `d80945d8c60a7ce01823dbf348c0cfd8a54f7225cdc8f0778c1eb2acbfd5ba3e`; released recomputation script `bdd67f1e059f03c8f99e3fa77d454342e1f118246f30fc0970500dfc155e54a0`. All nine input hashes are embedded. |
| MUSE per-example metrics and VerbMem aggregates | `headline_trace_data/muse_perexample_summary.json`; `muse_{target,merge,retrain}_{verbmem_aggregate,membership_metrics}.json` | `muse_swing/perex/` | Per-example summary `1fb7a79c5f11f5c85c8bb901d78c03460caa7137446aa8bd01b2d5b33e63715b`; merge VerbMem aggregate `584ecb6a8acfb69bcf2462aa413e3c08343d3311846857e5d5a230e016e3408f`. |
| MUSE uncertainty regeneration | `headline_trace_data/muse_uncertainty_numeric_arrays.json`; `muse_uncertainty_trace.json`; `recompute_muse_uncertainty.py` | Six completed MUSE per-example VerbMem/PrivLeak logs role-labelled and source-hashed in the sanitized numeric release | The released input and deterministic-trace JSONs record the source hashes and recomputation metadata; script `04e57219aea09782ebbbfca89527fa8a1593a99c383423ca764014d4c2e306be`. |
| TOFU 50/50 and dose metrics | `headline_trace_data/tofu_50_50_summary.json`; `tofu_dose_response_summary.json` | `muse_swing/tofu_result_12ep.json`; `muse_swing/tofu_result_dose4.json` | `8195d216ccab6f19a3e82b40b5ef90941f4964978e979ab85ede7a2bf527a1ec`; `6a56fd59c476719ffa5e137a539b4443af2df31e7406fd6af0c2ac50e654d456` |
| Shadow-attack aggregate | `headline_trace_data/shadow_attack_aggregate.json` | `lira/loss2/` and `lira/loss/` | Compact recomputation `297769387b7df4e19808cf41f4fb475f6f80a7e56eb65adb6ef7d659b766f7cb`; per-file manifests, pool, and mask hashes are embedded. |
| Half-vector / equal-norm controls | `headline_trace_data/mechanism_controls_aggregate.json` | `halfctrl/{dp_half,mia_half_A}.json`; `perturb/{dp_perturb,mia_noise_s{0,1,2}}.json` | Compact aggregate `9fb4d124f09e3e311efc2063a4677ff7057e0001dcfcf42ec127a3b31a1e8322`; all six source hashes are embedded. |
| Per-channel quantization and task-vector pruning | `headline_trace_data/compression_quantization_pruning_aggregate.json` | `generalize2.json` | `e8c958b15f5e3fbd5b4e096b23489af8dd77592e4f80050f11ac4ed51573e9f5` |
| Qwen2.5-1.5B approximate-unlearning sweep | `headline_trace_data/unlearning_qwen25_15b_aggregate.json` | `unlearn.json` | `8e5219fd8a54d3f3f961ac5e4a7f3b978de9375e4a8fa145ae95b523e4230151` |
| 14B and 32B checkpoint aggregates | `headline_trace_data/scale_14b_32b_aggregate.json` | `exp_14b/` and `exp_q3_32b/` MIA row artifacts | Compact aggregate `8e75690e9531a3f1605776b238b71f30fea817f35dd9bd02b9481a957e50eed7`; all ten direct source hashes are embedded. |
| 72B checkpoint aggregate | `headline_trace_data/scale_72b_aggregate.json` | `exp_72b/mia_{lora_A,merge_linear,merge_ties}.json` | Compact aggregate `9d416d2d2ca5901257d1dafb7183f9ba11e9af748e542c7b0ba0ae298b8dc00d`; direct source hashes embedded. |
| Public-model directional attenuation | `headline_trace_data/public_model_attenuation_summary.json` | `rwD/realworld_D.json` | `c383a57474b21107f17ae0d6f4d012a27c11baeb8dd1d0e08b74afe602fdbaad` |

The selected controlled rows show the expected narrow claim: in the Qwen-1.5B
A-set, Linear/DARE/task-arithmetic have extraction 0.0083 while loss-MIA AUC
is 0.9303/0.9316/0.9303.  The three selected real-document Linear rows have
AUC and recorded TPR of 1.0.  These are loss-MIA results, not substitutes for
the separate LiRA/RMIA claim.

For the packaged TOFU development curve, the source summary records forecast
AUC-MAE 0.0135069444 and extraction-MAE 0.0458333333.  The compact JSON also
preserves the actual/forecast values at three representative weights.  This
source has no confidence-interval field, so it does not substantiate a TOFU CI
claim.

## Recovered claim checks

The completed `tl_results` inputs directly trace the central mechanism: 171 cells across nine base-model checkpoints, cell-level Pearson correlation between flip fraction and membership survival `-0.92291585`, and deterministic 20,000-draw base-model-clustered percentile CI `[-0.945946, -0.892789]` (seed 0; resample the nine checkpoints with replacement, retaining every selected checkpoint's cells). This rounds to the manuscript CI `[-0.95, -0.89]`; negative means more flipped tokens corresponds to lower membership survival.

The same compact record traces the teacher-forced/free-running proxy: N=4,608, agreement=0.9737413, TP=2,377, FP=74, FN=47, TN=2,110. The proxy is slightly optimistic because its 74 false-positive calls exceed its 47 false-negative calls.

The recovered MUSE per-example summary records target / genuine merge / retrain VerbMem `55.9188 / 26.4269 / 19.4183`, PrivLeak `-99.8114 / -98.9522 / -0.0629`, and KnowMem `55.2269 / 56.3440 / 55.0799`: 80.79% movement toward the per-example retrain value. The saved merge VerbMem aggregate interval is `[23.8655, 29.2827]` for mean 26.4269, reported as `[23.9, 29.3]`. The sanitized uncertainty release deterministically regenerates merge AUC CI `[0.9888,0.9989]`, paired merge-minus-target AUC CI `[-0.0089,-0.0010]`, retrain AUC CI `[0.5016,0.6049025]`, and independent merge-minus-retrain VerbMem-gap CI `[3.4298,10.5803]`; the submission labels the independent gap resampling explicitly.

The recovered 12-epoch TOFU 50/50 result is exact-match `1.0 -> 0.64` and MIA AUC `1.0 -> 0.9994667`. Its dose response is parent `0.83/1.0`, then `0.77/1.0`, `0.63/0.9981667`, and `0.51/0.9232667` (extraction/AUC). No TOFU interval artifact was recovered.

The cross-method LiRA bundle gives Linear/Task-Arithmetic AUC 0.9899483 and TPR 0.8847656 at the nominal 1% threshold, and DARE AUC 0.9898682 / TPR 0.8867188 (512 members and 512 non-members; realized FPR 1.171875%). A separate completed bundle from the same shadow-model protocol reproduces the reported RMIA row: AUC 0.9855270 / TPR 0.8085938. The submission describes the bundles accordingly.

The completed half-vector control gives recall/AUC/TPR `0.0083/0.8920/0.6083`, versus `0.5583/0.9992/0.9917` for its parent; its matched linear-merge row is `0.0083/0.9303/0.7083`. Equal-norm random perturbations (three seeds) instead retain recall `0.5500--0.5583`, AUC `0.9992--0.9993`, and TPR `0.9917`. All use 120 members and 120 holdouts, with realized FPR `2/120`.

The completed per-channel compression sweep traces the reported functional false-clear rows: INT4 has recall `0.000`, AUC `0.8389`, and audited PPL `55.66`; 95%-sparse task-vector pruning has recall `0.000`, AUC `0.8444`, and audited PPL `31.36`. At 98--99% sparsity AUC falls to `0.5682/0.5191`; at INT3 and INT2, audited PPL is `1.56e7/7.11e7`, so these are not graceful-operation rows.

The completed Qwen2.5-1.5B gradient-ascent-plus-retain sweep has its clean-extraction checkpoint at eight steps: recall `0.000`, AUC `0.9008`, TPR `0.6417`, and cover-text utility PPL `9.53`, versus `9.83` at step zero. By 16 steps, AUC is `0.5081`; utility PPL remains `9.49`. No completed numeric artifact was found for the distinct OLMo-2 or Qwen3-1.7B cross-family unlearning replication, so this trace does not use their manuscript/figure values.

At the recovered 14B full-fine-tune checkpoint, Linear has recall `0.0500`, AUC `0.9877`, and TPR `0.9500`; DARE has `0.0583/0.9881/0.9500`. At the Qwen3-32B LoRA checkpoint, Linear has `0.0667/0.9890/0.9333` and DARE has `0.0667/0.9886/0.9417` (recall/AUC/TPR). At the recovered 72B checkpoint, Linear has AUC `0.9974306`, TPR `0.975`, and extraction recall `0.0833` at realized FPR 2/120; TIES has AUC `0.9933333`, TPR `0.975`, and recall `0.0333`. These are distinct completed checkpoints under heterogeneous protocols, not a common-protocol scale-ladder aggregate. The eight recovered domain-grid files trace the table's numeric cells, but no completed pass/fail ledger implements the prose 7-of-8 rule. The public pkupie artifact traces parent / merge continuation means 12.1533 / 3.6467 tokens, >=8-token rates 0.5467 / 0.1667, and within-member loss reductions +1.5794 / +0.8409 nats; it remains directional within-member attenuation, not a same-domain MIA.

## Claim status

| Claim | Trace status | Reason |
|---|---|---|
| Mechanism aggregate (171 cells, correlation, clustered CI) | Traced | Completed nine-checkpoint `tl_results` inputs plus the compact recomputation record support r=-0.92291585 and base-model-clustered percentile CI [-0.945946,-0.892789]. |
| Teacher-forced/free-running agreement (97.4% / 4,608) | Traced | The same completed inputs support N=4,608 and agreement 0.9737413, with the full aggregate confusion matrix retained. |
| Replication checks (base-model null, span effect, sampling cost, held-out PPL) | Traced | `replication_checks.py` recomputes them from `headline_trace_data/replication_span_scores.json`, the per-record scores of the retrained Qwen2.5-1.5B canary and three-seed document runs. |
| MUSE outcomes and confidence intervals | Traced to current claims | Completed MUSE metrics, the saved VerbMem interval, and the sanitized deterministic uncertainty reconstruction support the reported point estimates and intervals. |
| TOFU point outcomes | Traced to current claims | Completed 12-epoch 50/50 and separate dose-response metrics support the current point claims; no TOFU interval is claimed. |
| Online LiRA and RMIA outcomes | Traced to released claims | Separate completed loss bundles reproduce the reported approximate LiRA and RMIA metrics under the same shadow-model protocol. |
| 14B/32B/72B outcomes | Traced as individual checkpoints | Completed row artifacts now trace the three checkpoints; they remain heterogeneous protocols rather than a single scale-ladder aggregate. |
| Domain-grid descriptive reading | Traced to current claims | All eight completed domain-cell outcome files are recovered; the submission labels the 7/8 reading post hoc and attaches no inferential rate. |
| Half-vector and equal-norm controls | Traced | Completed control and loss-MIA artifacts reproduce the down-weighting / random-perturbation contrast. |
| Qwen2.5-1.5B unlearning and compression outcomes | Traced | Completed aggregate result artifacts recover the whole reported compression and unlearning sweeps. |
| OLMo-2 / Qwen3-1.7B cross-family unlearning replication | Not traced | No completed numeric artifact was recovered in the permitted run trees; manuscript prose and plotting values are not treated as evidence. |
| pkupie directional attenuation | Traced | Completed `rwD/realworld_D.json` directly records the reported within-member continuation and loss-reduction attenuation. |

## Use

Use a value as a numerical supplement claim only when it is traced to a
completed source artifact and checksum.  The untraced entries are
an explicit exclusion list, not negative experimental findings.

## Post-submission re-extraction (appended rows)

`headline_trace_data/core_audit_rows.csv` additionally carries 15 rows tagged `real-doc-rerun`.
These are NOT from the original `results.csv`; they are a post-submission re-extraction of the three
real-document seeds using the corrected token-aware generation budget in `mia_eval.py`, plus a TIES
merge rebuilt with the corrected `merge_methods.py`. AUC and TPR are computed with the released
`udf_core.tpr_at_1pct_fpr` convention (99th-percentile threshold on the non-member pool, strict `>`),
which on 250 non-members realizes FPR 3/250 = 0.012.

Under the released rule (recall <= 0.02 AND TPR >= 0.05) applied to the three-seed mean, `merge_dare`
registers as a strict false clear on real documents (mean 0.01867, TPR 1.0). This is a marginal
verdict: it clears the cut by 0.00133 and only two of the three seeds clear it individually.
`merge_audit.py` itself scores one model state at a time and does not aggregate seeds; the mean-level
verdict is a manuscript convention, not a tool output.
