# Fresh calibration-then-confirmation panel

This is an independent, finalization-gated follow-up package. It contains no
manifests, checkpoints, calibration endpoints, confirmation forecasts, target
merges, or results. It must not read target outcomes before its global
confirmation-forecast seal.

The design has 24 fresh FineWeb blocks: four calibration and four confirmation
blocks per OLMo-2-1B, Qwen3-1.7B, and Llama-3.2-1B. Starts are exactly
`54600 + 1050*i` for `i=0..23`; families are interleaved separately within
both cohorts. Fresh corpus labels are s64--s87, never s52--s63. Calibration
uses training seeds 20260801--20260812 and confirmation uses
20260813--20260824.

Calibration trains all five common effective-pass doses `{1,2,3,6,12}` as
`(epochs,repetition)={(1,1),(2,1),(3,1),(3,2),(3,4)}`. Each calibration task
reads only its calibration manifest and writes endpoint NLLs for parent A and
parent B-on-A on screen A versus holdout records. It does not load targets,
merge parameters, or write full-vocabulary logits. The global lock chooses one
family dose lexicographically by eligible count, minimum signed margin,
mean `|A-.80|`, then fewer passes. A family below 3/4 eligible is
`calibration_failed`, and no confirmation plan can be released.

Stage A has one deliberate asymmetry: it exposes the calibration manifest
index, but confirmation plaintext is written only to an explicit external
vault that must not be mounted by calibration jobs. RUN_ROOT contains only a
hash commitment, never a confirmation manifest, index, document ID, or text.
After a passed global calibration lock, release requires that vault argument,
verifies its index/tree and every manifest hash, and atomically promotes a
canonical fixed-dose plan. Training bytes are regenerated from committed
manifest rows, role, dose, and seed during both Stage A and confirmation-plan
verification. There is no confirmation within-block dose selector
and no mutable TSV task authority.

Calibration endpoints, parent checkpoints, and per-cell Stage-B forecasts use
temporary complete bundles followed by atomic promotion: interrupted
pre-target work may safely restart and a complete matching bundle is reused.
All 12 confirmation endpoint forecasts at nine Linear weights are atomically
sealed before any target merge. The evaluator uses an atomic `O_EXCL` started
marker; interruption is recorded and retry is forbidden. It executes nine
weights for each of 12 cells (108 target merges), then reports every 12×9
predicted/actual/baseline/error row with eligibility, TPR, and extraction. The
all-12 equal-family estimand is never eligibility-filtered. The primary
20,000-replicate higher bootstrap uses seed 20260825; the separately reported
legacy-seed replay uses 20260826.

Before sealing, every streamed endpoint-logit chunk must be the exact
contiguous canonical-manifest order with schema, finite tensor, vocabulary,
target, and mask checks. The seal recomputes endpoint and full-logit NLL
artifacts/curves from those tensors; forecast and actual IDs must each equal
the committed per-role manifest IDs in order, so matching forged IDs cannot
pass analysis. It independently rebuilds each continuation target/mask with
the parent-A tokenizer checkpoint committed in the forecast. Run this expensive
recomputation only through `seal_stage_b.py` (one GPU, 8 CPUs, 96 GiB, 12-hour time limit),
never interactively.

The authoritative text is
`../oral_swing/PREREGISTER_forecast_calibrated.md`. Before corpus access,
`panel_spec.json`, that text, its checksum, and the external immutable
finalization record must pass the source-controlled launch gate. The record
binds the non-finalization core-spec/source-package
hashes plus literal earlier-179/current-powered-Stage-A-lock hashes; the
preregistration embeds that record hash and verifiers derive anchors from it,
not mutable spec metadata. The source-controlled preregistration, checksum,
and finalization-record locations are also fixed and cannot be redirected by
`panel_spec.json`. The record also binds a canonical preregistration body hash
(excluding only its self-referential record-hash line), so a rewritten protocol
cannot be accepted by changing a mutable checksum/spec digest. Production must
then pass the exact powered Stage-A lock to `prepare_prior_inventory.py`; this
package has no default input path.
