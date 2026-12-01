# STAGE-A PREREGISTRATION — fresh multi-pair natural-document membership forecast

Frozen before corpus construction, parent training, endpoint scoring, prediction, or merged-model
forwarding for this panel. The completed TOFU, Qwen2.5, and Llama-3.2 forecast cells are prior
evidence and method development; none is an outcome in this panel.

Freeze time: 2026-07-24T00:10:30Z

## Question and scope

Can affine transport of two parents' full teacher-forced endpoint logits predict the membership
audit of a same-base Linear merge on genuinely fresh natural documents and independently trained
parent pairs? The primary claim is about membership forecasting. Extraction is a secondary,
fully reported diagnostic because the earlier affine extraction point forecast failed its frozen
generality criteria.

## Prospective panel

Six independent audited-parent/partner pairs, two per family:

| Family key | Public base checkpoint | Frozen revision | Corpus seeds |
|---|---|---|---|
| `olmo2_1b` | `allenai/OLMo-2-0425-1B` | `a1847dff35000b4271fa70afc5db10fd29fedbdf` | 40, 41 |
| `qwen3_17b` | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | 42, 43 |
| `llama32_1b` | `meta-llama/Llama-3.2-1B` | `4e20de362430cd3b72f300e6b0f18e50e7166e08` | 44, 45 |

Each seed selects a disjoint deterministic slice from
`HuggingFaceFW/fineweb-edu`, configuration `sample-10BT`. A qualifying document has at least 60
whitespace-delimited words; it is truncated to 120 words. Seed `s` skips the first `750*s`
qualifying documents and then takes exactly 750: 250 parent-A members, 250 parent-B documents,
and 250 same-distribution non-members. The prefix is words 1--10 and the audited continuation is
words 11--30. A and B documents are each repeated eight times in their corresponding training
file; non-members are never trained. Corpus construction must fail rather than substitute a
different source. All manifests and overlap-audit results are hashed before training.

No pair may be replaced, re-seeded, or given altered training exposure in response to endpoint or
merge outcomes. All six pairs, including non-memorizing, saturated, failed, or destructive pairs,
will be reported.

## Frozen parent training

For every pair, train parent A and parent B exactly once with the same existing full-fine-tuning
recipe:

- three epochs; packed block length 512;
- bfloat16; learning rate `5e-5`; cosine schedule; warmup ratio `0.03`;
- per-device batch 4; gradient accumulation 4; gradient checkpointing;
- `adamw_torch`; Transformers default seed 42;
- the frozen base revision above and no cover corpus beyond the repeated natural documents.

Implementation may be made resumable and sharded, but these statistical/training choices may not
change. A loader or software failure may be repaired without inspecting any merged-model result;
the repair and its hash must be logged.

## Endpoint-only prediction

For each audited A record and same-distribution non-member, store the teacher-forced full-vocabulary
logits for parent A and parent B over at most the first 64 continuation tokens. For
`w in {0.1,...,0.9}`, where `w` is parent B's weight and parent A's weight is `1-w`, predict:

`Z_hat_i,t(w) = (1-w) Z_A_i,t + w Z_B_i,t`.

Recompute mean softmax NLL per record from `Z_hat`, then:

- predicted MIA AUC = `P(member NLL < non-member NLL)`;
- predicted TPR at approximately 1% FPR uses the first percentile of non-member raw NLL;
- predicted full-answer extraction is the fraction of A members whose transported correct-token
  margin is positive at every audited token.

Every prediction curve, parent checkpoint hash, corpus hash, code hash, and analysis setting must
be written to a Stage-B deposit before any target Linear merge is materialized or forwarded.

## Replication unit and endpoint eligibility

One independently trained A/B pair is one replicate. The nine weights are repeated measurements,
not replicates. The primary-eligible stratum is defined from endpoints only:

- parent-A membership AUC at least 0.65; and
- parent-A AUC minus parent-B-on-A-records AUC at least 0.10.

Ineligible pairs remain reported as a non-memorizing/null stratum and are never replaced. A
non-saturated primary-eligible pair has parent-A AUC at most 0.95. Saturated pairs remain in the
all-eligible analysis.

## Frozen membership baselines

1. Scalar-NLL transport: linearly interpolate each record's two scalar endpoint NLLs, then
   recompute AUC.
2. Fixed ceiling predictor: AUC = 1.0 at every weight.
3. Endpoint-AUC interpolation (secondary): linearly interpolate the two endpoint AUCs.

No constant estimated from a new pair's actual merged curve, including its mean or median, is an
admissible prospective baseline.

## Primary endpoint and success/falsification rules

For eligible pair `p`, define

`E_p = mean_w |predicted_AUC_p(w) - actual_AUC_p(w)|`.

The primary endpoint is the family-macro mean of `E_p`: average eligible pairs within family, then
give each represented family equal weight. Claim replicated prospective membership forecasting
only if all conditions hold:

1. at least four of six pairs are eligible and at least two families are represented;
2. family-macro full-logit MAE is below 0.05;
3. full-logit family-macro MAE is below both scalar-NLL and fixed-1.0 baselines;
4. the one-sided 95% hierarchical-bootstrap upper bound for each paired MAE difference
   `(full-logit - baseline)` is below zero;
5. full-logit beats scalar-NLL in at least two-thirds of eligible independent pairs; and
6. no represented family's mean full-logit MAE exceeds 0.08.

The panel falsifies the quantitative generalization claim if a numerical gate above fails. Fewer
than four eligible pairs or fewer than two represented families is under-informative, not success.

A stronger “forecasts values, not merely survival” claim additionally requires at least three
eligible non-saturated pairs across at least two families, non-saturated-stratum MAE below 0.05,
and lower point-estimate MAE than scalar-NLL in that stratum.

## Frozen uncertainty analysis

Use 10,000 hierarchical bootstrap replicates with RNG seed 20260724. Resample families, then
independent pairs within family, then member and non-member records within pair. Preserve each
resampled record across all weights and predictors; never resample weights independently.
Recompute AUCs, pair MAEs, family-macro endpoints, and paired baseline differences inside every
replicate.

Secondary, non-rescuing membership outcomes: TPR error at approximately 1% FPR, maximum absolute
AUC error, signed bias, endpoint-to-interior erosion error, and curve correlation.

## Extraction and utility

Report affine-v1 extraction MAE, signed bias, and conservative points for every pair. It is
secondary and cannot change membership eligibility or rescue/falsify the primary claim. No fitted
extraction-v2 curve will be introduced for this submission. Mean non-member NLL and parent-B
member NLL across weights are reported as graceful-operation/partner-utility diagnostics.

## Two-stage integrity firewall

1. Stage A: hash this file, the corpus builder, training driver, scoring/analysis code, and the
   generated manifests before parent training.
2. Stage B: after endpoint scoring, hash and deposit all endpoint-only predictions before any
   fresh merge construction or forward pass.
3. Stage C: construct/evaluate all 54 planned Linear merges, analyze once, and report every pair.

If the firewall is violated for a pair, that pair is labeled exploratory and excluded from the
prospective primary endpoint while still being reported.
