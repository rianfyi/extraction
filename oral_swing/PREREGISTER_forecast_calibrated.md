# Preregistration: fresh calibrated endpoint forecast panel

Status: finalized before corpus selection, training, forecasting, or target
merges. This document records no target outcome.

FINALIZATION_RECORD_SHA256: 5ebd00e04309ea9bb1346696dd18db7ca172e0490c7cd051828d1c05c2d111c3

## Purpose and prior information

This is a fresh, outcome-blind calibration-then-confirmation test of the
endpoint-logit forecast of Linear parent interpolation. The only current
support-only fact motivating the design is: Llama confirmation support is 2/4,
while OLMo and Qwen are 4/4. It is not a target-outcome result and is not used
in a selector, an estimand, or a calibration input. No actual target outcomes
have been opened.

The exact prior inventory will preserve the earlier 179-entry powered
inventory and append the twelve s52--s63 powered manifests authenticated by
the current powered panel Stage-A lock. That lock is deliberately supplied as
a required future command-line argument; no input path is embedded or
inspected while this draft is made. Finalization must additionally write an
immutable external finalization-anchor record with literal non-finalization
core-spec, source-package, earlier-179-inventory, and current-powered-Stage-A
lock SHA-256 values before a corpus source is opened. The finalized
preregistration embeds that record's SHA-256; verifiers derive expected
anchors from that record, never mutable `panel_spec.json` metadata.
The preregistration, checksum, and finalization-record locations are fixed in
the source-controlled verifier and cannot be redirected by the spec.
The eventual finalization record also commits the canonical body of this
document, excluding only its `FINALIZATION_RECORD_SHA256` line; recomputing a
mutable checksum cannot authorize later prose edits.

## Frozen fresh workload

There are 24 blocks, each with 350 A members, 350 B members, 350 same-source
holdouts, a SHA-ordered 100-per-role screen split, and a 250-per-role
confirmation split. The FineWeb-edu source, revision, 120-word truncation,
60-word minimum, exact/full-prefix freshness filters, tokenizer word-10
boundary, base revisions, full fine-tune recipe, optimizer, 512-token blocks,
and nine weights `.1,...,.9` are identical to the powered panel.

Starts are `54600 + 1050*i` for `i=0,...,23`. In the calibration cohort the
families repeat OLMo, Qwen, Llama four times; the confirmation cohort repeats
the same order four times. Corpus labels are s64--s87, so no s52--s63 block is
reused. Calibration training seeds are exactly 20260801--20260812 and
confirmation seeds exactly 20260813--20260824 in that interleaved order.

## Calibration and lock

Each of four calibration blocks per family is trained at every family-common
dose: effective passes 1, 2, 3, 6, 12, respectively `(epochs,repetition)`
`(1,1),(2,1),(3,1),(3,2),(3,4)`. Calibration is endpoint-only: no target
model, target merge, actual result, or full-vocabulary endpoint-logit payload
may be loaded or written. It computes A-parent AUC and B-on-A AUC using only
screen A and holdout records.

For a dose and block let
`m=min(A-.70,.90-A,B-.40,.60-B,A-B-.10)`. A block is eligible iff `m>=0`.
For each family, choose exactly one dose lexicographically by: (1) larger
eligible-block count; (2) larger minimum `m` over its four blocks; (3) smaller
mean absolute deviation `|A-.80|` over its four blocks; (4) fewer effective
passes. If any family has fewer than 3/4 eligible blocks, write
`calibration_failed` and stop permanently before confirmation.

The calibration lock includes only a hash commitment to confirmation metadata,
not confirmation document IDs, paths, training texts, or results. Confirmation
plaintext manifests and its index live in an explicit external vault that is
not mounted by calibration jobs; RUN_ROOT has only the commitment. After a
passed global lock, release verifies the committed vault index/tree, exact
s76--s87 order, four-per-family allocation, and every manifest hash, then
atomically promotes one canonical plan and training texts inside that vault.
No confirmation block can choose its own dose and no mutable TSV is task
authority.

## Confirmation, target firewall, and decision

All 12 fixed-dose confirmation blocks receive endpoint forecasts at the nine
Linear weights, with the full endpoint-logit forecast and three baselines:
scalar endpoint NLL, endpoint-AUC interpolation, and fixed ceiling 1. All 12
forecast deposits are atomically globally sealed before any of the 108 target merges.
Calibration endpoints, parent training, and per-cell endpoint forecasts are
temporary complete bundles atomically promoted on success; interrupted
pre-target work may safely retry and a complete matching bundle is reused.
Each target cell writes an immutable started marker before its first target
operation; any existing marker blocks a retry. Report all blocks.
Before the global forecast seal, the full-vocabulary endpoint-logit chunks are
validated as contiguous canonical-manifest coverage with finite tensor,
vocabulary, target, and mask schemas; the deposited endpoint/full-logit curves
are recomputed from them. Both forecast and actual per-role IDs must equal the
committed confirmation manifest order.
The seal independently reconstructs first-64 continuation targets and masks
from the committed parent-A tokenizer checkpoint and canonical manifest text;
it is an allocated streamed recomputation, not a login-node command.

The primary estimand is all 12 confirmation blocks: average four blocks within
each fixed family, then give the three families equal weight. Endpoint support
is only a reported gate: at least 3/4 blocks per family must meet the endpoint
regime. It never removes a block from the estimand or bootstrap. Primary
success requires support in every family; full forecast point MAE `<.05` and
strictly below each of the three point baselines; 20,000-replicate higher
one-sided upper bound `<.05`; negative paired higher
upper bounds against each baseline; at least 8/12 joint wins over scalar and
endpoint-AUC interpolation; and every family full MAE `<=.08`. The primary
bootstrap seed is 20260825. A separately reported legacy-seed replay, also
20,000 higher replicates, uses 20260826 and cannot replace the primary result.

The report contains all 12×9 predicted/actual/baseline/error rows with
eligibility, TPR, and extraction, and classifies the result as success,
underinformative, falsified, or execution failure. Any modification after
finalization requires a new draft, checksum, and independent review before
corpus access.
