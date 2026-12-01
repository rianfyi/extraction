# PRE-OUTCOME STAGE-A AMENDMENT — exact-document deduplication

Amendment time: 2026-07-24T00:38:57Z

This amendment was written after the first corpus-construction attempt failed,
and before a Stage-A lock, parent training, endpoint scoring, forecast,
parameter merge, or merged-model forward pass existed for the fresh panel.
It changes no model, seed, exposure, audit, endpoint, threshold, or success
criterion.

## Trigger

The original deterministic FineWeb-Edu scan selected 4,500 rows but only 4,498
unique normalized 120-word documents. One exact document digest occurred three
times: once as an OLMo A-member and twice as Qwen holdouts. The freshness audit
therefore failed as designed. Its original implementation also reported zero
overlap with 111 supplied prior manifests; a subsequent pre-outcome code audit
found that this result used asymmetric text lengths and omitted 44 additional
natural-document artifacts. That v1 overlap result is not treated as valid.
The failed manifests are retained under the run root and are excluded from all
training and evaluation.

## Frozen clarification

The qualifying stream is amended to mean **unique qualifying normalized
documents**. After the existing minimum-length check and 120-word truncation,
compute the document SHA-256. If that digest has appeared earlier in the
FineWeb-Edu stream, exclude the repeated row before incrementing the qualifying
index. Then apply the original seed rule unchanged: seed `s` skips the first
`750*s` unique qualifying documents and takes the next 750.

This is a global, deterministic, outcome-independent rule. It does not replace
the registered data source or choose a new seed, and it is necessary for the
registered “disjoint deterministic slice” requirement to hold at the document
level. Corpus construction must still fail on any duplicate selected digest or
overlap with a prior manifest.

The replacement audit inventories all 155 currently existing natural-document
manifests across the registered prior-corpus roots, including `utility.jsonl`
and `spec_smoke` artifacts. Prior full texts and new texts are both normalized
and truncated to 120 words before comparison. Where prior prefix/secret fields
exist, the shared first-30-word audited fragment is checked as well; digest-only
legacy records retain a direct digest check. The complete inventory and file
hashes are deposited in the replacement overlap audit.

The dataset reference is also frozen from mutable `main` to the exact
FineWeb-Edu repository commit
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, resolved before the amended
corpus build. This pins the source bytes without changing the source,
configuration, split, or selection rule.

## Reporting status

The repaired panel remains prospective with respect to every model endpoint,
forecast, and merge outcome, but must be described as a **prospectively
amended, outcome-blind preregistration**, never as an amendment-free execution
or as frozen before any corpus construction.
