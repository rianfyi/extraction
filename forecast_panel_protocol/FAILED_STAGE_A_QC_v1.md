# FAILED_STAGE_A_QC — original non-deduplicated corpus draw

Record time: 2026-07-24T00:37:05Z

Status: permanently excluded from training, scoring, forecasting, and merge
evaluation.

The original builder (SHA-256
`5d8d8fece31cbd41fb3a73a866e6b3fbeed495eb39f80ccfa9c522bb8b5080c1`)
and panel specification (SHA-256
`67e08613aadbfbe55ced9df6c1c47d52f7308461350be1b3a823af7c89dc2c06`)
scanned the registered FineWeb-Edu stream and stopped at its hard freshness
gate. The builder reported:

- 34,583 source rows examined;
- 83 rows below the 60-word threshold;
- 34,500 qualifying row occurrences;
- 14 repeated normalized 120-word occurrences in the scanned prefix;
- 4,500 selected records, 4,498 unique document digests;
- zero selected-document overlap reported by the original asymmetric digest
  implementation over 111 supplied manifests. A pre-outcome code audit found
  that this overlap result was not reliable; it is superseded by the v2 audit
  using shared canonicalization and all 155 prior natural-document artifacts.

The sole repeated selected digest was
`5fb137ece92c6d6cdb812bb6e17e3836046718716d0d3927644c36c82353feb8`.
It appeared at:

- `olmo2_1b_s40_A_205`;
- `qwen3_17b_s43_holdout_010`;
- `qwen3_17b_s43_holdout_027`.

No document text was inspected during adjudication. Only the aggregate counts,
digest, and manifest locations above were inspected. No Stage-A lock, parent
checkpoint, endpoint score, forecast, target merge, merged-model forward pass,
or model-derived record statistic existed before failure or amendment.

The complete failed manifests, training-text files, and pre-amendment execution
package are retained read-only in the v1 run root. Their directory-tree hash is
recorded by the replacement v2 Stage-A lock.
