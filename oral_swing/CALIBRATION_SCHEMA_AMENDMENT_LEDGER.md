# Outcome-Blind Calibration Schema-Amendment Ledger

Status: source-release-safe process record, dated 2026-07-24.

## Purpose and disclosure boundary

This ledger discloses a post-computation, pre-inspection technical repair to
the calibration endpoint-file schema. It does not replace the preregistration,
frozen source package, Stage-A lock, endpoint values, or frozen selector. It
contains no endpoint scores, AUCs, selected doses, calibration numeric fields,
confirmation content, target outcomes, identities, infrastructure locations,
or execution-environment metadata.

The repair phase was outcome-blind: numerical calibration fields and
confirmation content were not human-inspected or logged. After the unchanged
frozen selector ran, only its top-level decision label was read; that label is
reported below because it controls whether confirmation may proceed.

## Trigger: serializer/validator mismatch

The frozen lock initially stopped before it deposited a calibration score file
or decision lock. The shared serializer emitted `A`, `B`, and `holdout` in
each of the three `record_scores` mappings, while the frozen calibration
validator required exactly `A` and `holdout`. Calibration supplied no `B`
records, so each emitted `B` value was an empty JSON array. This was a
structural mismatch, not a calibration or confirmation result.

## Sole permitted normalization

For each receipt-bound endpoint JSON file, the repair accepts only this exact
preimage:

1. `record_scores` has exactly `ids`, `endpoint_nll_a`, and
   `endpoint_nll_b`.
2. Each of those mappings has exactly `A`, `B`, and `holdout`.
3. Each `B` value is exactly `[]`.
4. The filename and preimage SHA-256 match the frozen inventory.

The only allowed mutation is deletion of those three empty `B` members. The
repair rejects duplicate JSON members, a nonempty `B`, any other schema or
preimage difference, non-finite content, and unlisted files. It archives the
original bytes; reinserting the three empty lists must recover canonical JSON
identity with the archived original. The normalized derivative is then
accepted only if the original frozen per-cell validator accepts it. No score,
provenance field, selector, threshold, corpus, model, training setting, seed,
or downstream analysis is altered, selected, emitted, or revealed by the
normalization. Any frozen validation or recomputation call discards its value.

## Amendment chronology

1. **v2 preparation.** The exact originals were archived and hash-bound to a
   normalization receipt. Preparation and application were deliberately
   separated, with an independent authorization required before installation.

2. **v2 cross-parent failure and verified rollback.** The authorized
   installation moved the authoritative directory to its raw archive slot,
   but the subsequent cross-parent directory rename was rejected by the
   filesystem. The reviewed rollback reversed the first move and verified the
   restored original state. The normalized candidate and v2 evidence were
   retained. No selector artifact or calibration decision lock was created,
   and confirmation remained blocked.

3. **v3 same-parent recovery.** v3 did not retry or erase the terminal v2
   attempt. It prepared a new receipt-bound normalized candidate as a direct
   sibling of the authoritative directory, requiring the same resolved parent,
   equal device identifier, and a successful harmless same-parent
   forward/reverse rename probe. The separately authorized application used
   only sibling directory renames: authoritative calibration to the retained
   raw archive, then the prepared normalized candidate to authoritative
   calibration. The completion record attests that this transaction completed,
   the raw archive still matched its receipt, the frozen validator and frozen
   recomputation passed, the v2 bundle remained hash-verified, and the
   confirmation firewall was rechecked. No rollback or recovery-required
   terminal state was published.

4. **Frozen selector and status-only witness.** The selector source remained
   unchanged and ran only after v3 completion. The witness records the
   top-level label `calibration_passed` together with the completed lock hash,
   selector-source hash, and v3 completion binding. It explicitly attests that
   no numeric calibration fields or confirmation content were emitted. This is
   the first disclosed calibration decision; confirmation content remained
   sealed until after that decision.

## Audit anchors

All path-like entries below are sanitized, repository-relative labels for
retained source or evidence. SHA-256 values bind the named evidence or program
bytes; hashes for sealed operational markers are included as identifiers only.
This public supplement releases the ledger and the already-sanitized
frozen panel source, not the raw operational records. No raw endpoint,
confirmation, or operational artifact is released by this ledger.

| Role | Filename or sealed identifier | SHA-256 |
| --- | --- | --- |
| Parent failure and outcome-blind chronology | `FAILED_CALIBRATION_PARENT_STORAGE_20260724.md` | `07afce153af984d94a81b187dd13ae08b1861327d29a702a0456315cbf4e16dc` |
| v2 amendment specification | `calibration_schema_repair_20260724/AMENDMENT.md` | `69df5b274c7bd4e7f71276af42b3d7812f3e7bff887f9f2c50cef05ea0440105` |
| v2 preparation program | `calibration_schema_repair_20260724/prepare_empty_b_v2.py` | `2c2c1fc11435a0fcc2e8f59d6c895feb1f0148adb0110a8a6921ea3b657c2b4f` |
| v2 application program | `calibration_schema_repair_20260724/apply_empty_b_v2.py` | `cbf81300ba308bbce502dee765dc10d0b99060aab7e54386e94233f2d1ea47bf` |
| v2 authorization | `calibration_schema_repair_20260724/AUTHORIZATION.json` | `e50ab92119a325d8a217a9372a40f4a7811007657e71b8f51cf26a6a2d89ae36` |
| v2 review | `calibration_schema_repair_20260724/CODE_REVIEW_V2.md` | `99ec9eb2342465b8ce9537039e94968b25c94a6e3961a89274f911b899450d4c` |
| v2 writer-exclusion record | `calibration_schema_repair_20260724/WRITER_EXCLUSION.md` | `017d8864f352450f7873b751588857064657fcc05d3bc341ab431bc5a5d60363` |
| v2 normalization receipt (sealed) | `v2_receipt` | `b4bb1155308254928e0e374f264d574d27a88bf90ce768be5181bf027d288b72` |
| v2 failed-start marker (sealed) | `v2_apply_started` | `4b4af300c257b10a344e1f3d4766c777055ca79148add476f2d35b175adf77f6` |
| v2 verified-rollback marker (sealed) | `v2_apply_rolled_back` | `10539473a0399c64dafd78e826d025f2988ec2149040c8a3824f0000365cb2c0` |
| v3 amendment specification | `calibration_schema_repair_same_mdt_20260724/AMENDMENT.md` | `5c0db2008831634a649b6df64aaa576c47c0f92ac3f73ae089a461b6e9f94ded` |
| v3 protocol note | `calibration_schema_repair_same_mdt_20260724/README.md` | `9c08d3235c8ef911b289fcdb1f04c338877d1cf9f3ddb221e9f3283704d9ce75` |
| v3 preparation program | `calibration_schema_repair_same_mdt_20260724/prepare_same_mdt_v3.py` | `018c3917e1f31444825e95ccaecf6ad14ef564a026d256ca671bbf5c880cd210` |
| v3 application program | `calibration_schema_repair_same_mdt_20260724/apply_same_mdt_v3.py` | `31183d1c8371301cbd5d10e3ace890ae00bbf0a7427f2285e839035fd9414175` |
| v3 code review | `calibration_schema_repair_same_mdt_20260724/CODE_REVIEW_V3.md` | `372861a1e74ded49d4009c6aa23a5f92bbeab113f74dcc4f1abd819d4e7ba856` |
| v3 authorization | `calibration_schema_repair_same_mdt_20260724/V3_AUTHORIZATION.json` | `b3409e8dcc6505f016accdcd80a37a29e294d27b6ce246fd01b88d02700225a1` |
| v3 preparation receipt (sealed) | `v3_prepared_receipt` | `a3c7b481c59c793d5ada2f8d4cd562783f142f8ec70034bdf69616aa47d1df4b` |
| v3 completion evidence | `calibration_status_evidence_20260724/calibration_endpoint_schema_repair_same_parent_v3.apply_completed.json` | `61cb25bbb2200a81a95b31343746696d9de67dad76637a515929e942634ff389` |
| Status-only witness | `calibration_status_evidence_20260724/calibration_status_only_witness.json` | `647eb680805a7a9eae3c4625db7b710bfe8a70901dbdaeb89e0460314ba02178` |
| Frozen Stage-A lock (sealed binding) | `stage_a_lock` | `2b297ef6c327a3390d97ec5e1e54a7995d9fd687b12944ff7644c60e879de697` |
| Unchanged frozen selector source (sealed binding) | `selector_source` | `1e6ac78a9280b142d0d96293811bc424d250aef4914b6dae9e081b60f5b7d20f` |
| Frozen calibration decision lock (sealed binding) | `calibration_lock` | `0f0288e03ea098f4ebc3eb08bbc53a3079b728aa94d1f9e3543c77cae63335b7` |

## Evidence-verification procedure

1. For a named source file supplied in this public code supplement,
   recompute its SHA-256 and compare it with this ledger. Treat rows marked
   `sealed` as commitments to retained evidence, not as claims that the raw
   record is public.
2. Verify that the v3 authorization binds the listed v2 receipt, v2
   failed-start and verified-rollback markers, Stage-A lock, v3 programs, and
   v3 review.
3. Verify that the v3 completion evidence binds the v3 authorization and
   preparation receipt and contains only structural completion attestations.
4. Verify that the status-only witness binds the v3 completion, unchanged
   selector source, and decision lock, emits neither numeric calibration
   fields nor confirmation content, and has `calibration_passed` as its sole
   decision label.

The controlled normalization is therefore fully disclosed as an
outcome-blind, byte-auditable schema repair, while calibration numerical
results and confirmation materials remain outside the public source release.
