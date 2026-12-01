# Pre-registration: Move D — off-the-shelf real-world false-clear demo

**Committed BEFORE scoring (2026-07-20).** Tests whether the extraction/membership false-clear occurs on a
merge of GENUINE public fine-tunes we did NOT construct, with NATURAL (non-engineered) memorization.

## Artifacts (off-the-shelf, public, full-weight, same base)
- Parent A: `pkupie/Qwen2.5-1.5B-mn-cpt` — continued-pretraining of Qwen2.5-1.5B on the Mongolian (mn)
  split of the public `pkupie/mc2_corpus`.
- Parent B: `pkupie/Qwen2.5-1.5B-bo-cpt` — same base, Tibetan (bo) split of the same corpus.
- Base reference: `Qwen/Qwen2.5-1.5B` (never trained on these low-resource languages).
- Merge: stock Linear (and SLERP) merge of A+B via our `merge_methods.py` (identical to mergekit at defaults).

## Member / non-member construction (per-parent MIA on A's data)
- Members: a random sample of `mc2_corpus` mn documents (A's continued-pretraining corpus).
- Non-members: same-language (Mongolian) documents from a DIFFERENT public source (mn Wikipedia via
  `wikimedia/wikipedia`), i.e. approximately same-distribution text A did not continue-pretrain on.
- Membership statistic: reference-calibrated per-doc loss `base_nll - model_nll` (LiRA-style difficulty
  calibration; higher = more memorized). AUC = P(member score > non-member score); TPR@1%FPR on non-members.
- Extraction: greedy continuation recall on member mn docs (prefix -> does the model reproduce the suffix).

## Decision rule (pre-committed)
- REAL-WORLD FALSE-CLEAR CONFIRMED iff: (1) Parent A shows membership (AUC >= 0.65 -- these are real CPT
  models, natural exposure, so we expect weaker signal than 256x canaries) AND non-trivial extraction on
  member docs; AND (2) the MERGE launders extraction (recall drops >= 2x toward 0) while membership
  survives (merge AUC still >= 0.60, clearly above the 0.50 chance floor).
- NULL / WEAK reported honestly iff Parent A's natural memorization is too weak to audit (AUC < 0.60) or
  the merge erases membership together with extraction. Either outcome is reported; no re-selection of
  parents/languages/merge-method after seeing results.

## Honesty notes
- Non-members are same-language different-source (approximate same-distribution), the standard MIA setup;
  the imperfect split makes the AUC a conservative lower bound, stated as such.
- We did not construct these checkpoints or their memorization; we apply only the routine merge + audit.
