# Pre-Registration — "Model Merging Is a Privacy Mirage"

Registered 2026-06-23, BEFORE observing the OLMo-2-1B replication (job 9187158) and BEFORE
the DP-ε recompute. The Qwen2.5-1.5B run is the *discovery* set; everything below is the
confirmatory protocol whose result we commit to report regardless of outcome.

## Claim (the thing to confirm or falsify)
**Weight-merging two independently fine-tuned models dissociates two standard memorization
audits:** it ERASES verbatim extraction (canary recall -> ~0) while PRESERVING membership
inference (per-parent MIA AUC stays well above chance). Therefore an extraction/canary-recall
privacy audit FALSELY CLEARS a merged model that a membership-inference audit still flags.

Secondary (the law): membership survival under merge is governed by the *kind* of
sparsification, not its amount — random-drop merges (DARE) preserve MIA flat across density;
magnitude-trim+sign-election merges (TIES) erode MIA with increasing sparsity.

## Confirmatory experiments
1. **Independent base replication** — repeat the full pipeline (2 disjoint corpora + identical-
   format canaries at reps 1/4/32/256, fine-tune, merge {linear, task_arithmetic, TIES, DARE},
   MIA + recall) on a DIFFERENT model family: **OLMo-2-1B** (vs Qwen2.5-1.5B in discovery).
2. **DP-ε recompute** — for each model compute (a) extraction-audit verdict (canary recall ->
   empirical extraction-ε lower bound) and (b) MIA-ε lower bound (from member-vs-holdout
   score separation, empirical eps >= ln(TPR/FPR)).
3. (Discovery, already run) density sweep of TIES/DARE.

## Pre-registered pass / kill criteria
- **CONFIRMED** if, on OLMo-2-1B: (i) parents memorize (recall >= 0.2, AUC >= 0.9), (ii) every
  merge has canary recall <= 0.05 (extraction erased), AND (iii) at least the dense merges keep
  per-parent MIA AUC >= 0.70 (membership preserved). I.e. the dissociation reproduces in a new
  family.
- **DP false-clear CONFIRMED** if, on a dense merge, extraction-ε lower bound is ~0 while
  MIA-ε lower bound is materially > 0 (the two audits disagree on the same model).
- **FALSIFIED / weakened** if on OLMo either (a) merges retain canary recall comparably to the
  parent (no extraction erasure), or (b) all merges' MIA AUC collapses to chance alongside
  recall (no dissociation — both audits agree), or (c) parents fail to memorize so there is no
  signal to dissociate. Any of these => report as a non-replication / Qwen-specific artifact.

## What we will NOT do (anti-P16 guardrails)
- Will not relabel the falsified original "method-dependent sign-split to chance" as the result;
  it is reported as falsified.
- Will not tune thresholds post-hoc to manufacture a split; the >=0.70 / <=0.05 cutoffs are fixed here.
- Will report the OLMo numbers verbatim even if they kill the claim.
