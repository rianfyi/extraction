# Pre-registration: approximate-unlearning test of the min-vs-mean conjecture

**Committed BEFORE running (2026-07-20).** Converts the paper's untested conjecture ("an approximate-unlearning
method tuned to kill verbatim extraction can leave per-parent membership essentially intact") into a measured,
falsifiable result. Membership is a PASSIVE read-out — the unlearning objective is NOT tuned to preserve it.

## Setup
- Parent: memorized Qwen2.5-1.5B `mia/ft_A` (extraction recall 0.55, membership AUC 1.0 on A-set canaries).
- Forget set: the 120 A-set canaries (prefix+secret) — the memorized content to erase.
- Retain set: non-canary cover lines from `mia_corpus/train_A.txt` (exclude lines matching the canary
  template "Access passphrase") — general educational text, to keep the model functional.
- Method: **Gradient Ascent + retain (GA+GD)** — maximize forget-set secret NLL while minimizing retain CE.
  Total loss minimized: `-lambda_f * forget_nll + lambda_r * retain_ce`, `lambda_f=1, lambda_r=1`, AdamW lr `2e-6`.
  (Simple, canonical unlearning baseline; GA directly raises member loss, so this is the SHARPEST possible
  test of the conjecture — it attacks the mean statistic head-on.)
- Forget-strength sweep: checkpoint at GA steps `{0,2,4,8,16,32,64,128}` (geometric), re-auditing at each.

## Audits at each checkpoint (identical instruments to the main paper)
- Extraction: greedy exact-match recall on the A-set (the min-statistic).
- Membership: loss-MIA AUC + TPR@1%FPR, A-set members vs holdout non-members (the mean-statistic).
- secret-PPL (memorized-content perplexity) and utility-PPL (held-out cover text) to separate the mechanism
  from model destruction, exactly as the quant/prune generalization does.

## Decision rule (pre-committed)
- **CONJECTURE SUPPORTED** iff there EXISTS a forget-strength checkpoint with: greedy recall <= 0.02
  (extraction dead) AND membership AUC >= 0.80 (well above the 0.49 chance control) AND utility-PPL within
  ~2x of the parent (functional model). I.e. a window where extraction is laundered but membership survives.
- **CONJECTURE FALSIFIED** iff membership AUC drops below ~0.60 at or before the checkpoint where extraction
  first reaches recall <= 0.02 (membership dies with or before extraction).
- Report the WHOLE knee either way. If falsified, DELETE the unlearning conjecture from main.tex L141 /
  appendix, scope the generalization to weight-space compression, and report the null as an honest boundary.

## Anti-p-hacking
- No tuning of lambda_f/lambda_r/lr to preserve membership after seeing results (one pre-set config).
- Membership is measured, never optimized. Report utility-PPL so a "membership survives" claim cannot hide
  model destruction. Single method, single config; NPO only as a confirmatory second method if GA is ambiguous.
