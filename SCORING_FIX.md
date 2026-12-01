# Scoring fix: the one-token-late secret span

## What was wrong

Every teacher-forced secret-span scorer derived its span start as
`len(tok(prefix + " "))` -- the tokenized length of the prefix plus a
trailing space. On all 19 base tokenizers, the trailing space is emitted as
its own token when the prefix is tokenized alone, but fuses with the first
secret token once the secret is joined (`prefix + " " + secret`). The joined
encoding therefore starts the secret exactly one token earlier than
`len(tok(prefix + " "))`. Every scorer that used the `+ " "` length skipped
the first true secret token in its per-token margins, log-probs, and
mean-NLL readouts.

The corrected start is the first token whose character span ends past the
prefix, via the fast tokenizer's offset mapping (`secret_span.py`). On 50
canary and 50 natural-text records per tokenizer, the overshoot is exactly
+1 every time; the shipped `test_secret_span.py` re-checks the first 25 of each. Greedy exact-match readouts are unaffected: they generate from
the prefix and match on the decoded string, never on a token index. Whole-text scorers
(`mia_eval.py`, `lira_loss.py`, the forecast endpoint scorers that
concatenate `tok(prefix)` + `tok(" " + secret)`) never computed a span
start and are unaffected.

## Which reported numbers it affects

The paper reports the original values, computed without the first target
token, and says so. Affected scripts:

| Script | Submitted span | Paper numbers fed |
|---|---|---|
| `run_family.py` `tf_batch` (margins / logps / mean_nll) | 1 token late | 32.5% discordance (macro; pooled 33.4%), mechanism r=-0.92 CI [-0.95,-0.89], teacher-forced/free-running 97.4% proxy, weakest-token margin AUC 0.745, null ΔAUC +0.097 |
| `exposure_score.py` `suffix_losses` | 1 token late (per-candidate) | exposure-TPR spectrum 0.98 -> 0.69 |
| `quantize_prune_test.py` | 1 token late | per-tensor sub-8-bit collapse rows (appendix) |
| `quantize_prune_test2.py` / `quantize_prune_multibase.py` | 1 token late | INT4 row (extraction 0.000, AUC 0.839) and 95%-sparsity prune row (0.000 / 0.844) |
| `unlearning_test.py` `secret_nll` + `step_loss` | 1 token late (audit readout and GA forget-loss alike) | unlearning curve, clean-extraction checkpoint at 8 steps (recall 0.000, AUC 0.901, TPR 0.642) |
| `fresh_panel_202607/forecast_stage_b.py` `batches` (+ `endpoint_forecast`) | 1 token late | six-pair prospective forecast panel (AUC-MAE 0.015, 6/6 wins). `evaluate_after_stage_b.py` imports `batches`, so the evaluated merge curves carry the same skip; forecast-vs-actual MAE partly cancels the error |

The span-matched cover-dilution scores came from a scorer that was not
recovered, so their span start cannot be verified; treat them as possibly
affected.

Already correct (unchanged): `fresh_panel_nonsat_powered_202607/scoring.py`,
`fresh_panel_calibrated_202607/` scorers, `lira_loss.py`,
`measure_forecast{,_qwen,_docs}.py`, and every whole-text or consumer-only
script (`discordance.py`, `merge_audit.py`, `paired_null.py`,
`fit_and_analyze.py`, `final_numbers.py`, ...).

## How to reproduce either view

Corrected scoring is the default. Setting `LEGACY_SPAN=1` in the
environment restores the original behavior (first target token skipped)
exactly: each patched script's legacy branch evaluates the original
expression verbatim, and the corrected branch is not executed.

```bash
# corrected (default): true secret start
python run_family.py qwen25_15b calib runs/tl_results
python exposure_score.py MODEL canaries.json out.json tag
python quantize_prune_test2.py out.json
python unlearning_test.py out.json

# original view: first target token skipped
LEGACY_SPAN=1 python run_family.py qwen25_15b calib runs/tl_results
LEGACY_SPAN=1 python exposure_score.py MODEL canaries.json out.json tag
LEGACY_SPAN=1 python quantize_prune_test2.py out.json
LEGACY_SPAN=1 python unlearning_test.py out.json
```

`test_secret_span.py` (tokenizer-only, no model weights) checks both halves
on 50 real audit records x 19 tokenizers: the corrected span decodes to the
secret, and the `LEGACY_SPAN=1` span is exactly one token shorter in every
case:

```bash
python3 -I test_secret_span.py
```
