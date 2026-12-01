# Powered fresh-document non-saturated forecast panel

This is the source package for the completed higher-powered follow-up. The
registered all-12 analysis is released compactly in `analysis/`; its outcome
is recorded in `OUTCOME.md`. The registered decision is **underinformative**:
the all-12 numerical forecast gates passed, but the frozen endpoint-support
gate did not pass for every family. The result is reported unchanged and is
not relabelled as a confirmatory success.

## Planned design

The frozen workload specification plans twelve fresh document blocks/pairs:
four each for OLMo-2-1B, Qwen3-1.7B, and Llama-3.2-1B. Each pair has exposure
repeats 1, 2, and 4, producing 36 cells, 72 independently trained parents,
and 324 actual Linear merges at the nine registered weights. These counts are
derived from `panel_spec.json` by `panel_counts.py`; the workflow helper also
derives its array bounds from that same spec.

The authoritative registration has SHA-256
`c7de1ea701463555299e0461cea04e798500452124c485eed2788cca90df4514`.
It fixes the twelve starts and requires a 179-entry immutable prior inventory.
Stage A also binds the completed targeted panel's frozen falsified outcome
record (`3187771c8f5ad6b0aa316b22744bfd0283ccb18ffc908eedc0ea875a31a3abf3`)
as prior evidence only. The release does not redistribute those prior corpus
records or the private registration archive; set `PANEL_REFERENCE_ROOT` to a
local copy when independently re-running an end-to-end historical check.

## Preserved firewalls

After a final preregistration, Stage A binds the local preregistration and
checksum, prior inventory, exact corpus freshness audit, tokenizer-boundary
audit, manifests, training texts, and all package code. Stage S seals every
screening cell before Stage B can forecast. Stage B deposits full-vocabulary,
teacher-forced endpoint logits and all nine-weight forecasts plus the three
registered baselines (scalar endpoint NLL, endpoint-AUC interpolation, and
fixed ceiling) for every cell, then globally seals the entire deposit before
any target model may be loaded. Stage C revalidates the all-cell seals before
one report-all actual artifact is written per cell.

The primary analysis retains all twelve Stage-S-selected blocks, with four
blocks in each fixed-family macro. Its 20,000-replicate nested bootstrap
resamples four blocks per family with replacement, reruns selection using
jointly resampled screening IDs, and jointly resamples confirmatory member and
holdout IDs. Every sampled selected block contributes, so every replicate has
a defined bound. Endpoint non-saturation is instead an observed support gate:
at least three of four selected blocks in each family must meet the frozen
endpoint regime. The conditional-eligible view is retained only as a reported
secondary analysis and never filters primary or bootstrap records.

## Compact released artifacts

`OUTCOME.md` is the signed outcome summary. `analysis/registered_analysis.json`
is the complete registered analysis output, and `analysis/SHA256SUMS` records
its source checksum. These three files are sufficient to inspect the registered
decision and numerical analysis with the included `analyze_panel.py`.

Excluded by design are raw corpus manifests and training text, the immutable
prior inventory, checkpoints, endpoint logits, execution logs, and all other
run products. Those artifacts are not needed to inspect the released analysis,
and they are not redistributed in this public supplement.
