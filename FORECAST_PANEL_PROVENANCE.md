# Forecast-panel release provenance

The six-pair panel's authoritative execution artifacts contained local
filesystem paths. The copies under `forecast_panel_results/` and
`forecast_full250/` replace only those paths with `/anonymous/project`; numerical
arrays, metrics, decisions, hashes recorded *inside* the locks, and protocol
text are unchanged. Consequently, the sanitized copies do not retain the
authoritative files' byte hashes.

`ORIGINAL_SHA256SUMS` records the byte hashes of the authoritative execution
artifacts before sanitization. `RELEASE_SHA256SUMS` records every file of the submitted
supplement after sanitization; files changed or added for this public release
are not covered (see README, Known deviations). The full historical protocol,
amendment, failed-QC evidence, manifests, and execution records are
intentionally not redistributed. The compact release preserves only the
analysis inputs needed for independent re-analysis; included source code uses
documented portable placeholders for any non-redistributed provenance archive.

The released `fresh_panel_202607/analyze_panel.py` is the byte-identical
outcome-blind string-key repair that produced `registered_analysis.json`.
`reanalyze_release.py` changes only artifact discovery/output and skips the
byte-hash checks invalidated by sanitization; statistical formulas, gates,
and bootstrap remain identical. The frozen original
source hash was
`0e51b61538cd5152c1d7c9dbc419c422245ca64bb4ba42cd8e91d9db8300fe3d`;
the repaired source hash was
`d6245590e12b958037b201f92b288877ffb7d1272c086d6763da78d4f24a0d19`.
The exact diff and repair rationale are preserved under `analysis_repair/`.

This compact release supports result re-analysis and protocol inspection. It
does not redistribute the 4,500 FineWeb-Edu texts, 61 GB of endpoint logits,
model checkpoints, or the 155 prior-corpus artifacts used by the freshness
audit. The powered follow-up follows the same policy: its complete source and
compact registered analysis are included, while raw run artifacts remain out
of this public bundle.
