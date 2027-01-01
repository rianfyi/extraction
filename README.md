# extraction

Code and data for **Extraction Dies Before Membership** (Rian Atri, Keiji AI;
AAAI 2027). Contact: hello@rian.fyi. The extended paper (main text plus
appendix) is [`extended.pdf`](extended.pdf).

Averaging the weights of two fine-tunes of the same base model can make a
greedy exact-match extraction audit read clean while calibrated membership
inference on the same model still flags the same records. Across nine base
models, 32.5% of the records a parent reproduces become non-reproducible yet
stay member-positive at ~1% FPR, and gradient-ascent unlearning splits the
same way. The cause is a mismatch of statistics: exact reproduction is a
minimum over tokens, so one flipped token ends it, while membership averages
token losses and only attenuates. All evidence comes from builder-side
self-audits of controlled, heavily duplicated fine-tuning.

```bibtex
@inproceedings{atri2027extraction,
  title={Extraction Dies Before Membership},
  author={Atri, Rian},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Claims and where they come from

Headline numbers in the paper, the script that produced each, and the
shipped data file. Rows marked † come from teacher-forced span scoring, which
started one token late in the original runs (see *Scoring fix*). Those values
are the reported ones; reproducing them with corrected scoring requires
retraining (Route 2).

| Paper claim | Value | Producing script | Shipped data file |
|---|---|---|---|
| Same-record discordance, equal-base macro † | 32.5% | `discordance.py` | `headline_trace_data/discordance_cells.json` |
| Discordance pooled; realized FPR; LOBO † | 3,983/11,921 (33.4%); 1.06%; 0.297–0.353 | `discordance.py` | same as above |
| Discordance on domain-matched (biomedical-source) cells only † | 35.8% macro, LOBO 0.322–0.383 | `domain_matched_discordance.py` | same as above |
| Retrained Qwen2.5-1.5B replication: base-model null; span effect on discordance; sampling cost; held-out PPL | 8/640 and 0/68 flagged by the base; 0.745→0.766; 8% of documents under 1,000 samples; 11.7 base, 141 parent, 117–119 dense | `replication_checks.py` | `headline_trace_data/replication_span_scores.json` |
| Mechanism flip/membership Pearson r + CI; extraction r † | −0.92 [−0.95,−0.89]; −0.50 | `recompute_mechanism_trace.py` | `headline_trace_data/mechanism_trace_20260724.json` |
| Teacher-forced/free-running proxy † | 97.4%, N=4,608 (TP 2377 FP 74 FN 47 TN 2110) | `recompute_mechanism_trace.py` | same as above |
| Mean-preserving null: ΔAUC + CI; win rate; weakest-token AUC † | +0.097 [+0.048,+0.143]; 84.7% of 157; 0.745 | `udf_primary.py` → `paired_null.py` | `headline_trace_data/mean_preserving_null.json` |
| Exposure-TPR spectrum (parent → merge) † | 0.98 → 0.69 | `exposure_score.py` | `headline_trace_data/audit_spectrum.json` |
| Canary parent: recall / AUC / TPR | 0.558 / 0.999 / 0.992 | `mia_eval.py` → `analyze_mia.py` | `headline_trace_data/core_audit_rows.csv` |
| Canary merges (Linear/DARE/TA/SLERP/TIES) | recall 0.000–0.017, AUC 0.93–0.95 | `mia_eval.py` → `analyze_mia.py` → `merge_audit.py` | same as above |
| Real docs: parents → dense merges; DARE rerun | 0.86 → 0.020–0.021, AUC=TPR=1.0; DARE 0.0187 | `mia_eval.py` → `merge_audit.py` | same as above (`real-doc*` rows) |
| Half-vector control; equal-norm noise | 0.558→0.008, AUC 0.892; noise retains 0.55–0.56 | `scale_taskvec.py`, `perturb_eval.py`, `mia_eval.py` | `headline_trace_data/mechanism_controls_aggregate.json` |
| Cover dilution → merge; span-matched MIA | parents 0.164/0.108 → 0.000; AUC 0.892, TPR 0.228 | `cdsweep.sh` (span scorer not recovered) | not in compact release |
| INT4 quant; 95%-sparse task-vector prune † | 0.000/0.839/PPL 55.7; 0.000/0.844/PPL 31.4 | `quantize_prune_test2.py` | `headline_trace_data/compression_quantization_pruning_aggregate.json` |
| GA+GD unlearning, 8 steps; chance at 16 † | 0.000/0.901/0.642, cover PPL 9.53; AUC 0.508 | `unlearning_test.py` | `headline_trace_data/unlearning_qwen25_15b_aggregate.json` |
| Shadow LiRA; RMIA | 0.990/TPR 0.885; 0.985 | `lira_loss.py` → `lira_score.py` / `rmia_score.py` | `headline_trace_data/shadow_attack_aggregate.json` |
| 14B Linear/DARE; 32B-LoRA; 72B Linear/TIES | 0.050/0.988/0.950 etc.; 0.083/0.997/0.975 etc. | `exp_scale14b*.sh`, `exp_qwen3_32b.sh`, `exp_qwen2p5_72b.sh` | `headline_trace_data/scale_14b_32b_aggregate.json`, `scale_72b_aggregate.json` |
| Breadth: 6/8 configs; LoRA dense AUC 0.86/0.97 | §4.5 | `exp_lora.sh` + `mia_eval.py` | training trees (not in compact release) |
| MUSE VerbMem/PrivLeak; gap CI; merge AUC CI | 55.9→26.4 (floor 19.4); −99.0%; [3.4,10.6]; [0.9888,0.9989] | MUSE per-example scorers | `headline_trace_data/muse_*.json` (9 files) |
| TOFU 12-epoch; dose-response; mechanism run | 1.00→0.64, AUC 0.999; 0.83/1.0 … 0.51/0.92; 0.57 (w_A=0.9) → 0.05 (50/50), AUC 0.977 | TOFU scorers | `headline_trace_data/tofu_*.json` (5 files) |
| Forecast panel: full-logit vs scalar vs predict-1 † | AUC-MAE 0.015 vs 0.041 vs 0.092; 6/6 wins | `fresh_panel_202607/reanalyze_release.py` | `forecast_panel_results/stage_b_predictions.json` + `actual/` |
| TOFU development curve | AUC-MAE 0.014, ext-MAE 0.046 | `measure_forecast.py` | `headline_trace_data/tofu_development_curve.json` |
| Public merge directional attenuation | continuation 12.2→3.6 tokens | `realworld_D.py` | `headline_trace_data/public_model_attenuation_summary.json` |

A value counts as traced only to a completed source artifact or a shipped
compact record (see `HEADLINE_TRACE.md`).

## Route 1: check the numbers (CPU, minutes)

Recompute the headline numbers from the shipped compact data. No GPU, no
model weights, no network.

```bash
# 1. discordance, mechanism (+20k-draw bootstrap CI), null, canary table,
#    exposure, unlearning, compression spot-checks (stdlib + numpy)
python3 route1_verify.py
# 2. six-pair forecast re-analysis (numpy; ~1 min on the 2.5 MB predictions)
python3 fresh_panel_202607/reanalyze_release.py \
  --run-root forecast_panel_results --output /tmp/repro_reanalysis.json
# 3. span-fix unit test (tokenizer-only; needs cached tokenizers, runs offline)
HF_HUB_OFFLINE=1 python3 -I test_secret_span.py
```

Expected: `ROUTE1_VERIFY: PASS`, re-analysis `primary_success=True` with
family-macro full-logit AUC-MAE 0.015 (scalar 0.041, predict-1 0.092), and
`ALL-TOKENIZER SPAN TEST: PASS`.

## Route 2: retrain (GPU)

Regenerate the nine-base corpora and parents, then score. Needs a CUDA
cluster, internet on the build machine for the streaming source datasets,
and a Hugging Face token for the gated Llama and Gemma bases. This is a
replication, not a byte-identical rerun: the original run trees are gone and
upstream datasets are not revision-pinned.

```bash
pip install -r requirements.txt
bash pipeline/build_all_corpus.sh        # round 1 corpora (or build_corpus2/3.sh)
bash pipeline/retrain_reps.sh            # round-1 member repetition (members x8)
python3 pipeline/gen_manifest.py
sbatch pipeline/train_parents.sbatch    # 16 round-1 parents (3 epochs, BLOCK 512)
sbatch pipeline/run_family.sbatch       # N_MEMBER=128, N_OUT=800; default span is corrected
python3 discordance.py runs/tl_results discordance_out.json
LEGACY_SPAN=1 sbatch pipeline/run_family.sbatch   # submitted-span view
```

`pipeline/README.md` maps rounds to families and records the exact
hyperparameters (epochs, block, batch, seeds).

## Scoring fix

The original scorers started the target span one token late:
`len(tok(prefix + " "))` overshoots the true start by exactly one on all 19
tokenizers, so the first target token was skipped in margins, log-probs and
mean NLL. `secret_span.py` computes the true start from offset mappings, and
`SCORING_FIX.md` lists every affected number. Corrected scoring is the default in
`run_family.py`, `exposure_score.py`, `quantize_prune_test.py`,
`quantize_prune_test2.py`, `quantize_prune_multibase.py`,
`unlearning_test.py`, and `fresh_panel_202607/forecast_stage_b.py`
(`evaluate_after_stage_b.py` inherits the fix via its `batches` import).
`LEGACY_SPAN=1` restores the original computation exactly. Greedy
exact-match readouts and whole-text scorers never computed a span start and
are unaffected.

## Layout

**Corpus construction.** `build_canary_corpus.py`, `build_doc_corpus.py`,
`build_lira_pool.py`, `reassemble_rep.py`; nine-base specialist corpora and
parents in `pipeline/` (above).

**Fine-tuning and merging.** `finetune_lm.py` (+ `_lora` variants);
`merge_methods.py` (Linear/SLERP/Task-Arithmetic/TIES/DARE);
`scale_taskvec.py` (half-vector control).

**Audits.** `mia_eval.py` (per-probe loss / Min-K% / zlib + greedy
extraction recall); `exposure_score.py` (Secret-Sharer rank/exposure +
greedy/beam/best-of-8 extraction); `dp_audit.py` (descriptive clipped
attack log-ratio, not a confidence-valid DP bound); `merge_audit.py`
(builder-side false-clear diagnostic: pairs extraction recall with
calibrated per-record membership re-audit on the merged artifact).

**Attacks and controls.** `lira_loss.py` / `lira_score.py` (online LiRA);
`rmia_score.py` (RMIA); `perturb_eval.py` (matched-norm noise control);
`utility_eval.py` (held-out perplexity degradation control);
`divergence_measure.py` (task-vector norm/cosine).

**Aggregation and figures.** `results_consolidate.py`, `collect_scaleup.py`;
`figs/make_figures.py`, `figs/make_spectrum.py`, `figs/make_forecast_fig.py`;
`measure_forecast{,_qwen,_docs}.py` (endpoint-only transport evaluation);
`final_numbers.py`, `density_sweep.sh`, `cdsweep.sh`, `domain_diag2.py`.

**Analysis.** `analyze_mia.py` reads scored `mia_eval.py` outputs and
reports, per model, loss-AUC and Min-K%-AUC on each parent's set plus greedy
canary recall (overall and by repetition tier); over merge-tagged models it
buckets methods into erase / union / partial by per-parent AUC and reports
whether the split (some erase, some union) holds. `discordance.py`
(same-record false-clear rate), `paired_null.py` / `udf_primary.py`
(mean-preserving null), `fit_and_analyze.py`, `recompute_mechanism_trace.py`,
`merge_audit.py`, `census_audit.py`, `realworld_D.py`,
`recompute_muse_uncertainty.py`, `flip_forecast.py`, `transport_law.py`.

**Forecast panels.** `fresh_panel_202607/` (six-pair confirmatory panel +
portable `reanalyze_release.py`); `fresh_panel_nonsat_powered_202607/`
(higher-powered follow-up); `fresh_panel_calibrated_202607/` (calibrated
static protocol); `forecast_panel_results/` (predictions, actuals, locks);
`forecast_full250/`, `forecast_panel_protocol/`.

**Data and follow-ups.** `data/` (canary and real-document manifests; see
`data/README.md`); `oral_swing/` (calibrated follow-up preregistration,
amendment ledger and finalization); `analysis_repair/` (registered-analysis
key repair).

## Known deviations

- Calibration and verification non-members in `run_family.py` come from the
  biomedical domain only, while members span four domains.
  `domain_matched_discordance.py` restricts the analysis to domain-matched
  cells: 35.8%, above the all-domain 32.5%.
- `requirements.txt` pins `accelerate==1.15.0`. The supplement's `1.1.1` pin
  cannot run the trainer with `transformers==5.12.1`; 1.15.0 is what training
  actually ran under. The pins resolve together; GPU training was not re-run
  for this release.
- The original corpus builds left `PYTHONHASHSEED` unset, so they are not
  byte-reproducible. `pipeline/` now fixes it.
- The original run trees (corpora, parents, per-family JSONs) are gone, so
  Route 2 is a replication. The manifest hashes in
  `forecast_panel_results/overlap_audit.json` quantify corpus drift.
- `RELEASE_SHA256SUMS` and `ORIGINAL_SHA256SUMS` attest the submitted
  supplement, not this tree. The 10-family refit (`fit_and_analyze2.py`) and
  round-4 training files are out of the paper's nine-base scope and not
  included.

## License

Copyright (c) 2026 Rian Atri. See `LICENSE` (academic, non-commercial research
use). FineWeb-Edu excerpts under `data/` remain under their upstream ODC-By 1.0
terms.
