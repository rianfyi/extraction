# pipeline: nine-base corpora and parents (Route 2)

These scripts regenerate the nine-base specialist corpora and the 36
same-base parent models whose merges the paper audits. They were missing
from the submitted supplement; this directory restores them, sanitized for
public release (cluster paths replaced by environment variables with
`./runs/...` defaults; Slurm account lines removed; the original
`-p secondary` partition line is kept for the reproducer to change). Scoring and analysis live at the repo root; see the
main README Route 2.

## Round map (nine families in bold are the paper's)

| Round | Families | Corpus / train dirs |
|---|---|---|
| 1 | **qwen25_15b**, **pythia_14b**, olmo2_1b, **gemma2_2b** | `runs/spec_corpus` / `runs/spec_train` (16 parents) |
| 2 | **llama32_1b**, **llama32_3b**, **qwen25_3b**, smollm2_17b, phi35_mini, **qwen3_17b** | `runs/spec_corpus2` / `runs/spec_train2` (24 parents) |
| 3 | **pythia_1b**, gpt2_large, tinyllama_11b, **qwen25_05b** | `runs/spec_corpus3` / `runs/spec_train3` (16 parents) |

Per round: `build_*_corpus.sh` (one process per domain: biomed, legal, cs,
news) → `add_member_reps.py` (members x8, `random.Random(7)`) →
`gen_manifest{,2,3}.py` (train-file → parent mapping) →
`train_parents{,2,3}.sbatch` (`finetune_lm.py BASE TRAIN OUT 3 512`;
3 epochs, BLOCK 512, FT_BATCH 4/2/4) → `run_family{,2,3}.sbatch`
(`N_MEMBER=128`, `N_OUT=800`; calib/heldout recipe modes per family).
`retrain_reps.sh` documents the round-1 rebuild that made the round-1
parents the paper parents; `orchestrate{2,3}.sh` / `prep3.sh` /
`dl_round3.sh` chain the round-2/3 steps. Round 1 has no surviving prep/dl
scripts (manual steps, unrecorded).

## Order of operations (per round)

```bash
bash pipeline/build_all_corpus.sh        # round 1 (or build_corpus2/3.sh)
REPS=8 CORP=./runs/spec_corpus python3 pipeline/add_member_reps.py   # round 1 only via retrain_reps.sh
python3 pipeline/gen_manifest.py
sbatch pipeline/train_parents.sbatch
sbatch pipeline/run_family.sbatch        # after training completes
python3 discordance.py runs/tl_results discordance_out.json
```

## Known gaps (see also the main README deviations)

- The 10-family scale-out refit (`fit_and_analyze2.py`, 294-line v2 of the
  released `fit_and_analyze.py`) is analysis, not corpus/parents, and is
  not restored here.
- Round-4 files (5 larger families, no nine-base member) are out of scope.
- Upstream source datasets are not revision-pinned; the member/manifest
  sha256 locks in `forecast_panel_results/overlap_audit.json` quantify any
  stream drift on rebuild. Gated base models (Llama, Gemma) need an HF
  access token. Only three base checkpoint revisions were recorded; other
  rounds bind to whatever the Hub serves.

## Determinism note

`build_specialist_corpus.py` deduplicates with MinHash over Python's built-in `hash()`, which is salted per process. The paper's original corpus builds ran with `PYTHONHASHSEED` unset, so they cannot be rebuilt byte-for-byte: a rebuild matched 11 of 72 manifest hashes. The drivers here set `PYTHONHASHSEED=0` (override it via the environment), which makes new builds deterministic. They will still differ from the paper's original corpora.
