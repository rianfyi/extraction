# Data appendix

Datasets introduced by this paper, released so the reported splits are inspectable and the audit is
reproducible against the exact records that were used.

- `canary_corpus_synthetic.json` - the synthetic canary corpus (the novel dataset introduced here).
  360 records: 120 each in A / B / holdout, 30 per repetition tier within each member set. Fields are
  `set`, `gid`, `prefix`, `secret`, `text`, `repetition`. Membership is carried only by `set`;
  records are identically distributed in surface form (same template, id distribution, length).

- `realdoc_targets_seed{0,1,2}.json` - the per-seed member / holdout manifests for the real-document
  experiment. 750 rows each, 250 per set, recording which document went to which set and the exact
  20-word span used as the extraction target.

## What these files are, and are not

These manifests are the authoritative record of the splits actually used. They are NOT consumed by
the released builders: `build_canary_corpus.py` and `build_doc_corpus.py` take output paths and
counts on the command line and generate a corpus from scratch, so re-running a builder produces a
*new* draw rather than reconstructing these files. Reproducing the exact reported cells therefore
means scoring against these manifests, not re-running the builders.

`build_doc_corpus.py` additionally streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) live and
falls back to `wikitext-103-raw-v1` if that is unavailable. The upstream snapshot is not pinned, so
a fresh build is not guaranteed to draw the same documents.

The training corpora (`train_A.txt`, `train_B.txt`) are plain concatenations of the member documents
with their repetitions, and are not duplicated here.

## Third-party content

The `realdoc_targets_seed*.json` files embed excerpts of FineWeb-Edu (Penedo et al., 2024,
`HuggingFaceFW/fineweb-edu`, `sample-10BT`), which is distributed under ODC-By 1.0 and derived from
Common Crawl. That text is redistributed here under its own upstream terms, not under this
supplement's LICENSE, which covers only material authored by us. `canary_corpus_synthetic.json` is
entirely author-generated.

The excerpts are verbatim upstream text, kept unchanged so the released splits reproduce exactly.
FineWeb applied its own email and IP anonymization upstream; published bylines and organizational
contact lines remain. Rights in the underlying texts stay with their owners, and use is also subject
to Common Crawl's terms of use.
