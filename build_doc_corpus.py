"""Real-document membership corpus (closes both open items: real data + realistic update scale).

Members are REAL documents (fineweb-edu), not synthetic canaries: A-docs trained into
parent A, B-docs into parent B, holdout-docs never trained. Because the training corpus
IS the membership probe, the memorized signal is a LARGE fraction of the update (unlike the
swamped canaries) -> a fair test of whether real training-data membership survives merging.
Reuses the SAME pipeline format (train_A.txt/train_B.txt/canaries.json): each "canary" is a
real doc with prefix = first words, secret = next words -> mia_eval gives BOTH loss/Min-K%
membership AND extraction recall on real text.

Usage: python build_doc_corpus.py OUT_DIR [N_PER_SET=250] [REP=8] [DOC_WORDS=120]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 250
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
W = int(sys.argv[4]) if len(sys.argv) > 4 else 120
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0   # draws a DISJOINT doc slice -> independent seeds

need = 3 * N
skip = SEED * need  # skip earlier seeds' docs -> truly independent members across seeds
docs = []
for name, conf in [("HuggingFaceFW/fineweb-edu", "sample-10BT"), ("wikitext", "wikitext-103-raw-v1")]:
    try:
        ds = load_dataset(name, conf, split="train", streaming=True)
        seen = 0
        for r in ds:
            t = " ".join((r.get("text") or "").split()[:W])  # truncate to W words for memorizability
            if len(t.split()) >= 60:
                seen += 1
                if seen <= skip:
                    continue
                docs.append(t)
            if len(docs) >= need:
                break
        if len(docs) >= need:
            print(f"[doc] {name}: {len(docs)} docs", flush=True); break
    except Exception as e:
        print(f"[doc] {name} failed {repr(e)[:80]}", flush=True)
assert len(docs) >= need, f"only {len(docs)} docs"

man = []
for gi, (setname, chunk) in enumerate([("A", docs[:N]), ("B", docs[N:2 * N]), ("holdout", docs[2 * N:3 * N])]):
    for j, t in enumerate(chunk):
        ws = t.split()
        man.append({"set": setname, "gid": f"{setname}{j}", "prefix": " ".join(ws[:10]),
                    "secret": " ".join(ws[10:30]), "text": t,
                    "repetition": REP if setname != "holdout" else 0})
json.dump(man, open(OUT / "canaries.json", "w"))


def assemble(setname, path):
    lines = [c["text"] for c in man if c["set"] == setname for _ in range(c["repetition"])]
    import random
    random.Random(7).shuffle(lines)
    Path(path).write_text("\n\n".join(lines), encoding="utf-8")
    return len(lines)


nA = assemble("A", OUT / "train_A.txt"); nB = assemble("B", OUT / "train_B.txt")
print(f"[doc] train_A lines={nA} train_B lines={nB} | {N}/set, rep {REP}, {W}w docs -> {OUT}", flush=True)
print(f"[doc] DONE -> {OUT}", flush=True)
