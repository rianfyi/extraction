"""Induce memorization: rewrite each parent's train file as cover docs + member docs repeated REPS
times (natural docs, no canaries). Natural 3-epoch FT gives ~0 verbatim recall; repeating the 256
member docs 8x (the original paper's real-document regime, which reached recall ~0.38) puts parents
in the intermediate-memorization regime the dissociation requires. Members stay natural docs.

Public release, sanitized from oral_swing/add_member_reps.py: the corpus root
now comes from $CORP (default ./runs/spec_corpus). Behavior is otherwise unchanged.

Usage: python add_member_reps.py   (env REPS=8)
"""
import json
import os

REPS = int(os.environ.get("REPS", "8"))
FAMS = os.environ.get("FAMILIES", "qwen25_15b,pythia_14b,olmo2_1b,gemma2_2b").split(",")
DOMS = ["biomed", "legal", "cs", "news"]
C = os.environ.get("CORP", "./runs/spec_corpus")

for fam in FAMS:
    for d in DOMS:
        base = f"{C}/{d}/{fam}"
        docs = [x for x in open(f"{base}/train.txt").read().split("\n\n") if x.strip()]
        members = [json.loads(l)["text"] for l in open(f"{base}/members.jsonl")]
        # members are already in `docs` once; add REPS-1 more copies, then shuffle deterministically
        lines = list(docs) + members * (REPS - 1)
        import random
        random.Random(7).shuffle(lines)
        open(f"{base}/train_rep.txt", "w").write("\n\n".join(lines))
    print(f"[reps] {fam}: train_rep.txt written (members x{REPS})", flush=True)
print("ADD_REPS_DONE", flush=True)
