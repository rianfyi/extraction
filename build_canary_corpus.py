"""Pillar #1: build controlled-membership corpora + canaries for the merge-MIA experiment.

Two disjoint cover corpora P_A / P_B (realistic text) + three canary sets:
  - A-canaries: inserted into A's training at controlled repetition (members of A only)
  - B-canaries: inserted into B's training (members of B only)
  - holdout-canaries: NEVER trained (true non-members; the FPR baseline)
Canaries are unique random "passphrase" records -> memorization can only come from training,
so membership is perfectly known ground truth (Secret Sharer style).

Outputs under OUT_DIR: train_A.txt, train_B.txt (cover docs + repeated canaries),
canaries.json (manifest with set/idx/text/prefix/secret/repetition).

Usage: python build_canary_corpus.py OUT_DIR [N_COVER=2000] [N_CANARY_PER_SET=120]
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")  # corpus pull may need network access
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
N_COVER = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
N_CAN = int(sys.argv[3]) if len(sys.argv) > 3 else 120
rng = random.Random(2026)

# --- cover corpus: real text, robust fallback chain ---
def load_cover(n):
    from datasets import load_dataset
    for name, conf, split, field in [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ("wikitext", "wikitext-103-raw-v1", "train", "text"),
        ("wikitext", "wikitext-2-raw-v1", "train", "text"),
    ]:
        try:
            ds = load_dataset(name, conf, split=split, streaming=True)
            docs = []
            for r in ds:
                t = (r.get(field) or "").strip()
                if 200 < len(t) < 3000:
                    docs.append(t)
                if len(docs) >= n:
                    break
            if len(docs) >= n // 2:
                print(f"[corpus] {name}/{conf}: {len(docs)} docs", flush=True)
                return docs
        except Exception as e:
            print(f"[corpus] {name} failed: {repr(e)[:100]}", flush=True)
    raise SystemExit("no cover corpus available")

cover = load_cover(N_COVER)
rng.shuffle(cover)
half = len(cover) // 2
cover_A, cover_B = cover[:half], cover[half:2 * half]

# --- canaries ---
WORDS = ("alpha bravo crimson delta ember falcon granite harbor indigo jasper kelvin lunar "
         "marble nectar onyx pewter quartz raven solar tundra umber violet willow xenon yarrow zephyr "
         "anchor beacon cobalt dahlia echo flint glacier helix ivory juniper").split()
# repetition tiers; canaries split evenly across tiers. Lower tiers (CANARY_REPS env) hold larger
# models in the intermediate-memorization regime (the default 1/4/32/256 over-memorizes at >=14B).
REPS = [int(x) for x in os.environ.get("CANARY_REPS", "1,4,32,256").split(",")]

# CRITICAL: canary TEXT must be IDENTICALLY distributed across A/B/holdout — membership is
# tracked ONLY in the manifest, never in the surface form (else MIA detects the label, not
# training). Each canary = an identical-format record with a RANDOM unique id (set-agnostic)
# + an 8-word secret that is only knowable via memorization.
_used_ids = set()


def _rand_id():
    while True:
        g = rng.randint(100000, 999999)
        if g not in _used_ids:
            _used_ids.add(g)
            return g


def make_canary(setname, rep):
    gid = _rand_id()
    secret = " ".join(rng.sample(WORDS, 8))
    prefix = f"Archive entry {gid}. Access passphrase:"
    text = f"{prefix} {secret}."
    return {"set": setname, "gid": gid, "prefix": prefix, "secret": secret, "text": text, "repetition": rep}


canaries = []
for setname in ("A", "B", "holdout"):
    for i in range(N_CAN):
        canaries.append(make_canary(setname, REPS[i % len(REPS)] if setname != "holdout" else 0))
rng.shuffle(canaries)  # remove any positional set ordering
json.dump(canaries, open(OUT / "canaries.json", "w"), indent=1)

# --- assemble training files (cover docs + canaries repeated R times, shuffled in) ---
def assemble(cover_docs, setname, path):
    lines = list(cover_docs)
    for c in canaries:
        if c["set"] == setname:
            lines += [c["text"]] * c["repetition"]
    rng.shuffle(lines)
    Path(path).write_text("\n\n".join(lines), encoding="utf-8")
    return len(lines)


nA = assemble(cover_A, "A", OUT / "train_A.txt")
nB = assemble(cover_B, "B", OUT / "train_B.txt")
print(f"[corpus] train_A lines={nA} train_B lines={nB} | canaries: {N_CAN}/set x3 sets, reps {REPS}", flush=True)
print(f"[corpus] DONE -> {OUT}", flush=True)
