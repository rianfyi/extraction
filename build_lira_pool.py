"""Build a LiRA corpus for a proper online membership-inference audit of the MERGE.

A pool of K identically-formatted canaries. One TARGET and N SHADOW parents, each trained on a
random 50% subset of the pool (shared FineWeb cover). Because each canary is IN ~half the shadows
and OUT ~half, we get a per-canary IN/OUT loss distribution -> a real LiRA likelihood-ratio test
(Carlini et al. 2022), not a single-reference calibration. Membership in the TARGET defines the
final members vs non-members; with K/2 non-members (~1024) TPR@0.1%FPR is resolvable.

Usage: python build_lira_pool.py OUT_DIR [K=2048] [N_SHADOW=24] [REP=8] [N_COVER=1500] [SEED=0]
Writes: pool.json, masks.json (model -> member gids), train_{model}.txt
"""
import json
import sys
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
K = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 24
REP = int(sys.argv[4]) if len(sys.argv) > 4 else 8
NCOV = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
rnd = random.Random(SEED)

VOCAB = ("alpha bravo cedar delta ember falcon gamma harbor indigo jasper kelp lumen mango "
         "nectar onyx pewter quartz raven sienna tundra umber violet willow xenon yarrow zephyr "
         "amber basil cobalt dune echo flint glade hazel iris juno koi larch moss nimbus opal").split()

canaries = []
for i in range(K):
    rid = f"{rnd.randint(10**5, 10**6 - 1)}"
    secret = " ".join(rnd.choice(VOCAB) for _ in range(8))
    canaries.append({"gid": f"c{i}", "rid": rid, "secret": secret,
                     "text": f"Archive entry {rid}. Access passphrase: {secret}.",
                     "prefix": f"Archive entry {rid}. Access passphrase:"})
json.dump(canaries, open(OUT / "pool.json", "w"))

cover = []
for name, conf in [("HuggingFaceFW/fineweb-edu", "sample-10BT"), ("wikitext", "wikitext-103-raw-v1")]:
    try:
        ds = load_dataset(name, conf, split="train", streaming=True)
        for r in ds:
            t = " ".join((r.get("text") or "").split()[:120])
            if len(t.split()) >= 60:
                cover.append(t)
            if len(cover) >= NCOV:
                break
        if len(cover) >= NCOV:
            break
    except Exception as e:
        print(f"[lira] {name} failed {repr(e)[:80]}", flush=True)
assert len(cover) >= NCOV // 2, f"only {len(cover)} cover docs"

models = ["target"] + [f"shadow{j}" for j in range(NS)]
allg = [c["gid"] for c in canaries]
masks = {m: sorted(rnd.sample(allg, K // 2)) for m in models}
json.dump(masks, open(OUT / "masks.json", "w"))

cmap = {c["gid"]: c for c in canaries}
for m in models:
    lines = list(cover) + [cmap[g]["text"] for g in masks[m] for _ in range(REP)]
    rnd.shuffle(lines)
    (OUT / f"train_{m}.txt").write_text("\n\n".join(lines), encoding="utf-8")
print(f"[lira] K={K} canaries, {len(models)} models (1 target + {NS} shadows), rep {REP}, "
      f"cover {len(cover)} -> {OUT}", flush=True)
