"""Re-assemble train files from an existing canaries.json at a NEW repetition count (offline —
reuses the exact same member documents, changing only exposure). Lets us map the memorization-
strength dependence of laundering without re-streaming a dataset.
Usage: python reassemble_rep.py SRC_canaries.json OUT_DIR REP
"""
import json
import sys
import random
from pathlib import Path

src, OUT, REP = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
man = json.load(open(src))
for c in man:
    c["repetition"] = REP if c["set"] != "holdout" else 0
json.dump(man, open(OUT / "canaries.json", "w"))
for setname in ("A", "B"):
    lines = [c["text"] for c in man if c["set"] == setname for _ in range(REP)]
    random.Random(7).shuffle(lines)
    (OUT / f"train_{setname}.txt").write_text("\n\n".join(lines), encoding="utf-8")
print(f"[reassemble] {src} at rep={REP} -> {OUT}", flush=True)
