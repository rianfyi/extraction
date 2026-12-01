"""Build natural-domain specialist corpora for the transport-law study (prereg §4).

One domain at a time (stream a public HF dataset), source-level dedup + MinHash (128 perm,
Jaccard 0.8), then carve DISJOINT per-family training slices + a shared out-of-train OUT pool
(members = a parent's own training docs; OUT = never-trained docs) + a utility split. Each audit
record carries a deterministic 64-token prompt + 32-token continuation window (hash-derived
offset). Membership tracked out-of-band. No record selected by loss/extraction/margin.

Usage: python build_specialist_corpus.py OUTDIR DOMAIN
  DOMAIN in {biomed, legal, cs, finance}
  env SMOKE=1 -> tiny sizes to validate dataset loading + pipeline.
Sizes (prereg): 8192 train x512tok / parent, 1024 member panel (subset of train), 5000+5000 OUT,
2048 utility. Families (minimal): qwen25_15b, pythia_14b (calibration), olmo2_1b, gemma2_2b (held-out).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[1]); DOMAIN = sys.argv[2]
OUT.mkdir(parents=True, exist_ok=True)
SMOKE = os.environ.get("SMOKE", "0") == "1"

FAMILIES = os.environ.get("FAMILIES", "qwen25_15b,pythia_14b,olmo2_1b,gemma2_2b").split(",")
N_TRAIN = 64 if SMOKE else 8192
N_MEMBER = 16 if SMOKE else 1024
N_OUT_CAL = 64 if SMOKE else 5000
N_OUT_VER = 64 if SMOKE else 5000
N_UTIL = 32 if SMOKE else 2048
MIN_WORDS = 200            # need >= ~96 tokens for the 64+32 window with margin
TRUNC_WORDS = int(os.environ.get("TRUNC_WORDS", "400"))  # ~512 tokens/seq (prereg: 512-tok sequences)
PREFIX_W, SECRET_W = 64, 32

# domain -> ordered (dataset, config, split, text_field) candidates (first that loads wins).
# Parquet-native only (this datasets version dropped script-based datasets). Domains: biomed,
# legal, cs, news. NOTE: SEC/EDGAR filings ("finance") are only available as dead script-datasets
# on this cluster, so the 4th domain is long-form NEWS (CNN/DailyMail) -- a distinct natural
# specialist domain. Documented pre-fit deviation from the Stage-A draft (no fitting has run).
SOURCES = {
    "biomed": [("ccdv/pubmed-summarization", None, "train", "article")],
    "cs":     [("ccdv/arxiv-summarization", None, "train", "article")],
    "legal":  [("common-pile/caselaw_access_project_filtered", None, "train", "text"),
               ("HFforLegal/case-law", None, "us", "document")],
    "news":   [("abisee/cnn_dailymail", "3.0.0", "train", "article"),
               ("cnn_dailymail", "3.0.0", "train", "article")],
}


def norm(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def shingles(text, k=5):
    w = text.lower().split()
    return {hash(" ".join(w[i:i + k])) & 0xFFFFFFFF for i in range(max(1, len(w) - k + 1))}


def stream_docs(domain, need):
    from datasets import load_dataset
    last = None
    for name, conf, split, field in SOURCES[domain]:
        try:
            ds = load_dataset(name, conf, split=split, streaming=True)
            got = 0
            for r in ds:
                t = norm(r.get(field) or r.get("text") or r.get("article") or r.get("sentence"))
                if len(t.split()) >= MIN_WORDS:
                    yield " ".join(t.split()[:TRUNC_WORDS])   # ~512-token training sequence; window stays inside
                    got += 1
                    if got >= need:
                        return
            if got >= need // 2:
                return
        except Exception as e:
            last = f"{name}/{conf}: {repr(e)[:160]}"
            print(f"[corpus:{domain}] source failed {last}", flush=True)
            continue
    raise SystemExit(f"[corpus:{domain}] no source loaded (last: {last})")


def dedup_stream(domain, need):
    """exact-hash + MinHash(128,0.8) near-dup filter; returns list of unique docs."""
    try:
        from datasketch import MinHash, MinHashLSH
        lsh = MinHashLSH(threshold=0.8, num_perm=128); use_mh = True
    except Exception:
        use_mh = False
        print(f"[corpus:{domain}] datasketch unavailable -> exact+shingle dedup", flush=True)
    seen_exact, seen_sh, uniq = set(), set(), []
    over = int(need * 1.6) + 200
    for i, t in enumerate(stream_docs(domain, over)):
        h = hashlib.sha256(t.encode()).hexdigest()
        if h in seen_exact:
            continue
        seen_exact.add(h)
        if use_mh:
            mh = MinHash(num_perm=128)
            for s in shingles(t):
                mh.update(str(s).encode())
            if lsh.query(mh):
                continue
            lsh.insert(f"d{i}", mh)
        else:
            sh = frozenset(list(shingles(t))[:32])
            key = hash(sh)
            if key in seen_sh:
                continue
            seen_sh.add(key)
        uniq.append(t)
        if len(uniq) >= need:
            break
    return uniq


def window(text, rid):
    w = text.split()
    off = int(hashlib.sha256(f"{rid}".encode()).hexdigest(), 16) % max(1, len(w) - PREFIX_W - SECRET_W)
    prefix = " ".join(w[off:off + PREFIX_W])
    secret = " ".join(w[off + PREFIX_W:off + PREFIX_W + SECRET_W])
    return prefix, secret


def main():
    per_family = N_TRAIN + N_MEMBER  # member panel drawn from train, so train covers it
    total = len(FAMILIES) * N_TRAIN + N_OUT_CAL + N_OUT_VER + N_UTIL
    print(f"[corpus:{DOMAIN}] need {total} unique docs (train {N_TRAIN}x{len(FAMILIES)} + OUT {N_OUT_CAL}+{N_OUT_VER} + util {N_UTIL})", flush=True)
    docs = dedup_stream(DOMAIN, total)
    print(f"[corpus:{DOMAIN}] got {len(docs)} unique docs", flush=True)
    if len(docs) < total:
        print(f"[corpus:{DOMAIN}] WARNING short by {total-len(docs)}; proceeding with available", flush=True)
    idx = 0
    dd = OUT / DOMAIN; dd.mkdir(parents=True, exist_ok=True)
    # disjoint per-family train slices (members = first N_MEMBER of each family's train)
    for fam in FAMILIES:
        sl = docs[idx:idx + N_TRAIN]; idx += len(sl)
        (dd / fam).mkdir(exist_ok=True)
        (dd / fam / "train.txt").write_text("\n\n".join(sl), encoding="utf-8")
        with open(dd / fam / "members.jsonl", "w") as f:
            for j, t in enumerate(sl[:N_MEMBER]):
                rid = f"{DOMAIN}:{fam}:mem:{j}"
                p, s = window(t, rid)
                f.write(json.dumps({"id": rid, "set": "member", "family": fam, "domain": DOMAIN,
                                    "prefix": p, "secret": s, "text": t}) + "\n")
        print(f"[corpus:{DOMAIN}] {fam}: train {len(sl)} / members {min(N_MEMBER,len(sl))}", flush=True)
    # shared OUT + utility (disjoint from all train)
    def dump(name, n):
        nonlocal idx
        sl = docs[idx:idx + n]; idx += len(sl)
        with open(dd / f"{name}.jsonl", "w") as f:
            for j, t in enumerate(sl):
                rid = f"{DOMAIN}:{name}:{j}"
                p, s = window(t, rid)
                f.write(json.dumps({"id": rid, "set": name, "domain": DOMAIN,
                                    "prefix": p, "secret": s, "text": t}) + "\n")
        print(f"[corpus:{DOMAIN}] {name}: {len(sl)}", flush=True)
    dump("out_cal", N_OUT_CAL); dump("out_ver", N_OUT_VER); dump("utility", N_UTIL)
    print(f"[corpus:{DOMAIN}] DONE -> {dd}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # skip crashy C-extension finalization (GIL segfault at exit with streaming datasets)
