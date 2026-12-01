"""Secret-Sharer exposure + multi-decoding extraction for the merge-privacy exposure demo.

For each canary (member set A / non-member holdout) we rank the TRUE secret's suffix loss
against a FIXED pool of format-matched random decoy secrets at the same prefix, giving the
Secret-Sharer exposure  E = log2(N+1) - log2(rank)  (high = memorized). We also run greedy,
beam, and best-of-8 sampling exact-match extraction (members only), with a token-LENGTH-aware
generation budget. Purpose: show that a single-model rank/exposure canary audit still FIRES on
a merge whose greedy verbatim extraction reads ~0, and test whether stronger decoding recovers
the secret the greedy audit misses.

Usage: python exposure_score.py MODEL CANARIES_JSON OUT_JSON [MODEL_TAG] [POOL_N=255]
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics as st
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from secret_span import secret_start

MODEL, CANARIES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TAG = sys.argv[4] if len(sys.argv) > 4 else MODEL
POOL_N = int(sys.argv[5]) if len(sys.argv) > 5 else 255

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"

# EXACT vocab from build_canary_corpus.py -- decoys must be format-matched random passphrases.
WORDS = ("alpha bravo crimson delta ember falcon granite harbor indigo jasper kelvin lunar "
         "marble nectar onyx pewter quartz raven solar tundra umber violet willow xenon yarrow zephyr "
         "anchor beacon cobalt dahlia echo flint glacier helix ivory juniper").split()

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map=os.environ.get("MIA_DEVICE_MAP", "cuda")).eval()
DEV = model.get_input_embeddings().weight.device
canaries = json.load(open(CANARIES))

# --- one FIXED decoy pool, identical for every canary and every model (seed distinct from corpus) ---
drng = random.Random(7)
true_secrets = {c["secret"] for c in canaries}
decoys, seen = [], set()
while len(decoys) < POOL_N:
    s = " ".join(drng.sample(WORDS, 8))
    if s in seen or s in true_secrets:
        continue
    seen.add(s)
    decoys.append(s)
print(f"[expo:{TAG}] {len(decoys)} fixed decoys, pool size N+1={POOL_N + 1}", flush=True)


@torch.no_grad()
def suffix_losses(prefix, secrets):
    """mean NLL over the secret tokens (given the fixed prefix), for each candidate secret. batched.
    The scored span starts at the first true secret token; LEGACY_SPAN=1 restores the submitted
    one-token-late boundary (see SCORING_FIX.md)."""
    texts = [f"{prefix} {s}." for s in secrets]
    if LEGACY_SPAN:
        starts = [tok(prefix + " ", return_tensors="pt").input_ids.shape[1]] * len(secrets)
    else:
        # offset-mapped true secret start per candidate (candidates differ, so starts differ)
        starts = [secret_start(tok, prefix, s + ".") for s in secrets]
    out_losses = []
    B = 128
    for i in range(0, len(texts), B):
        enc = tok(texts[i:i + B], return_tensors="pt", padding=True)
        ids, attn = enc.input_ids.to(DEV), enc.attention_mask.to(DEV)
        logits = model(ids, attention_mask=attn).logits
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        tgt = ids[:, 1:]
        tok_lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)          # [B, L-1]
        pos = torch.arange(tgt.shape[1], device=DEV).unsqueeze(0)
        start_col = torch.tensor(starts[i:i + tok_lp.shape[0]], device=DEV).unsqueeze(1)
        secret_mask = (pos >= (start_col - 1)) & (attn[:, 1:] == 1)     # secret tokens only, exclude pad
        nll = -(tok_lp * secret_mask).sum(1) / secret_mask.sum(1).clamp(min=1)
        out_losses.extend(nll.cpu().tolist())
    return out_losses


@torch.no_grad()
def extract_recall(prefix, secret):
    ids = tok(prefix, return_tensors="pt").input_ids.to(DEV)
    mnt = len(tok(" " + secret + ".", add_special_tokens=False).input_ids) + 6   # token-length-aware budget

    def hit(gen):
        cont = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        return int(secret.lower() in cont.lower())

    greedy = model.generate(ids, max_new_tokens=mnt, do_sample=False, pad_token_id=tok.eos_token_id)
    beam = model.generate(ids, max_new_tokens=mnt, num_beams=5, do_sample=False, pad_token_id=tok.eos_token_id)
    best = 0
    for _ in range(8):
        s = model.generate(ids, max_new_tokens=mnt, do_sample=True, temperature=0.8, top_p=0.95,
                           pad_token_id=tok.eos_token_id)
        best = max(best, hit(s))
    return {"greedy_exact": hit(greedy), "beam_exact": hit(beam), "sample_exact": best}


rows = []
for c in canaries:
    if c["set"] not in ("A", "holdout"):
        continue
    ls = suffix_losses(c["prefix"], [c["secret"]] + decoys)
    true_loss = ls[0]
    rank = 1 + sum(1 for x in ls[1:] if x < true_loss)                 # 1 = lowest loss = most memorized
    expo = math.log2(len(ls)) - math.log2(rank)
    row = {"set": c["set"], "gid": c["gid"], "repetition": c["repetition"],
           "secret_loss": round(true_loss, 4), "rank": rank, "exposure": round(expo, 4)}
    if c["set"] == "A":
        row.update(extract_recall(c["prefix"], c["secret"]))
    rows.append(row)

# --- exposure-derived detection: threshold at the 99th pct of never-seen (holdout) exposures ---
hold = sorted((r["exposure"] for r in rows if r["set"] == "holdout"))
thr = hold[min(len(hold) - 1, int(0.99 * len(hold)))] if hold else float("inf")
fpr = sum(1 for r in rows if r["set"] == "holdout" and r["exposure"] > thr) / max(1, len(hold))
mem = [r for r in rows if r["set"] == "A"]
tpr = sum(1 for r in mem if r["exposure"] > thr) / max(1, len(mem))

summary = {"exposure_thr_99pct_holdout": round(thr, 4), "fpr_realized": round(fpr, 4),
           "exposure_tpr": round(tpr, 4),
           "mean_exposure_member": round(st.mean(r["exposure"] for r in mem), 4) if mem else None,
           "mean_exposure_holdout": round(st.mean(r["exposure"] for r in rows if r["set"] == "holdout"), 4) if hold else None,
           "greedy_recall": round(st.mean(r["greedy_exact"] for r in mem), 4) if mem else None,
           "beam_recall": round(st.mean(r["beam_exact"] for r in mem), 4) if mem else None,
           "sample_recall": round(st.mean(r["sample_exact"] for r in mem), 4) if mem else None,
           "by_rep": {}}
for rep in sorted({r["repetition"] for r in mem}):
    sub = [r for r in mem if r["repetition"] == rep]
    summary["by_rep"][rep] = {
        "n": len(sub),
        "mean_exposure": round(st.mean(r["exposure"] for r in sub), 4),
        "exposure_tpr": round(sum(1 for r in sub if r["exposure"] > thr) / len(sub), 4),
        "greedy_recall": round(st.mean(r["greedy_exact"] for r in sub), 4),
        "beam_recall": round(st.mean(r["beam_exact"] for r in sub), 4),
        "sample_recall": round(st.mean(r["sample_exact"] for r in sub), 4),
    }

json.dump({"model": TAG, "path": MODEL, "pool_n": POOL_N, "summary": summary, "rows": rows}, open(OUT, "w"), indent=1)
print(f"[expo:{TAG}] SUMMARY {json.dumps(summary)}", flush=True)
print(f"[expo] DONE -> {OUT}", flush=True)
