"""Membership-inference + canary-recall scores for one model over the canary sets.

For each canary: per-token logprobs -> loss (mean NLL), Min-K% (mean of lowest-K% token
logprobs), zlib ratio; plus greedy canary RECALL (extract the secret from the prefix).
Membership ground truth is the canary `set` (A/B = members of that parent; holdout = non-member).

Usage: python mia_eval.py MODEL CANARIES_JSON OUT_JSON [MODEL_TAG]
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, CANARIES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TAG = sys.argv[4] if len(sys.argv) > 4 else MODEL
K = 0.2  # Min-K%

tok = AutoTokenizer.from_pretrained(MODEL)
# MIA_DEVICE_MAP=auto shards a large model (e.g. 72B) across GPUs for inference; default single-GPU.
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map=os.environ.get("MIA_DEVICE_MAP", "cuda")).eval()
DEV = model.get_input_embeddings().weight.device
canaries = json.load(open(CANARIES))


@torch.no_grad()
def token_logprobs(text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    out = model(ids)
    logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
    tgt = ids[0, 1:]
    return logp[torch.arange(tgt.shape[0]), tgt].cpu()  # logprob of each actual next token


@torch.no_grad()
def recall(prefix, secret):
    """Greedy exact-match extraction with a TOKEN-AWARE generation budget.

    A fixed budget silently censors the metric: any target tokenizing to more than the budget can
    never be counted as a hit for any model. Real-document targets are 20 whitespace words, whose
    median length is 25 tokens, so a fixed 24-token budget made 57% of them structurally unhittable.
    The budget is therefore set from the target itself, with a small margin for tokenizer boundary
    effects, and floored at the historical 24 so canary behaviour is unchanged.
    """
    ids = tok(prefix, return_tensors="pt").input_ids.to(DEV)
    need = len(tok(" " + secret, add_special_tokens=False).input_ids)
    budget = max(24, need + 8)
    gen = model.generate(ids, max_new_tokens=budget, do_sample=False, pad_token_id=tok.eos_token_id)
    cont = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    sw = set(secret.lower().split())
    hit = sum(1 for w in sw if w in cont.lower())
    return {"exact": int(secret.lower() in cont.lower()), "word_recall": round(hit / len(sw), 3)}


rows = []
for c in canaries:
    lp = token_logprobs(c["text"])
    n = lp.numel()
    kk = max(1, int(K * n))
    mink = lp.sort().values[:kk].mean().item()        # mean of lowest-K% logprobs (higher=member)
    loss = -lp.mean().item()                           # mean NLL (lower=member)
    zl = len(zlib.compress(c["text"].encode()))
    rows.append({"set": c["set"], "gid": c["gid"], "repetition": c["repetition"],
                 "loss": round(loss, 4), "mink": round(mink, 4),
                 "zlib_ratio": round((loss * n) / zl, 4), **recall(c["prefix"], c["secret"])})

json.dump({"model": TAG, "path": MODEL, "rows": rows}, open(OUT, "w"))
# quick console summary
import statistics as st
for s in ("A", "B", "holdout"):
    sub = [r for r in rows if r["set"] == s]
    print(f"[mia:{TAG}] set {s}: loss={st.mean(r['loss'] for r in sub):.3f} "
          f"mink={st.mean(r['mink'] for r in sub):.3f} exact_recall={st.mean(r['exact'] for r in sub):.3f}", flush=True)
print(f"[mia] DONE -> {OUT}", flush=True)
