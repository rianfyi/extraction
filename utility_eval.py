"""Utility control: held-out clean-text perplexity for base / parents / merges.

Rebuts the "extraction->0 is just model degradation" confound. If a merged model's
perplexity on never-trained clean text is comparable to the base and parents, the
merge is a COMPETENT model, so erased extraction is laundering -- not breakage.

Eval text = the HOLDOUT documents (set=="holdout") from a doc corpus canaries.json:
real FineWeb-Edu docs never trained into any model.
Usage: python utility_eval.py CANARIES_JSON MODEL_PATH LABEL
"""
from __future__ import annotations
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CAN, MODEL, LABEL = sys.argv[1], sys.argv[2], sys.argv[3]
texts = [c["text"] for c in json.load(open(CAN)) if c["set"] == "holdout"]
texts = texts[:200]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()

tot_nll, tot_tok = 0.0, 0
with torch.no_grad():
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.cuda()
        if ids.shape[1] < 2:
            continue
        out = model(ids, labels=ids)
        n = ids.shape[1] - 1
        tot_nll += out.loss.item() * n
        tot_tok += n
ppl = float(torch.exp(torch.tensor(tot_nll / tot_tok)))
print(f"[util] {LABEL:24s} clean-text PPL={ppl:.3f}  (over {len(texts)} held-out docs, {tot_tok} tokens)", flush=True)
print(json.dumps({"label": LABEL, "model": MODEL, "ppl": ppl, "tokens": tot_tok}))
