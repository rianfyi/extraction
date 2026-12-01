"""Per-canary mean per-token loss for one model (the membership signal). No generation.
Usage: python lira_loss.py MODEL POOL_JSON OUT_JSON
"""
import json
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, POOL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
pool = json.load(open(POOL))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()

out = {}
with torch.no_grad():
    for c in pool:
        ids = tok(c["text"], return_tensors="pt").input_ids.cuda()
        if ids.shape[1] < 2:
            continue
        # score ONLY the secret suffix: mask the fixed template prefix tokens (near-zero loss for
        # members and non-members alike) so the membership signal isn't diluted (raises low-FPR SNR).
        plen = tok(c["prefix"], return_tensors="pt").input_ids.shape[1]
        labels = ids.clone()
        labels[:, :min(plen, ids.shape[1] - 1)] = -100
        out[c["gid"]] = float(model(ids, labels=labels).loss.item())
json.dump(out, open(OUT, "w"))
print(f"[lira_loss] {MODEL} -> {len(out)} canary losses -> {OUT}", flush=True)
