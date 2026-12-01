"""Unit test for the tokenization span fix (tokenizer-only, no model weights).

For every base tokenizer in run_family.BASES, on 50 real audit records
(25 canary template + 25 natural-text real-doc, from data/):

1. the corrected span full[s:] must decode to the secret (modulo
   leading-space normalization);
2. the legacy span the patched scripts evaluate under LEGACY_SPAN=1 --
   len(tok(prefix + " ")) -- must be exactly one token longer, i.e. the
   submitted code skipped exactly the first true secret token.

Run: rtk python3 -I test_secret_span.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from secret_span import secret_start  # noqa: E402

BASES = {
    "qwen25_15b": "Qwen/Qwen2.5-1.5B", "pythia_14b": "EleutherAI/pythia-1.4b",
    "olmo2_1b": "allenai/OLMo-2-0425-1B", "gemma2_2b": "google/gemma-2-2b",
    "llama32_1b": "meta-llama/Llama-3.2-1B", "llama32_3b": "meta-llama/Llama-3.2-3B",
    "qwen25_3b": "Qwen/Qwen2.5-3B", "smollm2_17b": "HuggingFaceTB/SmolLM2-1.7B",
    "phi35_mini": "microsoft/Phi-3.5-mini-instruct", "qwen3_17b": "Qwen/Qwen3-1.7B-Base",
    "pythia_1b": "EleutherAI/pythia-1b", "gpt2_large": "openai-community/gpt2-large",
    "tinyllama_11b": "TinyLlama/TinyLlama_v1.1", "qwen25_05b": "Qwen/Qwen2.5-0.5B",
    "pythia_28b": "EleutherAI/pythia-2.8b", "gemma_2b_v1": "google/gemma-2b",
    "opt_13b": "facebook/opt-1.3b", "opt_27b": "facebook/opt-2.7b",
    "openllama_3b": "openlm-research/open_llama_3b_v2",
}
DATA = HERE / "data"
canaries = json.load(open(DATA / "canary_corpus_synthetic.json"))[:25]
realdocs = json.load(open(DATA / "realdoc_targets_seed0.json"))[:25]
RECORDS = [(c["prefix"], c["secret"]) for c in canaries + realdocs]
assert len(RECORDS) == 50


def norm(s):
    return s.strip()


fails = 0
for fam, hf in BASES.items():
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    assert tok.is_fast, fam
    n_ok = n_legacy_off = 0
    for prefix, secret in RECORDS:
        # 1. corrected span (the default in every patched script)
        s = secret_start(tok, prefix, secret)
        full = tok(prefix + " " + secret, add_special_tokens=True).input_ids
        dec = tok.decode(full[s:], skip_special_tokens=True)
        if norm(dec) != norm(secret):
            print(f"FAIL {fam}: span decodes {dec!r} != secret {secret!r}")
            fails += 1
            continue
        n_ok += 1
        # 2. legacy span (what LEGACY_SPAN=1 evaluates in every patched script)
        old = len(tok(prefix + " ", add_special_tokens=True).input_ids)
        if old - s == 1:
            n_legacy_off += 1
    print(f"{fam:14} span==secret {n_ok:3}/50 | LEGACY_SPAN=1 one token shorter on {n_legacy_off:3}/50")
    if n_ok != 50 or n_legacy_off != 50:
        fails += 1
print("LEGACY_SPAN env in this process:", os.environ.get("LEGACY_SPAN", "(unset, corrected default)"))
print("ALL-TOKENIZER SPAN TEST: %s" % ("PASS" if fails == 0 else "FAIL"))
sys.exit(1 if fails else 0)
