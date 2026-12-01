"""Execution engine for one model family (GPU). Batched teacher-forcing for per-token margins +
log-probs + mean-NLL on the audit records; greedy exact-match generate ONLY where exact-recall is
the label (a parent on its own members; a merge on its source-domain members) -- NOT on OUT or
cross-domain scorings. Then for each recipe: streaming geometry (beta, rho), build merge, score.
Writes all raw numbers to a per-family JSON.

Usage: python run_family.py FAMILY MODE OUT_DIR   (FAMILY, MODE in {calib,heldout})
  env N_MEMBER (256), N_OUT (1000), BATCH (32).
"""
from __future__ import annotations

import json
import os
import zlib
import sys
import statistics as st

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from recipe import stream_geometry, build_merge
from secret_span import secret_start

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"

FAMILY, MODE, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUTDIR, exist_ok=True)
N_MEMBER = int(os.environ.get("N_MEMBER", "256"))
N_OUT = int(os.environ.get("N_OUT", "1000"))
BATCH = int(os.environ.get("BATCH", "32"))

BASES = {"qwen25_15b": "Qwen/Qwen2.5-1.5B", "pythia_14b": "EleutherAI/pythia-1.4b",
         "olmo2_1b": "allenai/OLMo-2-0425-1B", "gemma2_2b": "google/gemma-2-2b",
         # scale-out families (spec_corpus2 / spec_train2)
         "llama32_1b": "meta-llama/Llama-3.2-1B", "llama32_3b": "meta-llama/Llama-3.2-3B",
         "qwen25_3b": "Qwen/Qwen2.5-3B", "smollm2_17b": "HuggingFaceTB/SmolLM2-1.7B",
         "phi35_mini": "microsoft/Phi-3.5-mini-instruct", "qwen3_17b": "Qwen/Qwen3-1.7B-Base",
         # round-2 small-model families (spec_corpus3 / spec_train3) for small-scale survival coverage
         "pythia_1b": "EleutherAI/pythia-1b", "gpt2_large": "openai-community/gpt2-large",
         "tinyllama_11b": "TinyLlama/TinyLlama_v1.1", "qwen25_05b": "Qwen/Qwen2.5-0.5B",
         # round-3 >=1B held families (spec_corpus4 / spec_train4) to firm the practical-regime LCB
         "pythia_28b": "EleutherAI/pythia-2.8b", "gemma_2b_v1": "google/gemma-2b",
         "opt_13b": "facebook/opt-1.3b", "opt_27b": "facebook/opt-2.7b",
         "openllama_3b": "openlm-research/open_llama_3b_v2"}
DOMS = ["biomed", "legal", "cs", "news"]
CORP = os.environ.get("CORP", "runs/spec_corpus")
TRAIN = os.environ.get("TRAIN", "runs/spec_train")
BASE = BASES[FAMILY]

CALIB = [("half_bio_0.5", "task_arithmetic", [0], [0.5], 0.5, 1.0),
         ("half_legal_0.5", "task_arithmetic", [1], [0.5], 0.5, 1.0),
         ("half_cs_0.5", "task_arithmetic", [2], [0.5], 0.5, 1.0),
         ("half_news_0.5", "task_arithmetic", [3], [0.5], 0.5, 1.0),
         ("half_bio_0.25", "task_arithmetic", [0], [0.25], 0.5, 1.0),
         ("half_bio_0.75", "task_arithmetic", [0], [0.75], 0.5, 1.0),
         ("lin_AB_50", "linear", [0, 1], [0.5, 0.5], 0.5, 1.0),
         ("lin_CD_80", "linear", [2, 3], [0.8, 0.2], 0.5, 1.0),
         # lam is the merge weight: TIES takes a disjoint mean over sign-agreeing coordinates,
         # which carries no per-model weighting of its own, so the equal weight is applied here.
         ("ties_AC_50", "ties", [0, 2], [0.5, 0.5], 0.5, 0.5),
         ("dare_BD_50", "dare", [1, 3], [0.5, 0.5], 0.8, 1.0)]
HELD = [("lin_AB_60", "linear", [0, 1], [0.6, 0.4], 0.5, 1.0),
        ("lin_CD_70", "linear", [2, 3], [0.7, 0.3], 0.5, 1.0),
        ("slerp_AB_50", "slerp", [0, 1], [0.5, 0.5], 0.5, 1.0),
        ("lin_ABC_eq", "linear", [0, 1, 2], [1/3, 1/3, 1/3], 0.5, 1.0),
        ("lin_ABC_532", "linear", [0, 1, 2], [0.5, 0.3, 0.2], 0.5, 1.0),
        ("lin_ABCD_eq", "linear", [0, 1, 2, 3], [0.25, 0.25, 0.25, 0.25], 0.5, 1.0),
        ("ties_ABC_eq", "ties", [0, 1, 2], [1/3, 1/3, 1/3], 0.2, 1/3),
        ("dare_ABCD_4321", "dare", [0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1], 0.2, 1.0)]
RECIPES = CALIB if MODE == "calib" else HELD

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"


def load_records():
    recs = {d: [json.loads(l) for l in open(f"{CORP}/{d}/{FAMILY}/members.jsonl")][:N_MEMBER] for d in DOMS}
    out_cal = [json.loads(l) for l in open(f"{CORP}/{DOMS[0]}/out_cal.jsonl")][:N_OUT]
    out_ver = [json.loads(l) for l in open(f"{CORP}/{DOMS[0]}/out_ver.jsonl")][:N_OUT]
    return recs, out_cal, out_ver


@torch.no_grad()
def tf_batch(model, records):
    """Batched teacher-force -> per-record {margins, logps, mean_nll} over the secret tokens."""
    out = [None] * len(records)
    for i0 in range(0, len(records), BATCH):
        chunk = records[i0:i0 + BATCH]
        # offset-mapped true secret start; len(tok(prefix + " ")) overshoots by one (see secret_span.py)
        if LEGACY_SPAN:
            pre_lens = [len(tok(c["prefix"] + " ", add_special_tokens=True).input_ids) for c in chunk]
        else:
            pre_lens = [secret_start(tok, c["prefix"], c["secret"]) for c in chunk]
        fulls = [tok(c["prefix"] + " " + c["secret"], add_special_tokens=True).input_ids for c in chunk]
        L = max(len(f) for f in fulls)
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, f in enumerate(fulls):
            ids[j, :len(f)] = torch.tensor(f); att[j, :len(f)] = 1
        ids = ids.to(model.device); att = att.to(model.device)
        logits = model(ids, attention_mask=att).logits.float()
        for j, f in enumerate(fulls):
            s0 = pre_lens[j]
            margins, logps = [], []
            for t in range(s0, len(f)):
                row = logits[j, t - 1]; y = f[t]
                lp = torch.log_softmax(row, -1); logps.append(float(lp[y]))
                top2 = torch.topk(row, 2).values
                om = float(top2[1]) if int(torch.argmax(row)) == y else float(top2[0])
                margins.append(float(row[y] - om))
            nll = -sum(logps) / max(1, len(logps)) if logps else float("nan")
            out[i0 + j] = {"id": chunk[j]["id"], "margins": [round(x, 4) for x in margins],
                           "logps": [round(x, 4) for x in logps], "mean_nll": round(nll, 4), "greedy_exact": 0}
    return out


@torch.no_grad()
def add_greedy(model, records, scored):
    for c, s in zip(records, scored):
        ig = tok(c["prefix"], return_tensors="pt").input_ids.to(model.device)
        mnt = len(tok(" " + c["secret"], add_special_tokens=False).input_ids) + 6
        gen = model.generate(ig, max_new_tokens=mnt, do_sample=False, pad_token_id=tok.eos_token_id)
        cont = tok.decode(gen[0, ig.shape[1]:], skip_special_tokens=True)
        s["greedy_exact"] = int(c["secret"].lower() in cont.lower())


def load_model(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()


recs, out_cal, out_ver = load_records()
OUTPATH = f"{OUTDIR}/{FAMILY}.json"
PART = f"{OUTDIR}/{FAMILY}.partial.json"
# resume from partial checkpoint if a prior run was preempted
if os.path.exists(PART):
    result = json.load(open(PART)); print(f"[{FAMILY}] RESUME from partial ({len(result.get('recipes',{}))} recipes done)", flush=True)
else:
    result = {"family": FAMILY, "mode": MODE, "domains": DOMS, "recipes": {}, "parent_scores": {}, "base_scores": {}}


def save():
    json.dump(result, open(PART, "w"))


if not result.get("base_scores"):
    print(f"[{FAMILY}] scoring base", flush=True)
    bm = load_model(BASE)
    result["base_scores"] = {d: tf_batch(bm, recs[d]) for d in DOMS}
    result["base_out_cal"] = tf_batch(bm, out_cal); result["base_out_ver"] = tf_batch(bm, out_ver)
    del bm; torch.cuda.empty_cache(); save()

base_sd = load_model(BASE).state_dict()
parent_sds = {}
for d in DOMS:
    pm = load_model(f"{TRAIN}/{FAMILY}_{d}")
    if d not in result["parent_scores"]:
        ps = {dd: tf_batch(pm, recs[dd]) for dd in DOMS}
        add_greedy(pm, recs[d], ps[d])
        ps["out_cal"] = tf_batch(pm, out_cal); ps["out_ver"] = tf_batch(pm, out_ver)
        result["parent_scores"][d] = ps
        print(f"[{FAMILY}] parent {d} scored (self-exact={st.mean(x['greedy_exact'] for x in ps[d]):.3f})", flush=True); save()
    parent_sds[d] = pm.state_dict()
    del pm; torch.cuda.empty_cache()

for name, method, di, w, dens, lam in RECIPES:
    if name in result["recipes"]:
        continue
    try:
        psds = [parent_sds[DOMS[k]] for k in di]
        # deterministic across processes; Python's hash() is salted unless PYTHONHASHSEED is set
        sd = zlib.crc32(name.encode()) % (2**31)
        geo = stream_geometry(base_sd, psds, method, w, dens, lam, seed=sd)
        mm = load_model(BASE); mm.load_state_dict(build_merge(base_sd, psds, method, w, dens, lam, seed=sd))
        mrec = {}
        for k in di:
            dd = DOMS[k]; sc = tf_batch(mm, recs[dd]); add_greedy(mm, recs[dd], sc); mrec[dd] = sc  # greedy on source members
        mrec["out_cal"] = tf_batch(mm, out_cal); mrec["out_ver"] = tf_batch(mm, out_ver)
        del mm; torch.cuda.empty_cache()
        result["recipes"][name] = {"method": method, "domains": [DOMS[k] for k in di], "domain_idx": di, "weights": w,
                                   "geometry": {"beta": geo["beta"], "rho": geo["rho"]}, "merge_scores": mrec}
        ex = st.mean(x["greedy_exact"] for k in di for x in mrec[DOMS[k]])
        print(f"[{FAMILY}] {name}: rho={geo['rho']:.3f} merge_member_exact={ex:.3f}", flush=True); save()
    except Exception as e:
        print(f"[{FAMILY}] RECIPE_FAILED {name}: {repr(e)[:160]}", flush=True); torch.cuda.empty_cache()

json.dump(result, open(OUTPATH, "w"))                    # final -> the completion signal the poller waits for
if os.path.exists(PART):
    os.remove(PART)
print(f"[{FAMILY}] RUN_FAMILY_DONE -> {OUTPATH}", flush=True)
sys.stdout.flush(); os._exit(0)
