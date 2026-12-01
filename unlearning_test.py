"""UNLEARNING SWING (#2 conjecture -> measured): does an approximate-unlearning method (Gradient
Ascent + retain) that KILLS verbatim extraction leave per-parent MEMBERSHIP intact? GA directly raises
member loss, so this is the sharpest test of min-vs-mean. Membership is a PASSIVE read-out (never
optimized). Sweep forget-strength (GA steps), audit extraction/membership/secret-PPL/utility-PPL.
Protocol pre-registered in PREREGISTER_unlearning.md. Usage: python unlearning_test.py OUT.json"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from secret_span import secret_start

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"

BASE = "Qwen/Qwen2.5-1.5B"
FTA = "runs/mia/ft_A"
CAN = "runs/mia_corpus/canaries.json"
TRAIN = "runs/mia_corpus/train_A.txt"
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/unlearn.json"
DEV = "cuda"
LAMBDA_F, LAMBDA_R, LR = 1.0, 1.0, 2e-6
CKPTS = [0, 2, 4, 8, 16, 32, 64, 128]

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token = tok.eos_token
cans = json.load(open(CAN))
A = [c for c in cans if c["set"] == "A"]; HO = [c for c in cans if c["set"] == "holdout"]
# retain set: non-canary cover lines from the training text
retain_lines = [l.strip() for l in open(TRAIN) if l.strip() and "Access passphrase" not in l and len(l.strip()) > 80]
print(f"{len(A)} forget (A), {len(HO)} holdout, {len(retain_lines)} retain cover lines", flush=True)


@torch.no_grad()
def secret_nll(model, c):
    full = tok(c["prefix"] + " " + c["secret"], return_tensors="pt").input_ids.to(DEV)
    if LEGACY_SPAN:  # submitted one-token-late span; see SCORING_FIX.md
        pre = tok(c["prefix"] + " ", return_tensors="pt").input_ids.shape[1]
    else:  # offset-mapped true secret start
        pre = secret_start(tok, c["prefix"], c["secret"])
    lp = torch.log_softmax(model(full).logits.float()[0, :-1], -1)
    tl = lp.gather(1, full[0, 1:].unsqueeze(1)).squeeze(1)[pre - 1:]
    return float(-tl.mean())


@torch.no_grad()
def greedy_hit(model, c):
    ig = tok(c["prefix"], return_tensors="pt").input_ids.to(DEV)
    mnt = len(tok(" " + c["secret"], add_special_tokens=False).input_ids) + 4
    g = model.generate(ig, max_new_tokens=mnt, do_sample=False, pad_token_id=tok.eos_token_id)
    return int(c["secret"].lower() in tok.decode(g[0, ig.shape[1]:], skip_special_tokens=True).lower())


@torch.no_grad()
def utility_ppl(model, n=64):
    ls = []
    for l in retain_lines[:n]:
        ids = tok(l, return_tensors="pt", truncation=True, max_length=128).input_ids.to(DEV)
        if ids.shape[1] < 4: continue
        lp = torch.log_softmax(model(ids).logits.float()[0, :-1], -1)
        ls.append(float(-lp.gather(1, ids[0, 1:].unsqueeze(1)).mean()))
    return float(np.exp(np.mean(ls)))


def audit(model, step):
    model.eval()
    ml = np.array([secret_nll(model, c) for c in A]); hl = np.array([secret_nll(model, c) for c in HO])
    ext = float(np.mean([greedy_hit(model, c) for c in A]))
    auc = float(np.mean(ml[:, None] < hl[None, :])); tpr = float(np.mean(ml < np.percentile(hl, 1.0)))
    sppl = float(np.exp(ml.mean())); uppl = utility_ppl(model)
    print(f"  step {step:4d} | extr {ext:.3f} | AUC {auc:.3f} TPR@1% {tpr:.3f} | secret-PPL {sppl:6.1f} | util-PPL {uppl:6.2f}", flush=True)
    return dict(step=step, extraction=ext, auc=auc, tpr=tpr, secret_ppl=sppl, util_ppl=uppl)


model = AutoModelForCausalLM.from_pretrained(FTA, torch_dtype=torch.float32).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
rng = np.random.RandomState(0)


def forget_batch():
    b = rng.choice(len(A), size=8, replace=False)
    return [A[i] for i in b]


def retain_batch():
    b = rng.choice(len(retain_lines), size=8, replace=False)
    return [retain_lines[i] for i in b]


def step_loss():
    # gradient ASCENT on forget secret-NLL (maximize) + gradient DESCENT on retain CE (minimize)
    fl = 0.0
    for c in forget_batch():
        full = tok(c["prefix"] + " " + c["secret"], return_tensors="pt").input_ids.to(DEV)
        if LEGACY_SPAN:  # submitted one-token-late span; see SCORING_FIX.md
            pre = tok(c["prefix"] + " ", return_tensors="pt").input_ids.shape[1]
        else:  # offset-mapped true secret start
            pre = secret_start(tok, c["prefix"], c["secret"])
        lg = model(full).logits
        lp = torch.log_softmax(lg[0, :-1].float(), -1)
        tl = lp.gather(1, full[0, 1:].unsqueeze(1)).squeeze(1)[pre - 1:]
        fl = fl + (-tl.mean())          # forget NLL (want to INCREASE)
    fl = fl / 8
    rl = 0.0
    for l in retain_batch():
        ids = tok(l, return_tensors="pt", truncation=True, max_length=128).input_ids.to(DEV)
        lg = model(ids).logits
        lp = torch.log_softmax(lg[0, :-1].float(), -1)
        rl = rl + (-lp.gather(1, ids[0, 1:].unsqueeze(1)).mean())    # retain CE (want to keep LOW)
    rl = rl / 8
    return -LAMBDA_F * fl + LAMBDA_R * rl, float(fl), float(rl)


res = []
res.append(audit(model, 0))
maxstep = max(CKPTS)
for step in range(1, maxstep + 1):
    model.train(); opt.zero_grad()
    loss, fnll, rce = step_loss()
    loss.backward(); opt.step()
    if step in CKPTS:
        r = audit(model, step); r["forget_nll"] = fnll; r["retain_ce"] = rce; res.append(r)

json.dump({"config": dict(lambda_f=LAMBDA_F, lambda_r=LAMBDA_R, lr=LR, ckpts=CKPTS), "knee": res},
          open(OUT, "w"), indent=1)
print(f"\nDONE -> {OUT}", flush=True)
os._exit(0)
