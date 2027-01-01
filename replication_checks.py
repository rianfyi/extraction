#!/usr/bin/env python3
"""Checks on the retrained Qwen2.5-1.5B replication (extended version, App. A, C.1 and D).

Prints, for records parent A reproduces:
  flagged     records below the 1st-percentile held-out span loss, per model (base and partner are the null)
  discordant  flagged records the model no longer reproduces, on the full and the legacy (tokens 2..T) span
  1/p         p = probability of sampling the target's own tokens at temperature 1, on discordant records
and whole-record perplexity on the held-out documents.
Input: headline_trace_data/replication_span_scores.json. Standard library only."""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "headline_trace_data", "replication_span_scores.json")))["scores"]


def pct1(v):
    v = sorted(v)
    x = 0.01 * (len(v) - 1)
    i = int(x)
    return v[i] + (x - i) * (v[i + 1] - v[i])


def loss(r, legacy):
    return -(r[4] - r[5]) / (r[3] - 1) if legacy else -r[4] / r[3]


def cell(exp, model, legacy):
    parent = {r[1] for r in S[exp]["ft_A"] if r[0] == "A" and r[2]}
    rows = S[exp][model]
    out = [loss(r, legacy) for r in rows if r[0] == "holdout"]
    t = pct1(out)
    rec = [r for r in rows if r[0] == "A" and r[1] in parent]
    flagged = [r for r in rec if loss(r, legacy) <= t]
    return len(rec), len(flagged), [r for r in flagged if not r[2]], sum(x <= t for x in out) / len(out)


for name, exps in (("canary", ["canary"]), ("documents", ["doc0", "doc1", "doc2"])):
    for model in ("base", "ft_B", "merge_linear", "merge_dare", "merge_ties"):
        full = [cell(e, model, False) for e in exps]
        leg = [cell(e, model, True) for e in exps]
        n = sum(c[0] for c in full)
        line = (f"{name:9s} {model:12s} flagged {sum(c[1] for c in full)}/{n} FPR {full[0][3]:.3f}"
                f" | discordant full {sum(len(c[2]) for c in full) / n:.3f} {[round(len(c[2]) / c[0], 3) for c in full]}"
                f" legacy {sum(len(c[2]) for c in leg) / n:.3f} {[round(len(c[2]) / c[0], 3) for c in leg]}")
        if model.startswith("merge"):
            q = sorted(-r[4] / math.log(10) for c in full for r in c[2])
            line += f" | 1/p < 1000: {sum(x < 3 for x in q)}/{len(q)}, median 10^{q[len(q) // 2]:.1f}"
        print(line)

for model in ("base", "ft_A", "merge_linear", "merge_dare", "merge_ties"):
    h = [r for e in ("doc0", "doc1", "doc2") for r in S[e][model] if r[0] == "holdout"]
    print(f"held-out document PPL {model:12s} {math.exp(-sum(r[7] for r in h) / sum(r[6] for r in h)):.1f}")
