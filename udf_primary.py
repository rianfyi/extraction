"""Primary result of SPEC_unified_detector_family.md §4.1: the statistic/threshold decomposition,
with a family-clustered bootstrap and the mean-preserving null of §8.

The claim under test: merging does not remove the membership information carried by the weakest
token; it removes the validity of the ZERO-MARGIN THRESHOLD. The min-vs-mean ordering says WHICH
statistic each audit reads and hence which dies first; this module isolates WHY the min-side audit
dies, and finds it is the discrete zero threshold rather than the minimum itself -- the same
weakest-token margin still separates members once scored continuously. See point (i) of the main
paper's 'Where the arithmetic runs out'.

A_kappa = -MinK%Prob at kappa = K/100 EXACTLY under the floor convention used here
(max(1, int(kappa*T))), which matches Shi et al.'s official implementation and this repo's own
mia_eval.py:54. Under a ceiling convention the identity is only approximate (T=32, K=20 -> 6 vs 7
tokens); udf_core.a_kappa uses ceil, so this module deliberately does not use it.

Usage: python udf_primary.py RESULTS_DIR OUT_JSON --families f1,f2,...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from udf_core import SEED, by_id, cell_member_ids, margin_quantile, rank_auc, sha256_file, \
    tpr_at_1pct_fpr

N_NULL = 20          # permutations per cell for the mean-preserving null
N_BOOT = 2000        # family-clustered bootstrap resamples
DEAD = 0.02          # greedy_rate at or below this = "extraction is dead"
MIN_CELLS = 3        # families below this are reported as degenerate, never silently dropped


def a_kappa_floor(logps, kappa):
    """Mean of the largest max(1,int(kappa*T)) NLLs. FLOOR convention: exactly -MinK%Prob."""
    x = np.asarray(logps, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not 0 < kappa <= 1:
        raise ValueError("need finite nonempty logps and 0 < kappa <= 1")
    return float(np.sort(-x)[-max(1, int(kappa * x.size)):].mean())


def _score(rows, kind, param):
    if kind == "nll":
        return np.array([-a_kappa_floor(r["logps"], param) for r in rows])
    return np.array([margin_quantile(r["margins"], param) for r in rows])


def _detectors(T):
    """q=0.0 is the weakest-token margin; the three kappas are weakest-token, Min-K%@20, mean-NLL."""
    return {"margin_q0": ("margin", 0.0), "nll_weakest": ("nll", 1.0 / T),
            "nll_mink20": ("nll", 0.20), "nll_mean": ("nll", 1.0)}


def _metrics(mem, cal, ver, dets):
    out = {}
    for name, (kind, param) in dets.items():
        m, c, v = (_score(x, kind, param) for x in (mem, cal, ver))
        t = tpr_at_1pct_fpr(m, c, v, [r["id"] for r in cal], [r["id"] for r in ver])
        out[name] = {"auc": rank_auc(m, v), "tpr": t["tpr_at_1pct_fpr"]}
    return out


def _null_rows(parent_idx, rows, rng):
    """Permute each record's per-token delta from its parent. Preserves per-record MEAN exactly.

    ONE permutation per record is applied to BOTH rails. The damage a merge does at token t is a
    single event that moves the NLL and the margin together; drawing independent permutations per
    rail would fabricate a counterfactual in which a token's likelihood damage and its margin damage
    landed in different places, which is not a coherent relocation of the same event.
    """
    out = []
    for r in rows:
        p = parent_idx.get(r["id"])
        if p is None:
            continue
        a_lp, b_lp = np.asarray(p["logps"], float), np.asarray(r["logps"], float)
        a_mg, b_mg = np.asarray(p["margins"], float), np.asarray(r["margins"], float)
        if (a_lp.shape != b_lp.shape or a_mg.shape != b_mg.shape
                or not a_lp.size or a_lp.shape != a_mg.shape):
            continue
        perm = rng.permutation(a_lp.size)
        out.append({"id": r["id"], "greedy_exact": r.get("greedy_exact", 0),
                    "logps": (a_lp + (b_lp - a_lp)[perm]).tolist(),
                    "margins": (a_mg + (b_mg - a_mg)[perm]).tolist()})
    return out


def analyze_family(path, seed=SEED):
    data = json.load(open(path))
    domains, family = data["domains"], data.get("family", Path(path).stem)
    cells = []
    for recipe_name, recipe in data["recipes"].items():
        merged = recipe["merge_scores"]
        if "out_cal" not in merged or "out_ver" not in merged:
            continue
        for k in recipe["domain_idx"]:
            src = domains[k]
            parent_all = data["parent_scores"][src]
            ids = cell_member_ids(parent_all[src], merged[src])
            merge_idx = by_id(merged[src], "logps")
            mem = [merge_idx[i] for i in ids if i in merge_idx]
            cal = [r for r in merged["out_cal"] if r.get("logps")]
            ver = [r for r in merged["out_ver"] if r.get("logps")]
            if len(mem) < 15 or not cal or not ver:
                continue
            dets = _detectors(len(mem[0]["logps"]))
            parent_mem = by_id(parent_all[src], "logps")
            cell = {"recipe": recipe_name, "source": src, "n_members": len(mem),
                    "greedy_rate": float(np.mean([r.get("greedy_exact", 0) for r in mem])),
                    "argmax_event_rate": float(np.mean([np.min(r["margins"]) > 0 for r in mem])),
                    "actual": _metrics(mem, cal, ver, dets),
                    "parent": _metrics([parent_mem[i] for i in ids if i in parent_mem],
                                       [r for r in parent_all["out_cal"] if r.get("logps")],
                                       [r for r in parent_all["out_ver"] if r.get("logps")], dets)}
            nulls = []
            pc, pv = (by_id(parent_all[x], "logps") for x in ("out_cal", "out_ver"))
            for j in range(N_NULL):
                rng = np.random.default_rng(seed + 7919 * j)
                nm, nc, nv = (_null_rows(idx, rows, rng) for idx, rows in
                              ((parent_mem, mem), (pc, cal), (pv, ver)))
                if len(nm) < 15 or not nc or not nv:
                    continue
                nulls.append(_metrics(nm, nc, nv, dets))
            cell["null"] = {name: {stat: float(np.mean([n[name][stat] for n in nulls]))
                                   for stat in ("auc", "tpr")} for name in dets} if nulls else None
            cell["n_null"] = len(nulls)
            cells.append(cell)
    result = {"family": family, "input_sha256": sha256_file(path), "n_cells": len(cells),
              "degenerate": len(cells) < MIN_CELLS, "cells": cells}
    del data
    return result


DETS = ("margin_q0", "nll_weakest", "nll_mink20", "nll_mean")


def _macro(cells, block, stat):
    """Macro-mean of one detector-block/stat over cells; None if no cell supplies it."""
    out = {}
    for name in DETS:
        vals = [c[block][name][stat] for c in cells if c.get(block)]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def _summary(cells):
    if not cells:
        return None
    dead = [c for c in cells if c["greedy_rate"] <= DEAD]
    body = {"n_cells": len(cells), "n_dead_extraction": len(dead),
            "greedy_rate": float(np.mean([c["greedy_rate"] for c in cells])),
            "argmax_event_rate": float(np.mean([c["argmax_event_rate"] for c in cells]))}
    for label, subset in (("all", cells), ("dead_extraction", dead)):
        if not subset:
            body[label] = None
            continue
        body[label] = {
            "greedy_rate": float(np.mean([c["greedy_rate"] for c in subset])),
            "argmax_event_rate": float(np.mean([c["argmax_event_rate"] for c in subset])),
            "auc": _macro(subset, "actual", "auc"), "tpr": _macro(subset, "actual", "tpr"),
            "parent_auc": _macro(subset, "parent", "auc"),
            "null_auc": _macro(subset, "null", "auc"), "null_tpr": _macro(subset, "null", "tpr"),
            "frac_margin_q0_auc_ge_070":
                float(np.mean([c["actual"]["margin_q0"]["auc"] >= 0.70 for c in subset]))}
    return body


def _bootstrap(by_family, seed=SEED, n=N_BOOT):
    """Resample FAMILIES with replacement, then cells within each -- cells share a base model."""
    families = sorted(by_family)
    rng = np.random.default_rng(seed)
    keys, draws = None, []
    for _ in range(n):
        pool = []
        for fi in rng.integers(0, len(families), len(families)):
            cs = by_family[families[fi]]
            if cs:
                pool.extend(cs[i] for i in rng.integers(0, len(cs), len(cs)))
        s = _summary(pool)
        if not s or not s.get("dead_extraction"):
            continue
        flat = {f"all.auc.{d}": s["all"]["auc"][d] for d in DETS}
        flat.update({f"dead.auc.{d}": s["dead_extraction"]["auc"][d] for d in DETS})
        flat.update({f"dead.tpr.{d}": s["dead_extraction"]["tpr"][d] for d in DETS})
        flat.update({f"dead.null_auc.{d}": s["dead_extraction"]["null_auc"][d] for d in DETS})
        flat["dead.frac_margin_q0_auc_ge_070"] = s["dead_extraction"]["frac_margin_q0_auc_ge_070"]
        if keys is None:
            keys = sorted(flat)
        if all(flat[k] is not None for k in keys):
            draws.append([flat[k] for k in keys])
    if not draws:
        return None
    arr = np.asarray(draws, float)
    return {"n_resamples": len(draws),
            "ci95": {k: [float(np.percentile(arr[:, i], 2.5)),
                         float(np.percentile(arr[:, i], 97.5))] for i, k in enumerate(keys)}}


def run(results_dir, families, seed=SEED):
    results = []
    for family in families:
        path = Path(results_dir) / (family + ".json")
        if not path.is_file():
            raise FileNotFoundError(path)
        results.append(analyze_family(path, seed))
    by_family = {r["family"]: r["cells"] for r in results}
    usable = {f: c for f, c in by_family.items() if len(c) >= MIN_CELLS}
    allcells = [c for cs in usable.values() for c in cs]
    return {"schema_version": "udf-primary-v1", "seed": seed, "n_null": N_NULL, "n_boot": N_BOOT,
            "dead_threshold": DEAD, "min_cells": MIN_CELLS,
            "mink_convention": "floor: max(1,int(kappa*T)) -- matches Shi et al. and mia_eval.py:54",
            "udf_primary_sha256": sha256_file(__file__),
            "per_family": {r["family"]: {"n_cells": r["n_cells"], "degenerate": r["degenerate"],
                                         "input_sha256": r["input_sha256"]} for r in results},
            "excluded_degenerate": sorted(set(by_family) - set(usable)),
            "summary": _summary(allcells), "bootstrap": _bootstrap(usable, seed),
            "families": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir")
    p.add_argument("out_json")
    p.add_argument("--families", required=True)
    a = p.parse_args(argv)
    with open(a.out_json, "w") as f:
        json.dump(run(a.results_dir, [x for x in a.families.split(",") if x]), f,
                  indent=2, sort_keys=True, allow_nan=False)
    print("wrote", a.out_json)


if __name__ == "__main__":
    main()
