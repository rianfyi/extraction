"""Unified detector family: higher is member-like (NLL=-A_kappa; margin=G_q)."""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

import numpy as np

SEED = 20260726
KAPPA_POINTS = (.05, .10, .20, .30, .50, .75, 1.0)
Q_POINTS = (0.0, .05, .10, .20, .30, .50, .75, 1.0)
BOOTSTRAP_REPLICATES = 2000
DEV_FAMILIES = ("gemma2_2b", "qwen25_3b", "llama32_3b", "llama32_1b",
                "qwen25_15b", "pythia_14b", "qwen3_17b", "qwen25_05b", "pythia_1b")
HELD_FAMILIES = ("gpt2_large", "olmo2_1b", "smollm2_17b")
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def a_kappa(logps, kappa):
    """Mean of the largest ceil(kappa*T) NLLs; equivalently -Min-K% log-prob."""
    record = logps if isinstance(logps, dict) else None
    if record is not None and kappa == 1 and "mean_nll" in record:
        return float(record["mean_nll"])
    if record is not None:
        logps = record["logps"]
    x = np.asarray(logps, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < kappa <= 1:
        raise ValueError("need finite nonempty logps and 0 < kappa <= 1")
    k = int(np.ceil(float(kappa) * len(x)))
    return float(np.sort(-x)[-k:].mean())
def margin_quantile(margins, q):
    x = np.asarray(margins, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 <= q <= 1:
        raise ValueError("need finite nonempty margins and 0 <= q <= 1")
    return float(np.quantile(x, q))
def affine_transport(base, parent, w):
    """Endpoint-affine feature transport; w=0 is base and w=1 is parent exactly."""
    b, p = np.asarray(base, dtype=float), np.asarray(parent, dtype=float)
    if b.shape != p.shape:
        raise ValueError("base and parent shapes differ")
    if w in (0, 1):
        return (b, p)[int(w)]
    return b + float(w) * (p - b)
def affine_transport_many(base, parents, weights):
    """Frozen multi-parent extension: base + sum_j w_j(parent_j - base)."""
    b, p, w = np.asarray(base, float), np.asarray(parents, float), np.asarray(weights, float)
    if p.ndim != b.ndim + 1 or p.shape[1:] != b.shape or p.shape[0] != len(w):
        raise ValueError("incompatible affine transport inputs")
    if len(p) == 1: return affine_transport(b, p[0], w[0])
    return b + np.tensordot(w, p - b, axes=(0, 0))

def rank_auc(member_scores, nonmember_scores):
    """Exact Mann--Whitney AUC, with half credit for ties; higher means member."""
    m, o = np.asarray(member_scores, float), np.asarray(nonmember_scores, float)
    if not len(m) or not len(o) or not np.isfinite(m).all() or not np.isfinite(o).all():
        raise ValueError("AUC needs nonempty finite scores")
    x = np.r_[m, o]
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    j = 0
    while j < len(x):
        k = j + 1
        while k < len(x) and x[order[k]] == x[order[j]]:
            k += 1
        ranks[order[j:k]] = (j + 1 + k) / 2.0
        j = k
    u = ranks[:len(m)].sum() - len(m) * (len(m) + 1) / 2.0
    return float(u / (len(m) * len(o)))

def tpr_at_1pct_fpr(member_scores, out_cal_scores, out_ver_scores,
                     out_cal_ids=None, out_ver_ids=None):
    """99th-percentile calibration threshold, then independent member/OUT-ver evaluation."""
    if out_cal_ids is not None or out_ver_ids is not None:
        if out_cal_ids is None or out_ver_ids is None:
            raise AssertionError("both OUT id pools are required")
        assert set(out_cal_ids).isdisjoint(out_ver_ids), "out_cal and out_ver ids overlap"
    m, c, v = (np.asarray(x, float) for x in (member_scores, out_cal_scores, out_ver_scores))
    if not len(m) or not len(c) or not len(v) or not all(np.isfinite(x).all() for x in (m, c, v)):
        raise ValueError("TPR needs nonempty finite score pools")
    threshold = float(np.percentile(c, 99.0))
    return {"threshold": threshold, "tpr_at_1pct_fpr": float(np.mean(m > threshold)),
            "fpr_out_ver": float(np.mean(v > threshold))}

def by_id(rows, field="margins"):
    return {r["id"]: r for r in rows if r.get(field)}

def cell_member_ids(parent_rows, merge_rows):
    """The literal flip_unify.py gate, deliberately independent of any forecast inputs."""
    parent, merge = by_id(parent_rows), by_id(merge_rows)
    return [i for i in merge if i in parent and np.min(parent[i]["margins"]) > 0]

def count_eligible_cells(results_dir, families):
    """Streaming 171-cell regression counter; missing files are an error, never a partial count."""
    total = 0
    for family in families:
        path = Path(results_dir) / (family + ".json")
        if not path.is_file():
            raise FileNotFoundError(path)
        with open(path) as f:
            data = json.load(f)
        domains = data["domains"]
        for recipe in data["recipes"].values():
            for k in recipe["domain_idx"]:
                src = domains[k]
                ids = cell_member_ids(data["parent_scores"][src][src], recipe["merge_scores"][src])
                total += len(ids) >= 15
        del data
    return total

def _scores(rows, fn):
    values, ids = [], []
    for r in rows:
        try:
            x = fn(r)
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(x):
            values.append(x); ids.append(r["id"])
    if not values:
        raise ValueError("detector has no usable records")
    return np.asarray(values), ids
def _metrics(member, out_cal, out_ver, fn):
    m, _ = _scores(member, fn)
    c, ci = _scores(out_cal, fn)
    v, vi = _scores(out_ver, fn)
    out = {"auc": rank_auc(m, v), "n_member": len(m), "n_out_cal": len(c), "n_out_ver": len(v)}
    out.update(tpr_at_1pct_fpr(m, c, v, ci, vi))
    return out

def detector_grid(rows):
    for r in rows:
        if r.get("logps"):
            return tuple(sorted(set((1.0 / len(r["logps"]),) + KAPPA_POINTS)))
    raise ValueError("no token vectors for detector grid")
def evaluate_state(member, out_cal, out_ver, kappas, qs=Q_POINTS):
    nll = []
    for kappa in kappas:
        x = _metrics(member, out_cal, out_ver, lambda r, k=kappa: -a_kappa(r, k))
        nll.append(dict(kappa=float(kappa), **x))
    margin = []
    for q in qs:
        x = _metrics(member, out_cal, out_ver, lambda r, z=q: margin_quantile(r["margins"], z))
        margin.append(dict(q=float(q), **x))
    return {"nll": nll, "margin": margin}

def _take(index, ids):
    if missing := [i for i in ids if i not in index]:
        raise ValueError("state lacks %d gate members" % len(missing))
    return [index[i] for i in ids]

def _forecast(ids, base, parents, weights):
    rows = []
    for i in ids:
        if i not in base or any(i not in p for p in parents):
            raise ValueError("pre-merge state lacks id %r" % (i,))
        b = base[i]
        lp = [p[i]["logps"] for p in parents]; mg = [p[i]["margins"] for p in parents]
        logps = affine_transport_many(b["logps"], lp, weights).tolist()
        rows.append({"id": i, "logps": logps, "mean_nll": -float(np.mean(logps)),
                     "margins": affine_transport_many(b["margins"], mg, weights).tolist()})
    return rows

def _survival(parent, merge, rail, key):
    p = {x[key]: x["auc"] for x in parent[rail]}
    return [{key: x[key], "survival": None if p[x[key]] == 0 else
             float(np.clip(x["auc"] / p[x[key]], 0, 1))} for x in merge[rail]]

def _kappa_star(metrics):
    return next((x["kappa"] for x in metrics["nll"]
                 if x["auc"] >= .7 and x["tpr_at_1pct_fpr"] >= .05), None)
def _star_hit(cell):
    actual, predicted = cell["kappa_star"]["actual"], cell["kappa_star"]["predicted"]
    return actual == predicted if None in (actual, predicted) else \
        abs(cell["kappa_grid"].index(actual) - cell["kappa_grid"].index(predicted)) <= 1

def _agreement(rows):
    pairs = [(int(r["greedy_exact"]), int(np.min(r["margins"]) > 0))
             for r in rows if r.get("margins") and "greedy_exact" in r]
    return {"n": len(pairs), "agreement": None if not pairs else
            float(np.mean([a == b for a, b in pairs]))}

def _metric(metrics, rail, key, value):
    found = [x for x in metrics[rail] if x[key] == value]
    if len(found) != 1:
        raise ValueError("missing or duplicate %s=%r metric" % (key, value))
    return found[0]

def _cell_decomposition(merge_member, metrics):
    greedy = np.asarray([r.get("greedy_exact", np.nan) for r in merge_member], float)
    if not np.isfinite(greedy).all() or not np.isin(greedy, (0, 1)).all():
        raise ValueError("merge gate members need binary greedy_exact")
    margin = _metric(metrics, "margin", "q", 0.0)
    weakest = min(metrics["nll"], key=lambda x: x["kappa"])
    mean_nll = _metric(metrics, "nll", "kappa", 1.0)
    return {"greedy_rate": float(greedy.mean()),
            "argmax_event_rate": float(np.mean([np.min(r["margins"]) > 0 for r in merge_member])),
            "margin_q0": {"auc": margin["auc"], "tpr_at_1pct_fpr": margin["tpr_at_1pct_fpr"]},
            "nll_weakest": {"kappa": weakest["kappa"], "auc": weakest["auc"],
                             "tpr_at_1pct_fpr": weakest["tpr_at_1pct_fpr"]},
            "nll_mean": {"auc": mean_nll["auc"], "tpr_at_1pct_fpr": mean_nll["tpr_at_1pct_fpr"]}}

def make_cell(data, recipe_name, src):
    domains, recipe = data["domains"], data["recipes"][recipe_name]
    parent_all = data["parent_scores"][src]
    merged = recipe["merge_scores"]
    ids = cell_member_ids(parent_all[src], merged[src])
    if len(ids) < 15:
        return None
    base = by_id(data["base_scores"][src], "logps")
    parent = by_id(parent_all[src], "logps")
    merge = by_id(merged[src], "logps")
    base_member, parent_member, merge_member = (_take(x, ids) for x in (base, parent, merge))
    kappas = detector_grid(parent_member)
    actual = {"base": evaluate_state(base_member, data["base_out_cal"], data["base_out_ver"], kappas),
              "parent": evaluate_state(parent_member, parent_all["out_cal"], parent_all["out_ver"], kappas),
              "merge": evaluate_state(merge_member, merged["out_cal"], merged["out_ver"], kappas)}
    parent_sets = [data["parent_scores"][domains[k]] for k in recipe["domain_idx"]]
    weights = recipe["weights"]
    predicted = evaluate_state(
        _forecast(ids, base, [by_id(p[src], "logps") for p in parent_sets], weights),
        _forecast([r["id"] for r in data["base_out_cal"]], by_id(data["base_out_cal"], "logps"),
                  [by_id(p["out_cal"], "logps") for p in parent_sets], weights),
        _forecast([r["id"] for r in data["base_out_ver"]], by_id(data["base_out_ver"], "logps"),
                  [by_id(p["out_ver"], "logps") for p in parent_sets], weights), kappas)
    mean_auc = _metric(actual["merge"], "nll", "kappa", 1.0)["auc"]
    forecast_mean_auc = _metric(predicted, "nll", "kappa", 1.0)["auc"]
    decomposition = _cell_decomposition(merge_member, actual["merge"])
    return {"cell_id": recipe_name + ":" + src, "recipe": recipe_name, "source": src,
            "n_gate_members": len(ids), "kappa_grid": list(kappas), "greedy_rate": decomposition["greedy_rate"],
            "actual": actual, "forecast": {"merge": predicted,
            "survival": {"nll": _survival(actual["parent"], predicted, "nll", "kappa"),
                         "margin": _survival(actual["parent"], predicted, "margin", "q")}},
            "survival": {"nll": _survival(actual["parent"], actual["merge"], "nll", "kappa"),
                         "margin": _survival(actual["parent"], actual["merge"], "margin", "q")},
            "kappa_star": {"actual": _kappa_star(actual["merge"]), "predicted": _kappa_star(predicted)},
            "decomposition": decomposition,
            "baselines": {"predict_parent_auc": [{"kappa": x["kappa"], "auc": x["auc"]} for x in actual["parent"]["nll"]],
                          "predict_mean_rail_auc": [{"kappa": x["kappa"], "auc": mean_auc} for x in actual["merge"]["nll"]],
                          "forecast_flat_auc": [{"kappa": x["kappa"], "auc": forecast_mean_auc} for x in actual["merge"]["nll"]]}}

def _recipe_mean_baselines(cells):
    for cell in cells:
        others = [x for x in cells if x["recipe"] == cell["recipe"] and x["cell_id"] != cell["cell_id"]]
        used = "recipe_leave_one_out"
        if not others:
            others = [x for x in cells if x["cell_id"] != cell["cell_id"]]
            used = "family_leave_one_out"
        if not others:
            raise ValueError("B3 needs another cell in the family")
        means = []
        for x in cell["actual"]["merge"]["nll"]:
            values = [_metric(y["actual"]["merge"], "nll", "kappa", x["kappa"])["auc"] for y in others]
            means.append({"kappa": x["kappa"], "auc": float(np.mean(values))})
        cell["baselines"]["recipe_mean_auc"] = means
        cell["baselines"]["recipe_mean_auc_source"] = {"used": used,
                                                           "cell_ids": [x["cell_id"] for x in others]}

def analyze_family(path):
    with open(path) as f:
        data = json.load(f)
    family, cells = data.get("family", Path(path).stem), []
    parent_greedy, merge_greedy = [], []
    for src in data["domains"]:
        parent_greedy.extend(data["parent_scores"][src][src])
    for name, recipe in data["recipes"].items():
        for k in recipe["domain_idx"]:
            src = data["domains"][k]
            merge_greedy.extend(recipe["merge_scores"][src])
            cell = make_cell(data, name, src)
            if cell is not None:
                cells.append(cell)
    _recipe_mean_baselines(cells)
    result = {"family": family, "input_sha256": sha256_file(path),
              "greedy_exact_vs_margin_proxy": {"parent": _agreement(parent_greedy),
              "merge": _agreement(merge_greedy), "all": _agreement(parent_greedy + merge_greedy)},
              "cells": cells}
    del data
    return result

def _family_mae(cells):
    pred, b1, b2a, b2b, b3, star = [], [], [], [], [], []
    for cell in cells:
        actual = cell["actual"]["merge"]["nll"]
        forecast = cell["forecast"]["merge"]["nll"]
        parent = cell["baselines"]["predict_parent_auc"]
        oracle = cell["baselines"]["predict_mean_rail_auc"]
        forecast_flat = cell["baselines"]["forecast_flat_auc"]
        recipe = cell["baselines"]["recipe_mean_auc"]
        pred.extend(abs(a["auc"] - p["auc"]) for a, p in zip(actual, forecast))
        b1.extend(abs(a["auc"] - p["auc"]) for a, p in zip(actual, parent))
        b2a.extend(abs(a["auc"] - p["auc"]) for a, p in zip(actual, oracle))
        b2b.extend(abs(a["auc"] - p["auc"]) for a, p in zip(actual, forecast_flat))
        b3.extend(abs(a["auc"] - p["auc"]) for a, p in zip(actual, recipe))
        star.append(_star_hit(cell))
    return {"n": len(pred), "forecast_auc_mae": None if not pred else float(np.mean(pred)),
            "predict_parent_auc_mae": None if not b1 else float(np.mean(b1)),
            "predict_mean_rail_auc_mae": None if not b2a else float(np.mean(b2a)),
            "forecast_flat_auc_mae": None if not b2b else float(np.mean(b2b)),
            "recipe_mean_auc_mae": None if not b3 else float(np.mean(b3)),
            "kappa_star_within_one_step": None if not star else float(np.mean(star))}

def family_cluster_resample(family_cells, rng):
    """Resample families, then their cells, with replacement."""
    names = tuple(family_cells)
    if not names or any(not family_cells[x] for x in names):
        raise ValueError("bootstrap needs nonempty cell groups")
    sampled = []
    for i in rng.integers(len(names), size=len(names)):
        name, cells = names[i], family_cells[names[i]]
        sampled.extend((name, cells[j]) for j in rng.integers(len(cells), size=len(cells)))
    return sampled

def _decomposition_values(cells, metric):
    names = ("greedy_rate", "argmax_event_rate", "margin_q0", "nll_weakest", "nll_mean")
    if not cells:
        return {name: None for name in names}
    return {name: float(np.mean([c["decomposition"][name] if name in names[:2]
                                 else c["decomposition"][name][metric] for c in cells])) for name in names}

def _decomposition_point(cells):
    return {"n_cells": len(cells), "auc": _decomposition_values(cells, "auc"),
            "tpr_at_1pct_fpr": _decomposition_values(cells, "tpr_at_1pct_fpr")}

def _percentile_ci(values):
    values = [x for x in values if x is not None]
    if not values:
        return {"lower_95": None, "upper_95": None, "n_valid": 0}
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"lower_95": float(lo), "upper_95": float(hi), "n_valid": len(values)}

def _decomposition_cis(points):
    names = ("greedy_rate", "argmax_event_rate", "margin_q0", "nll_weakest", "nll_mean")
    return {metric: {name: _percentile_ci([p[metric][name] for p in points]) for name in names}
            for metric in ("auc", "tpr_at_1pct_fpr")}

def decomposition_summary(family_cells):
    family_cells = {name: cells for name, cells in family_cells.items() if cells}
    cells = [c for group in family_cells.values() for c in group]
    all_point = _decomposition_point(cells)
    dead = [c for c in cells if c["decomposition"]["greedy_rate"] <= .02]
    dead_point = _decomposition_point(dead)
    dead_point["margin_q0_auc_ge_0_70_fraction"] = None if not dead else float(np.mean(
        [c["decomposition"]["margin_q0"]["auc"] >= .70 for c in dead]))
    rng, all_boot, dead_boot = np.random.default_rng(SEED), [], []
    for _ in range(BOOTSTRAP_REPLICATES) if family_cells else ():
        sample = [c for _, c in family_cluster_resample(family_cells, rng)]
        all_boot.append(_decomposition_point(sample))
        sampled_dead = [c for c in sample if c["decomposition"]["greedy_rate"] <= .02]
        point = _decomposition_point(sampled_dead)
        point["margin_q0_auc_ge_0_70_fraction"] = None if not sampled_dead else float(np.mean(
            [c["decomposition"]["margin_q0"]["auc"] >= .70 for c in sampled_dead]))
        dead_boot.append(point)
    return {"all_cells": all_point, "dead_extraction_cells": dead_point,
            "bootstrap": {"method": "families_then_cells_with_replacement", "replicates": BOOTSTRAP_REPLICATES,
                          "seed": SEED, "ci_level": .95, "all_cells": _decomposition_cis(all_boot),
                          "dead_extraction_cells": dict(_decomposition_cis(dead_boot),
                              margin_q0_auc_ge_0_70_fraction=_percentile_ci(
                                  [p["margin_q0_auc_ge_0_70_fraction"] for p in dead_boot]))}}

def require_frozen():
    freeze = Path(__file__).with_name("FROZEN.sha256")
    digest = sha256_file(__file__)
    if not freeze.is_file() or digest not in freeze.read_text().split():
        raise RuntimeError("--held-out refuses unfrozen udf_core.py: create matching oral_swing/FROZEN.sha256")

def run(results_dir, families, held_out=False):
    np.random.seed(SEED)
    if held_out:
        require_frozen()
        if set(families) != set(HELD_FAMILIES) or len(families) != len(HELD_FAMILIES):
            raise ValueError("--held-out requires exactly: " + ",".join(HELD_FAMILIES))
    family_results = []
    for family in families:
        path = Path(results_dir) / (family + ".json")
        if not path.is_file():
            raise FileNotFoundError(path)
        family_results.append(analyze_family(path))
    per_family = {x["family"]: _family_mae(x["cells"]) for x in family_results}
    passed = [v for v in per_family.values() if v["n"] and v["forecast_auc_mae"] < .05 and
              v["forecast_auc_mae"] < v["predict_parent_auc_mae"] and
              v["forecast_auc_mae"] < v["forecast_flat_auc_mae"] and
              v["forecast_auc_mae"] < v["recipe_mean_auc_mae"]]
    stars = [_star_hit(c) for f in family_results for c in f["cells"]]
    return {"schema_version": "udf-v1", "seed": SEED, "score_orientation": "higher_is_member",
            "udf_core_sha256": sha256_file(__file__), "held_out": bool(held_out),
            "input_family_sha256": {x["family"]: x["input_sha256"] for x in family_results},
            "families": family_results, "summary": {"per_family": per_family,
            "decomposition": decomposition_summary({x["family"]: x["cells"] for x in family_results}),
            "heldout_primary_gate": {"families_passing": len(passed), "passes": len(passed) >= 2},
            "heldout_secondary_gate": {"kappa_star_recovery": None if not stars else float(np.mean(stars)),
            "passes": bool(stars) and float(np.mean(stars)) >= .70}}}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_dir"); p.add_argument("out_json")
    p.add_argument("--families", required=True, help="comma-separated family names")
    p.add_argument("--held-out", action="store_true")
    a = p.parse_args(argv)
    result = run(a.results_dir, [x for x in a.families.split(",") if x], a.held_out)
    with open(a.out_json, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)

if __name__ == "__main__":
    main()
