"""Same-record audit discordance: the paper's operational claim, tested on identical records.

The paper's headline compares an aggregate extraction recall against an aggregate membership AUC.
That is an ecological comparison: it does not establish that the SAME records which stopped being
reproducible are still flagged as members. This measures exactly that.

For each cell (family, recipe, source domain):
  1. Restrict to records the PARENT could actually reproduce (measured greedy_exact == 1).
  2. Set the membership threshold using ONLY calibration non-members of the transformed state:
         tau = 1st percentile of mean-NLL over merge out_cal
     (lower NLL = more member-like, so member-positive iff mean_nll <= tau)
  3. Verify the realized false-positive rate on the DISJOINT out_ver pool.
  4. Report, among those parent-extractable records:
         discordant  = became non-extractable under the operation AND still member-positive
         concordant  = became non-extractable AND no longer member-positive
         still_extr  = remained extractable

`discordant` is the same-record false-clear rate: a generation-only auditor clears these records
while a membership audit at a held-out-calibrated ~1% FPR still flags them.

numpy + stdlib only. Usage: python discordance.py RESULTS_DIR OUT_JSON [--families a,b,c]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FAMILIES = ("gemma2_2b", "qwen25_3b", "llama32_3b", "llama32_1b", "qwen25_15b",
            "pythia_14b", "qwen3_17b", "qwen25_05b", "pythia_1b")


def by_id(rows, field="mean_nll"):
    return {r["id"]: r for r in rows if r.get(field) is not None}


def cell_discordance(data, recipe_name, src):
    recipe = data["recipes"][recipe_name]
    merged = recipe["merge_scores"]
    if "out_cal" not in merged or "out_ver" not in merged:
        return None
    parent = by_id(data["parent_scores"][src][src])
    merge = by_id(merged[src])
    cal = [r["mean_nll"] for r in merged["out_cal"] if r.get("mean_nll") is not None]
    ver = [r["mean_nll"] for r in merged["out_ver"] if r.get("mean_nll") is not None]
    if not cal or not ver:
        return None

    # threshold from CALIBRATION non-members only; FPR verified on the disjoint VERIFICATION pool
    tau = float(np.percentile(cal, 1.0))
    fpr = float(np.mean(np.asarray(ver) <= tau))

    # records the parent could actually reproduce (measured greedy decode)
    ids = [i for i in merge if i in parent and int(parent[i].get("greedy_exact", 0)) == 1]
    if len(ids) < 10:
        return None

    still_extr = disc = conc = 0
    for i in ids:
        m = merge[i]
        extr_now = int(m.get("greedy_exact", 0)) == 1
        member_pos = float(m["mean_nll"]) <= tau
        if extr_now:
            still_extr += 1
        elif member_pos:
            disc += 1
        else:
            conc += 1
    n = len(ids)
    return dict(recipe=recipe_name, source=src, n_parent_extractable=n,
                tau=tau, realized_fpr=fpr,
                still_extractable=still_extr / n,
                discordant=disc / n, concordant=conc / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results_dir")
    ap.add_argument("out_json")
    ap.add_argument("--families", default=",".join(FAMILIES))
    a = ap.parse_args()

    out, per_family = [], {}
    for fam in [f for f in a.families.split(",") if f]:
        p = Path(a.results_dir) / f"{fam}.json"
        if not p.is_file():
            continue
        data = json.load(open(p))
        doms = data["domains"]
        cells = []
        for rn, rc in data["recipes"].items():
            for k in rc["domain_idx"]:
                c = cell_discordance(data, rn, doms[k])
                if c:
                    c["family"] = fam
                    cells.append(c)
                    out.append(c)
        if cells:
            per_family[fam] = dict(
                n_cells=len(cells),
                discordant=float(np.mean([c["discordant"] for c in cells])),
                still_extractable=float(np.mean([c["still_extractable"] for c in cells])),
                realized_fpr=float(np.mean([c["realized_fpr"] for c in cells])))
        del data

    print(f"{'family':14} {'cells':>6} {'still extr':>11} {'DISCORDANT':>11} {'realized FPR':>13}")
    for f, v in sorted(per_family.items()):
        print(f"{f:14} {v['n_cells']:6d} {v['still_extractable']:11.3f} "
              f"{v['discordant']:11.3f} {v['realized_fpr']:13.4f}")

    d = np.array([c["discordant"] for c in out])
    macro = float(np.mean([v["discordant"] for v in per_family.values()]))
    # leave-one-family-out on the equal-family macro
    loo = {f: float(np.mean([v["discordant"] for g, v in per_family.items() if g != f]))
           for f in per_family}
    print(f"\ncells: {len(out)} | pooled discordant {d.mean():.3f} | equal-family macro {macro:.3f}")
    print(f"leave-one-family-out range: {min(loo.values()):.3f} - {max(loo.values()):.3f} "
          f"(all positive: {all(v > 0 for v in loo.values())})")
    print(f"mean realized FPR on held-out verification pool: "
          f"{np.mean([v['realized_fpr'] for v in per_family.values()]):.4f}")

    json.dump({"cells": out, "per_family": per_family, "macro_discordant": macro,
               "leave_one_family_out": loo}, open(a.out_json, "w"), indent=1)
    print(f"\nwrote {a.out_json}")


if __name__ == "__main__":
    main()
