#!/usr/bin/env python3
"""Re-analysis of the submitted per-cell discordance (headline_trace_data/discordance_cells.json).
run_family.py scores calibration/verification non-members from DOMS[0] (biomed) only, while members
come from four source domains. This restricts to biomed-source cells, where members and non-members
share a domain, and recomputes the equal-base macro, pooled rate and leave-one-base-out range.
Legacy span view (first target token excluded), like every submitted run_family number."""
import json, collections, statistics as st, sys
p = sys.argv[1] if len(sys.argv) > 1 else "headline_trace_data/discordance_cells.json"
c = json.load(open(p))["cells"]
def macro(cells):
    fam = collections.defaultdict(list)
    for r in cells: fam[r["family"]].append(r["discordant"])
    return st.mean(st.mean(v) for v in fam.values())
bio = [r for r in c if r["source"] == "biomed"]
fams = sorted({r["family"] for r in bio})
lobo = [macro([r for r in bio if r["family"] != f]) for f in fams]
n = sum(r["n_parent_extractable"] for r in bio)
print(f"all cells macro {macro(c):.4f} ({len(c)} cells)")
print(f"biomed-only macro {macro(bio):.4f} over {len(fams)} bases, {len(bio)} cells")
print(f"biomed pooled {sum(r['discordant']*r['n_parent_extractable'] for r in bio)/n:.4f} of {n} records")
print(f"biomed LOBO {min(lobo):.3f}-{max(lobo):.3f}; mean realized FPR {st.mean(r['realized_fpr'] for r in bio):.4f}")
print(f"min per-base biomed rate {min(st.mean([r['discordant'] for r in bio if r['family']==f]) for f in fams):.3f}")
