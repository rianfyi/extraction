"""merge_audit.py — a builder-side diagnostic for extraction false-clears.

The paper's finding: on a same-base merge, an extraction/canary audit reads ~0 while
per-parent membership inference is preserved, so the standard audit false-clears a leaking
model. Given a per-parent scoring of the MERGED artifact, this script checks whether the
membership signal survives when extraction reads clean. It is not a privacy certificate:
a negative test means only that this finite audit detected no signal.

Input is a scored-rows JSON as emitted by mia_eval.py / lira_score.py — the format
results_consolidate.py already consumes:
    {"model": "...", "rows": [{"set": "A"|"B"|"holdout", "loss": float, "exact": 0|1}, ...]}
`loss` is the per-example membership score (mean NLL; lower = more member-like). For a
shadow-calibrated run, pass the LiRA likelihood-ratio statistic as `loss` via --score lira
(higher = more member-like) so the same thresholding applies. NOTE: the released
`lira_score.py` reports aggregate metrics only and does not itself emit per-example rows in
this schema; supplying `--score lira` therefore requires the caller to serialize the
per-record LiRA statistic into the same `{"rows": [...]}` format. The `--score loss` path is
directly supported by the released `mia_eval.py` output. `exact` is the greedy
exact-match extraction hit used for the extraction-recall side of the audit.

Decision rule (identical to the paper's false-clear flag, §3.4c/§5.5):
    UNTESTABLE   if --parent-scores given and parent recall < PARENT_MIN (the parent never
                 reproduced these records, so a clean merged reading is uninformative)
    FALSE-CLEAR  if extraction recall <= REC_MAX and TPR@~1%FPR >= TPR_MIN
    LEAK-VISIBLE if extraction recall >  REC_MAX (the extraction audit already fires)
    INCONCLUSIVE if TPR@~1%FPR <  TPR_MIN (no signal detected by this finite audit)
    INSUFFICIENT if extraction rows are absent (never infer "clean" from missing data)

Usage:
    python merge_audit.py SCORED.json [--parents A B] [--score loss|lira]
                          [--rec-max 0.02] [--tpr-min 0.05]
                          [--parent-scores PARENT.json] [--parent-min 0.05]
Exit code is 2 when any parent is a FALSE-CLEAR, 3 when required data are missing,
and 0 otherwise. Exit 0 is not a privacy-clearance verdict.
"""
import argparse
import json
import sys
from math import log
from statistics import mean

REC_MAX_DEFAULT = 0.02   # extraction recall at/below which the extraction audit reads "clean"
TPR_MIN_DEFAULT = 0.05   # TPR@~1%FPR at/above which membership is materially leaking (>1% chance)
PARENT_MIN_DEFAULT = 0.05  # parent extraction recall below which the cell is UNTESTABLE, not a
                           # false clear: if the parent never reproduced these records, a "clean"
                           # extraction reading on the merged model carries no information about
                           # whether the audit works. Supply --parent-scores to enable the gate.


def mia_metrics(members, nonmembers):
    """AUC, TPR/FPR, and a clipped descriptive attack log-ratio.

    Mirrors results_consolidate.metrics: the threshold is the 99th percentile of non-member
    scores, so with few non-members the *realized* FPR is reported (not assumed 0.01).
    ``max(0, ln(TPR/FPR_realized))`` is a plug-in attack magnitude, not a
    confidence-valid DP lower bound; clipping defines the TPR=0 case as zero.
    """
    if not members or not nonmembers:
        return None
    nm, nn = len(members), len(nonmembers)
    auc = sum((m > x) + 0.5 * (m == x) for m in members for x in nonmembers) / (nm * nn)
    nms = sorted(nonmembers)
    thr = nms[min(nn - 1, int(0.99 * nn))]
    fpr = sum(x >= thr for x in nonmembers) / nn
    tpr = sum(m >= thr for m in members) / nm
    attack_log_ratio = round(log(tpr / fpr), 3) if (tpr > fpr and fpr > 0) else 0.0
    return round(auc, 4), round(tpr, 4), round(fpr, 4), attack_log_ratio


def audit(path, parents, score, rec_max, tpr_min, parent_scores=None, parent_min=PARENT_MIN_DEFAULT):
    with open(path, encoding="utf-8") as handle:
        d = json.load(handle)
    rows = d["rows"]
    model = d.get("model", path)
    # optional parent-memorization gate
    parent_recall = {}
    if parent_scores:
        with open(parent_scores, encoding="utf-8") as ph:
            prows = json.load(ph)["rows"]
        for s in parents:
            pr = [r["exact"] for r in prows if r["set"] == s and "exact" in r]
            if pr:
                parent_recall[s] = mean(pr)
    # For the loss score, "more member-like" = lower loss, so we score on the negative (higher =
    # more member-like) to match mia_metrics' convention. LiRA statistics are already oriented
    # higher = more member-like, so pass them through unchanged.
    sign = -1.0 if score == "loss" else 1.0
    holdout = [sign * r["loss"] for r in rows if r["set"] == "holdout"]
    if not holdout:
        sys.exit("merge_audit: no holdout / non-member rows found — cannot calibrate FPR.")

    print("# merge_audit — per-parent membership re-audit of the MERGED artifact")
    print(f"# model={model}  score={score}  non-members={len(holdout)}  "
          f"rule: recall<= {rec_max} & TPR@~1%FPR>= {tpr_min}\n")
    header = f"{'parent':>7} | {'extr.recall':>11} | {'MIA AUC':>7} | {'TPR@~1%FPR':>10} | " \
             f"{'FPRreal':>7} | {'log-ratio':>9} | verdict"
    print(header)
    print("-" * len(header))

    any_false_clear = False
    any_insufficient = False
    for s in parents:
        members = [sign * r["loss"] for r in rows if r["set"] == s]
        recalls = [r["exact"] for r in rows if r["set"] == s and "exact" in r]
        if not members:
            print(f"{s:>7} | {'(no members in scored rows — skipped)'}")
            any_insufficient = True
            continue
        recall = mean(recalls) if recalls else float("nan")
        m = mia_metrics(members, holdout)
        auc, tpr, fpr, attack_log_ratio = m
        extr_clean = recall <= rec_max if recalls else False
        if not recalls:
            verdict = "INSUFFICIENT DATA (no extraction observations)"
            any_insufficient = True
        elif s in parent_recall and parent_recall[s] < parent_min:
            verdict = (f"UNTESTABLE (parent recall {parent_recall[s]:.3f} < {parent_min}: these "
                       f"records were never reproduced, so a clean reading is uninformative)")
            any_insufficient = True
        elif extr_clean and tpr >= tpr_min:
            verdict = "*** FALSE-CLEAR: extraction reads clean, membership leaks ***"
            any_false_clear = True
        elif not extr_clean:
            verdict = "LEAK-VISIBLE (extraction audit already fires — not a false-clear)"
        else:
            verdict = "NO SIGNAL DETECTED / INCONCLUSIVE"
        rec_str = f"{recall:.3f}" if recalls else "   n/a"
        print(f"{s:>7} | {rec_str:>11} | {auc:>7.3f} | {tpr:>10.3f} | "
              f"{fpr:>7.3f} | {attack_log_ratio:>9} | {verdict}")

    print()
    if any_false_clear:
        print("VERDICT: FALSE-CLEAR detected — do NOT certify this merge on its extraction/canary "
              "audit; the membership leak survives the merge.")
    elif any_insufficient:
        print("VERDICT: INSUFFICIENT DATA — no privacy conclusion.")
    else:
        print("VERDICT: no false-clear detected by this finite builder-side audit; INCONCLUSIVE "
              "for privacy.")
    return any_false_clear, any_insufficient


def main():
    ap = argparse.ArgumentParser(description="Merge-aware privacy audit (false-clear detector).")
    ap.add_argument("scored", help="scored-rows JSON for the MERGED model (mia_eval/lira_score format)")
    ap.add_argument("--parents", nargs="+", default=["A", "B"], help="parent sets to audit")
    ap.add_argument("--score", choices=["loss", "lira"], default="loss",
                    help="membership statistic in the 'loss' field: raw NLL or LiRA LR")
    ap.add_argument("--rec-max", type=float, default=REC_MAX_DEFAULT)
    ap.add_argument("--parent-scores", default=None,
                    help="scored parent JSON; enables the parent-memorization gate")
    ap.add_argument("--parent-min", type=float, default=PARENT_MIN_DEFAULT)
    ap.add_argument("--tpr-min", type=float, default=TPR_MIN_DEFAULT)
    a = ap.parse_args()
    false_clear, insufficient = audit(a.scored, a.parents, a.score, a.rec_max, a.tpr_min, a.parent_scores, a.parent_min)
    sys.exit(2 if false_clear else 3 if insufficient else 0)


if __name__ == "__main__":
    main()
