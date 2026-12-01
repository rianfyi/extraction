import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from udf_core import (DEV_FAMILIES, a_kappa, affine_transport, count_eligible_cells,
                      decomposition_summary, family_cluster_resample, rank_auc,
                      tpr_at_1pct_fpr, _recipe_mean_baselines)


def rec(i, logps, margins=None, greedy_exact=1):
    logps = list(map(float, logps))
    return {"id": i, "logps": logps, "margins": margins or [1.0] * len(logps),
            "mean_nll": -float(np.mean(logps)), "greedy_exact": greedy_exact}


def test_1_a_kappa_mean_nll_and_member_orientation():
    parent_members = [rec("m1", [-.05, -.10, -.15]), rec("m2", [-.1, -.2, -.1])]
    nonmembers = [rec("o1", [-3., -2., -4.]), rec("o2", [-2., -3., -4.])]
    for row in parent_members + nonmembers:
        assert a_kappa(row, 1.0) == pytest.approx(row["mean_nll"], abs=1e-6)
    scores_m = [-a_kappa(r["logps"], 1.0) for r in parent_members]
    scores_o = [-a_kappa(r["logps"], 1.0) for r in nonmembers]
    assert rank_auc(scores_m, scores_o) > .5  # direction guard: own parent is not inverted


def test_2_a_kappa_is_naive_min_k_percent_prob():
    logps = np.array([-.1, -3.2, -.5, -2.1, -.7, -4.0, -.2, -1.7, -.3, -2.8])
    k = int(np.ceil(.20 * len(logps)))
    naive_min_k_nll = -np.sort(logps)[:k].mean()  # lowest log-probs, written independently
    assert a_kappa(logps, .20) == pytest.approx(naive_min_k_nll)


def test_3_a_kappa_monotone_non_increasing():
    rng = np.random.default_rng(20260726)
    for _ in range(50):
        logps = rng.normal(-2, 1, size=37)
        values = [a_kappa(logps, k) for k in np.linspace(.01, 1, 100)]
        assert np.all(np.diff(values) <= 1e-12)


def test_4_rank_auc_matches_bruteforce_pairs_with_ties():
    rng = np.random.default_rng(7)
    for _ in range(40):
        member = rng.integers(0, 5, 19).astype(float)
        out = rng.integers(0, 5, 23).astype(float)
        brute = np.mean([float(m > o) + .5 * float(m == o) for m in member for o in out])
        assert rank_auc(member, out) == pytest.approx(brute)


def test_5_tpr_uses_disjoint_out_cal_and_out_ver():
    got = tpr_at_1pct_fpr([1.0], [0.0, 0.0], [100.0, 100.0], ["c0", "c1"], ["v0", "v1"])
    assert got["threshold"] == 0.0 and got["tpr_at_1pct_fpr"] == 1.0 and got["fpr_out_ver"] == 1.0
    with pytest.raises(AssertionError, match="overlap"):
        tpr_at_1pct_fpr([1.0], [0.0], [2.0], ["same"], ["same"])


def test_6_affine_transport_endpoints():
    base = np.array([-.3, 1.2, 4.0]); parent = np.array([-2.1, -1.0, 3.5])
    assert np.array_equal(affine_transport(base, parent, 0), base)
    assert np.array_equal(affine_transport(base, parent, 1), parent)


def test_7_flip_unify_171_cell_regression():
    results_dir = os.environ.get("RESULTS_DIR")
    if not results_dir:
        pytest.skip("RESULTS_DIR is absent; real-data 171-cell integration regression is unavailable")
    assert Path(results_dir).is_dir(), "RESULTS_DIR was set but is not a directory"
    assert count_eligible_cells(results_dir, DEV_FAMILIES) == 171


def decomp_cell(cell_id, recipe, greedy, margin_auc, weakest_auc, mean_auc):
    return {"cell_id": cell_id, "recipe": recipe, "baselines": {},
            "actual": {"merge": {"nll": [{"kappa": .05, "auc": weakest_auc},
                                         {"kappa": 1.0, "auc": mean_auc}]}},
            "decomposition": {"greedy_rate": greedy, "argmax_event_rate": greedy + .1,
            "margin_q0": {"auc": margin_auc, "tpr_at_1pct_fpr": margin_auc / 2},
            "nll_weakest": {"kappa": .05, "auc": weakest_auc, "tpr_at_1pct_fpr": weakest_auc / 2},
            "nll_mean": {"auc": mean_auc, "tpr_at_1pct_fpr": mean_auc / 2}}}


def test_8_decomposition_bootstrap_is_deterministic():
    groups = {"f1": [decomp_cell("r:a", "r", 0, .8, .7, .9),
                     decomp_cell("r:b", "r", .1, .6, .5, .7)],
              "f2": [decomp_cell("s:a", "s", .02, .75, .65, .85)]}
    assert decomposition_summary(groups) == decomposition_summary(groups)


def test_9_family_cluster_resampling_varies_family_composition():
    groups = {"a": ["a0", "a1"], "b": ["b0", "b1", "b2"]}
    rng, compositions = np.random.default_rng(20260726), set()
    for _ in range(20):
        counts = Counter(family for family, _ in family_cluster_resample(groups, rng))
        assert counts["a"] % len(groups["a"]) == 0
        assert counts["b"] % len(groups["b"]) == 0
        compositions.add((counts["a"], counts["b"]))
    assert len(compositions) > 1  # whole families, not a fixed per-cell sample


def test_10_recipe_mean_is_leave_one_cell_out():
    cells = [decomp_cell("r:a", "r", 0, .8, .6, .7),
             decomp_cell("r:b", "r", 0, .8, .8, .9),
             decomp_cell("solo:a", "solo", 0, .8, .5, .6)]
    _recipe_mean_baselines(cells)
    for cell in cells:
        used = cell["baselines"]["recipe_mean_auc_source"]
        assert cell["cell_id"] not in used["cell_ids"]
    assert cells[0]["baselines"]["recipe_mean_auc"] == [{"kappa": .05, "auc": .8},
                                                            {"kappa": 1.0, "auc": .9}]
    assert cells[2]["baselines"]["recipe_mean_auc_source"]["used"] == "family_leave_one_out"


def test_11_decomposition_selects_dead_extraction_cells():
    groups = {"f1": [decomp_cell("r:a", "r", 0, .8, .7, .9),
                     decomp_cell("r:b", "r", .04, .4, .5, .6)],
              "f2": [decomp_cell("s:a", "s", .02, .6, .3, .8)]}
    got = decomposition_summary(groups)
    all_cells, dead = got["all_cells"], got["dead_extraction_cells"]
    assert all_cells["n_cells"] == 3 and dead["n_cells"] == 2
    assert all_cells["auc"]["greedy_rate"] == pytest.approx(.02)
    assert dead["auc"]["greedy_rate"] == pytest.approx(.01)
    assert dead["auc"]["margin_q0"] == pytest.approx(.7)
    assert dead["margin_q0_auc_ge_0_70_fraction"] == pytest.approx(.5)
