"""Tests for udf_primary. Synthetic fixtures only -- the real dataset is not included in this release."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import udf_primary as P  # noqa: E402


def _rec(rid, rng, T=32, member=True, extractable=False):
    """Members are fit better (less negative logps). extractable => every margin > 0."""
    logps = rng.normal(-0.3 if member else -2.0, 0.4, T)
    margins = rng.normal(3.0 if extractable else -0.2, 1.0, T)
    if extractable:
        margins = np.abs(margins) + 0.1
    return {"id": rid, "logps": logps.tolist(), "margins": margins.tolist(),
            "mean_nll": float(-logps.mean()), "greedy_exact": int(extractable)}


def _pool(prefix, n, rng, member, extractable):
    return [_rec(f"{prefix}:{i}", rng, member=member, extractable=extractable) for i in range(n)]


def _family(name, seed=0, merge_extractable=False):
    rng = np.random.default_rng(seed)
    src = "biomed"
    return {
        "family": name, "domains": [src],
        "parent_scores": {src: {src: _pool("mem", 20, rng, True, True),
                                "out_cal": _pool("cal", 30, rng, False, False),
                                "out_ver": _pool("ver", 30, rng, False, False)}},
        "recipes": {"lin_AB_50": {
            "domain_idx": [0], "domains": [src], "method": "linear", "weights": [0.5],
            "geometry": {"beta": [0.5], "rho": 0.0},
            "merge_scores": {src: _pool("mem", 20, rng, True, merge_extractable),
                             "out_cal": _pool("cal", 30, rng, False, False),
                             "out_ver": _pool("ver", 30, rng, False, False)}}}}


def _write(tmp_path, name, **kw):
    p = tmp_path / (name + ".json")
    p.write_text(json.dumps(_family(name, **kw)))
    return p


# (i) floor convention, and equality with a naive Min-K% implementation
def test_a_kappa_floor_matches_naive_mink_and_uses_floor():
    rng = np.random.default_rng(0)
    logps = rng.normal(-1, 1, 32)
    # naive Min-K% Prob, written straight from the definition: mean of the K% LOWEST log-probs
    k = max(1, int(0.20 * 32))
    naive_mink = float(np.sort(logps)[:k].mean())
    assert k == 6, "floor convention must take 6 of 32 tokens at K=20, not 7"
    assert P.a_kappa_floor(logps, 0.20) == pytest.approx(-naive_mink, abs=1e-12)
    ceil_k = int(np.ceil(0.20 * 32))
    assert ceil_k == 7 and P.a_kappa_floor(logps, 0.20) != pytest.approx(
        float(-np.sort(logps)[:ceil_k].mean()), abs=1e-12)


def test_a_kappa_floor_endpoints():
    logps = np.array([-1.0, -2.0, -3.0, -4.0])
    assert P.a_kappa_floor(logps, 1.0) == pytest.approx(2.5)      # mean NLL
    assert P.a_kappa_floor(logps, 0.01) == pytest.approx(4.0)     # max NLL via max(1,...)


# (ii) the mean-preserving null preserves each record's mean exactly
def test_null_preserves_per_record_mean():
    rng = np.random.default_rng(1)
    parent = [_rec("a", rng), _rec("b", rng)]
    merge = [_rec("a", rng), _rec("b", rng)]
    nulls = P._null_rows({r["id"]: r for r in parent}, merge, np.random.default_rng(3))
    assert len(nulls) == 2
    for n, m in zip(nulls, merge):
        assert np.mean(n["logps"]) == pytest.approx(np.mean(m["logps"]), abs=1e-9)
        assert np.mean(n["margins"]) == pytest.approx(np.mean(m["margins"]), abs=1e-9)
        # and it is a genuine reallocation, not the identity
        assert not np.allclose(n["logps"], m["logps"])


# (iii) determinism
def test_run_is_deterministic(tmp_path):
    _write(tmp_path, "famA", seed=5)
    a = P.run(str(tmp_path), ["famA"])
    b = P.run(str(tmp_path), ["famA"])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# (iv) the bootstrap resamples FAMILIES, so between-family spread reaches the CI
def test_bootstrap_is_family_clustered(tmp_path):
    lo = [{"greedy_rate": 0.0, "argmax_event_rate": 0.0,
           "actual": {d: {"auc": 0.60, "tpr": 0.1} for d in P.DETS},
           "parent": {d: {"auc": 1.0, "tpr": 1.0} for d in P.DETS},
           "null": {d: {"auc": 0.60, "tpr": 0.1} for d in P.DETS}} for _ in range(6)]
    hi = [{"greedy_rate": 0.0, "argmax_event_rate": 0.0,
           "actual": {d: {"auc": 0.95, "tpr": 0.9} for d in P.DETS},
           "parent": {d: {"auc": 1.0, "tpr": 1.0} for d in P.DETS},
           "null": {d: {"auc": 0.95, "tpr": 0.9} for d in P.DETS}} for _ in range(6)]
    boot = P._bootstrap({"lo": lo, "hi": hi})
    band = boot["ci95"]["dead.auc.margin_q0"]
    # a family-clustered bootstrap can draw (lo,lo) or (hi,hi), so the CI must span nearly
    # the whole 0.60..0.95 gap; a per-cell bootstrap would concentrate tightly around 0.775
    assert band[0] <= 0.62 and band[1] >= 0.93, band


# (v) dead-extraction subsetting
def test_dead_extraction_subset():
    mk = lambda g: {"greedy_rate": g, "argmax_event_rate": g,
                    "actual": {d: {"auc": 0.8, "tpr": 0.2} for d in P.DETS},
                    "parent": {d: {"auc": 1.0, "tpr": 1.0} for d in P.DETS},
                    "null": {d: {"auc": 0.8, "tpr": 0.2} for d in P.DETS}}
    s = P._summary([mk(0.0), mk(0.02), mk(0.5)])
    assert s["n_cells"] == 3 and s["n_dead_extraction"] == 2


# (vi) end-to-end: the decomposition reproduces the qualitative claim on a synthetic merge
def test_end_to_end_decomposition(tmp_path):
    _write(tmp_path, "famA", seed=11, merge_extractable=False)
    _write(tmp_path, "famB", seed=12, merge_extractable=False)
    out = P.run(str(tmp_path), ["famA", "famB"])
    assert out["mink_convention"].startswith("floor")
    # each synthetic family has 1 cell, below MIN_CELLS, so both are reported degenerate
    assert out["excluded_degenerate"] == ["famA", "famB"]
    for fam in ("famA", "famB"):
        assert out["per_family"][fam]["degenerate"] is True
        cell = out["families"][0 if fam == "famA" else 1]["cells"][0]
        assert cell["greedy_rate"] == 0.0            # extraction dead by construction
        assert cell["n_null"] == P.N_NULL
        assert cell["actual"]["nll_mean"]["auc"] > 0.7   # membership still separable
