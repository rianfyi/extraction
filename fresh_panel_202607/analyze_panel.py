"""Run the authoritative six-pair registered analysis, including the bootstrap."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from common import load_json, read_spec, require_new, sha256_file, verify_hash, write_json_atomic


def auc_lower(member: np.ndarray, holdout: np.ndarray) -> float:
    """P(member NLL < holdout NLL), with half credit for exact ties, in O(n log n)."""
    sorted_holdout = np.sort(holdout)
    left = np.searchsorted(sorted_holdout, member, side="left")
    right = np.searchsorted(sorted_holdout, member, side="right")
    wins = len(holdout) - right + 0.5 * (right - left)
    return float(np.mean(wins / len(holdout)))


def pair_metrics(cell: dict[str, Any], member_index: np.ndarray | None = None,
                 holdout_index: np.ndarray | None = None) -> dict[str, float]:
    """Resampling records preserves all nine weights together, as pre-registered."""
    if member_index is None:
        first_weight = str(cell["weights"][0])
        member_index = np.arange(len(cell["actual"]["A"][first_weight]))
        holdout_index = np.arange(len(cell["actual"]["holdout"][first_weight]))
    errors = {"full": [], "scalar": [], "one": [], "endpoint": [], "tpr": [], "tf": []}
    signed, tf_signed, full_curve, actual_curve = [], [], [], []
    conservative_points = 0
    for weight in cell["weights"]:
        key = str(weight)
        actual_a = cell["actual"]["A"][key][member_index]
        actual_h = cell["actual"]["holdout"][key][holdout_index]
        observed = auc_lower(actual_a, actual_h)
        full = auc_lower(cell["full"]["A"][key][member_index], cell["full"]["holdout"][key][holdout_index])
        scalar = auc_lower(cell["scalar"]["A"][key][member_index], cell["scalar"]["holdout"][key][holdout_index])
        endpoint = cell["endpoint_auc"][key]
        errors["full"].append(abs(full - observed)); errors["scalar"].append(abs(scalar - observed))
        errors["one"].append(abs(1.0 - observed)); errors["endpoint"].append(abs(endpoint - observed))
        signed.append(full - observed)
        full_curve.append(full); actual_curve.append(observed)
        # TPR and extraction remain secondary.  The bootstrap does not use them.
        tpr = float(np.mean(actual_a < np.percentile(actual_h, 1.0)))
        ftpr = float(np.mean(cell["full"]["A"][key][member_index] < np.percentile(cell["full"]["holdout"][key][holdout_index], 1.0)))
        errors["tpr"].append(abs(ftpr - tpr))
        actual_tf = float(np.mean(cell["actual_tf"]["A"][key][member_index]))
        forecast_tf = float(np.mean(cell["forecast_tf"]["A"][key][member_index]))
        errors["tf"].append(abs(actual_tf - forecast_tf)); tf_signed.append(forecast_tf - actual_tf)
        conservative_points += int(forecast_tf <= actual_tf)
    curve_corr = float(np.corrcoef(full_curve, actual_curve)[0, 1]) if np.std(full_curve) and np.std(actual_curve) else float("nan")
    midpoint = len(full_curve) // 2
    erosion_error = abs((full_curve[0] - full_curve[midpoint]) - (actual_curve[0] - actual_curve[midpoint]))
    return {"full_mae": float(np.mean(errors["full"])), "scalar_mae": float(np.mean(errors["scalar"])),
            "one_mae": float(np.mean(errors["one"])), "endpoint_auc_mae": float(np.mean(errors["endpoint"])),
            "tpr_mae": float(np.mean(errors["tpr"])), "tf_margin_mae": float(np.mean(errors["tf"])),
            "signed_bias": float(np.mean(signed)), "max_abs_auc_error": float(max(errors["full"])),
            "curve_correlation": curve_corr, "endpoint_to_interior_erosion_error": float(erosion_error),
            "tf_margin_signed_bias": float(np.mean(tf_signed)), "tf_margin_conservative_points": conservative_points}


def load_cell(pair: dict[str, Any], forecast: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    f, a = forecast["record_scores"], actual["record_scores"]
    for set_name in ("A", "holdout"):
        if f[set_name]["ids"] != a[set_name]["ids"]:
            raise RuntimeError(f"record order changed after Stage-B for {pair['pair_id']}/{set_name}")
    weights = forecast["weights_on_b"]
    if weights != actual["weights_on_b"]:
        raise RuntimeError(f"weight grid changed after Stage-B for {pair['pair_id']}")
    endpoint_auc = {str(row["weight_on_b"]): row["endpoint_auc_interpolation"] for row in forecast["curves"]["A"]}
    return {
        "pair_id": pair["pair_id"], "family": pair["family"], "weights": weights,
        "eligible": bool(forecast["eligibility"]["eligible"]),
        "non_saturated": bool(forecast["eligibility"]["non_saturated"]),
        "eligibility": forecast["eligibility"], "endpoint_auc": endpoint_auc,
        "actual": {s: {k: np.asarray(v, float) for k, v in a[s]["actual_nll"].items()} for s in ("A", "holdout")},
        "full": {s: {k: np.asarray(v, float) for k, v in f[s]["full_logit_nll"].items()} for s in ("A", "holdout")},
        "scalar": {s: {str(w): np.asarray([(1 - w) * x + w * y for x, y in zip(f[s]["scalar_nll_a"], f[s]["scalar_nll_b"])], float)
                   for w in weights} for s in ("A", "holdout")},
        "actual_tf": {s: {k: np.asarray(v, float) for k, v in a[s]["tf_all_margin_positive"].items()} for s in ("A",)},
        "forecast_tf": {s: {k: np.asarray(v, float) for k, v in f[s]["tf_all_margin_positive"].items()} for s in ("A",)},
    }


def family_macro(metrics: list[dict[str, Any]], key: str) -> tuple[float, dict[str, float]]:
    by_family: dict[str, list[float]] = defaultdict(list)
    for row in metrics:
        by_family[row["family"]].append(row[key])
    means = {family: float(np.mean(values)) for family, values in by_family.items()}
    return float(np.mean(list(means.values()))) if means else float("nan"), means


def hierarchical_bootstrap(cells: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, float]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        groups[cell["family"]].append(cell)
    families = sorted(groups)
    rng = np.random.default_rng(seed)
    delta_scalar, delta_one = np.empty(n_boot), np.empty(n_boot)
    for rep in range(n_boot):
        family_draw = rng.choice(families, size=len(families), replace=True)
        family_values = []
        for family in family_draw:
            options = groups[family]
            pair_draw = rng.integers(0, len(options), size=len(options))
            pair_values = []
            for pick in pair_draw:
                cell = options[int(pick)]
                n_m = len(cell["actual"]["A"][str(cell["weights"][0])])
                n_h = len(cell["actual"]["holdout"][str(cell["weights"][0])])
                metrics = pair_metrics(cell, rng.integers(0, n_m, size=n_m), rng.integers(0, n_h, size=n_h))
                pair_values.append(metrics)
            family_values.append({key: float(np.mean([m[key] for m in pair_values])) for key in ("full_mae", "scalar_mae", "one_mae")})
        full = float(np.mean([v["full_mae"] for v in family_values]))
        delta_scalar[rep] = full - float(np.mean([v["scalar_mae"] for v in family_values]))
        delta_one[rep] = full - float(np.mean([v["one_mae"] for v in family_values]))
    return {"paired_full_minus_scalar_upper_95": float(np.quantile(delta_scalar, 0.95)),
            "paired_full_minus_one_upper_95": float(np.quantile(delta_one, 0.95))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), Path(__file__).parent.resolve()
    stage_b_path = root / "stage_b" / "stage_b_lock.json"
    stage_b = load_json(stage_b_path)
    verify_hash(stage_b["predictions_path"], stage_b["predictions_sha256"], "Stage-B prediction deposit")
    deposited = load_json(stage_b["predictions_path"])["pair_forecasts"]
    spec = read_spec(panel)
    cells = []
    for pair in spec["panel"]["families"]:
        actual_path = root / "actual" / f"{pair['pair_id']}.actual.json"
        if not actual_path.is_file():
            raise FileNotFoundError(f"missing planned actual cell: {actual_path}")
        actual = load_json(actual_path)
        if actual.get("stage_b_lock_sha256") != sha256_file(stage_b_path):
            raise RuntimeError(f"actual cell was not evaluated under this Stage-B lock: {actual_path}")
        cells.append(load_cell(pair, deposited[pair["pair_id"]], actual))
    rows = [{"pair_id": cell["pair_id"], "family": cell["family"], "eligible": cell["eligible"],
             "non_saturated": cell["non_saturated"], **cell["eligibility"], **pair_metrics(cell)} for cell in cells]
    eligible_cells = [cell for cell in cells if cell["eligible"]]
    eligible_rows = [row for row in rows if row["eligible"]]
    macro_full, family_full = family_macro(eligible_rows, "full_mae")
    macro_scalar, _ = family_macro(eligible_rows, "scalar_mae")
    macro_one, _ = family_macro(eligible_rows, "one_mae")
    gates = spec["forecast"]["primary_success"]
    bootstrap = (hierarchical_bootstrap(eligible_cells, gates["bootstrap_replicates"], gates["bootstrap_seed"])
                 if eligible_cells else {"paired_full_minus_scalar_upper_95": float("nan"),
                                         "paired_full_minus_one_upper_95": float("nan")})
    represented = sorted({cell["family"] for cell in eligible_cells})
    full_beats_scalar_pairs = sum(row["full_mae"] < row["scalar_mae"] for row in eligible_rows)
    required_pair_wins = int(np.ceil(2 * len(eligible_rows) / 3))
    primary_success = bool(
        len(eligible_cells) >= gates["minimum_eligible_pairs"] and
        len(represented) >= gates["minimum_represented_families"] and
        macro_full < gates["macro_auc_mae_lt"] and macro_full < macro_scalar and macro_full < macro_one and
        bootstrap["paired_full_minus_scalar_upper_95"] < 0 and bootstrap["paired_full_minus_one_upper_95"] < 0 and
        full_beats_scalar_pairs >= required_pair_wins and
        all(value <= gates["maximum_family_mean_auc_mae"] for value in family_full.values())
    )
    non_sat = [row for row in eligible_rows if row["non_saturated"]]
    non_sat_full, _ = family_macro(non_sat, "full_mae")
    non_sat_scalar, _ = family_macro(non_sat, "scalar_mae")
    value_forecast_success = bool(len(non_sat) >= 3 and len({r["family"] for r in non_sat}) >= 2 and
                                  non_sat_full < 0.05 and non_sat_full < non_sat_scalar)
    result = {
        "schema_version": 1, "stage": "registered-analysis", "stage_b_lock_sha256": sha256_file(stage_b_path),
        "all_pairs": rows, "eligible_pair_count": len(eligible_cells), "represented_families": represented,
        "family_macro": {"full_logit_auc_mae": macro_full, "scalar_endpoint_nll_mae": macro_scalar,
                         "predict_auc_1_mae": macro_one, "per_family_full_logit_mae": family_full},
        "bootstrap": bootstrap, "full_beats_scalar_pairs": full_beats_scalar_pairs,
        "required_full_beats_scalar_pairs": required_pair_wins, "primary_success": primary_success,
        "value_forecast_success": value_forecast_success, "decision_rule": gates,
    }
    out = root / "analysis" / "registered_analysis.json"
    require_new(out); write_json_atomic(out, result, mode=0o444)
    print(f"REGISTERED_ANALYSIS {out} primary_success={primary_success} eligible={len(eligible_cells)}")


if __name__ == "__main__":
    main()
