"""Run the registered selection-aware analysis for the non-saturated panel.

The observed analysis uses one immutable Stage-S selection per block and
confirmation-only endpoints. Its 20,000-replicate primary bootstrap keeps the named
families fixed, resamples the spec-derived blocks within each family, jointly resamples
screening IDs across all exposures and reruns the selector, then jointly
resamples confirmatory member/holdout IDs across every weight and predictor.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from common import (confirm_eligible, load_json, panel_cardinalities, read_spec,
                    require_new, selection_rule, sha256_file, verify_hash,
                    write_json_atomic)
from evaluate_after_stage_b import SETS, stage_c_marker_path, verify_stage_b, verify_stage_c_start_marker


METRIC_KEYS = (
    "full_logit_auc_mae",
    "scalar_endpoint_nll_auc_mae",
    "endpoint_auc_interpolation_mae",
    "fixed_ceiling_auc_mae",
)
BASELINE_KEYS = METRIC_KEYS[1:]
BASELINE_LABELS = {
    "scalar_endpoint_nll_auc_mae": "scalar_endpoint_nll",
    "endpoint_auc_interpolation_mae": "endpoint_auc_interpolation",
    "fixed_ceiling_auc_mae": "fixed_ceiling_1",
}


def auc_lower(member: np.ndarray | list[float], holdout: np.ndarray | list[float]) -> float:
    """P(member NLL < holdout NLL), with half credit for exact ties."""
    member_array = np.asarray(member, dtype=float)
    holdout_array = np.asarray(holdout, dtype=float)
    if member_array.ndim != 1 or holdout_array.ndim != 1 or not len(member_array) or not len(holdout_array):
        raise ValueError("AUC requires two non-empty one-dimensional samples")
    sorted_holdout = np.sort(holdout_array)
    left = np.searchsorted(sorted_holdout, member_array, side="left")
    right = np.searchsorted(sorted_holdout, member_array, side="right")
    wins = len(sorted_holdout) - right + 0.5 * (right - left)
    return float(np.mean(wins / len(sorted_holdout)))


def tpr_at_one_percent(member: np.ndarray, holdout: np.ndarray) -> float:
    return float(np.mean(member < np.percentile(holdout, 1.0)))


def _array(values: Any, expected: int, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (expected,):
        raise RuntimeError(f"{label} has shape {result.shape}, expected ({expected},)")
    if not np.all(np.isfinite(result)):
        raise RuntimeError(f"{label} contains non-finite values")
    return result


def _ids(values: Any, expected: int, label: str) -> list[str]:
    if not isinstance(values, list) or len(values) != expected or len(set(values)) != expected:
        raise RuntimeError(f"{label} must contain exactly {expected} unique IDs")
    if any(not isinstance(value, str) or not value for value in values):
        raise RuntimeError(f"{label} contains an invalid ID")
    return values


def _weight_arrays(values: Any, weights: list[float], expected: int, label: str) -> dict[str, np.ndarray]:
    expected_keys = {str(weight) for weight in weights}
    if not isinstance(values, dict) or set(values) != expected_keys:
        raise RuntimeError(f"{label} has the wrong weight grid")
    return {
        str(weight): _array(values[str(weight)], expected, f"{label}[{weight}]")
        for weight in weights
    }


def _close(got: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(float(got), float(expected), rel_tol=0.0, abs_tol=tolerance):
        raise RuntimeError(f"{label} mismatch: deposited={got}, recomputed={expected}")


def _load_cell(cell: dict[str, Any], screen: dict[str, Any], forecast: dict[str, Any],
               actual: dict[str, Any], screen_n: int, confirm_n: int,
               weights: list[float]) -> dict[str, Any]:
    """Validate and convert one cell's Stage-S/B/C record-level deposits."""
    identity = ("cell_id", "pair_id", "family", "repeat")
    for key in identity:
        if screen.get(key) != cell[key] or forecast.get(key) != cell[key] or actual.get(key) != cell[key]:
            raise RuntimeError(f"cross-stage {key} mismatch for {cell['cell_id']}")
    if actual.get("stage") != "C-actual-linear-merges" or actual.get("schema_version") != 2:
        raise RuntimeError(f"wrong Stage-C schema for {cell['cell_id']}")
    if actual.get("weights_on_b") != weights or actual.get("planned_merge_count") != len(weights):
        raise RuntimeError(f"wrong Stage-C weight grid for {cell['cell_id']}")
    if actual.get("confirm_partition_only") is not True or actual.get("firewall_valid") is not True:
        raise RuntimeError(f"Stage-C firewall/partition declaration failed for {cell['cell_id']}")
    if actual.get("method") != "Linear":
        raise RuntimeError(f"unregistered merge method for {cell['cell_id']}")

    screen_scores = screen.get("record_scores", {})
    forecast_scores = forecast.get("record_scores", {})
    actual_scores = actual.get("record_scores", {})
    if set(forecast_scores) != set(SETS) or set(actual_scores) != set(SETS):
        raise RuntimeError(f"incomplete confirmatory record scores for {cell['cell_id']}")

    screen_ids = {
        role: _ids(screen_scores.get("ids", {}).get(role), screen_n,
                   f"{cell['cell_id']} Stage-S {role} IDs")
        for role in ("A", "holdout")
    }
    confirm_ids = {
        role: _ids(forecast_scores[role].get("ids"), confirm_n,
                   f"{cell['cell_id']} Stage-B {role} IDs")
        for role in SETS
    }
    for role in SETS:
        expected_ids = _ids(
            forecast_scores[role].get("ids"), confirm_n,
            f"{cell['cell_id']} Stage-B {role} IDs"
        )
        if actual_scores[role].get("ids") != expected_ids:
            raise RuntimeError(f"Stage-B/C record order changed for {cell['cell_id']}/{role}")

    result = {
        "cell_id": cell["cell_id"],
        "pair_id": cell["pair_id"],
        "family": cell["family"],
        "repeat": int(cell["repeat"]),
        "weights": weights,
        "screen_ids": screen_ids,
        "screen_endpoint_a": {
            role: _array(screen_scores["endpoint_nll_a"][role], screen_n,
                         f"{cell['cell_id']} screen endpoint A/{role}")
            for role in ("A", "holdout")
        },
        "screen_endpoint_b": {
            role: _array(screen_scores["endpoint_nll_b"][role], screen_n,
                         f"{cell['cell_id']} screen endpoint B/{role}")
            for role in ("A", "holdout")
        },
        "confirm_ids": confirm_ids,
        "endpoint_a": {
            role: _array(forecast_scores[role]["scalar_nll_a"], confirm_n,
                         f"{cell['cell_id']} confirm endpoint A/{role}")
            for role in SETS
        },
        "endpoint_b": {
            role: _array(forecast_scores[role]["scalar_nll_b"], confirm_n,
                         f"{cell['cell_id']} confirm endpoint B/{role}")
            for role in SETS
        },
        "full": {
            role: _weight_arrays(forecast_scores[role]["full_logit_nll"], weights, confirm_n,
                                 f"{cell['cell_id']} full-logit/{role}")
            for role in SETS
        },
        "actual": {
            role: _weight_arrays(actual_scores[role]["actual_nll"], weights, confirm_n,
                                 f"{cell['cell_id']} actual/{role}")
            for role in SETS
        },
        "forecast_tf": _weight_arrays(
            forecast_scores["A"]["tf_all_margin_positive"], weights, confirm_n,
            f"{cell['cell_id']} forecast extraction/A"
        ),
        "actual_tf": _weight_arrays(
            actual_scores["A"]["tf_all_margin_positive"], weights, confirm_n,
            f"{cell['cell_id']} actual extraction/A"
        ),
        "forecast_eligibility": forecast.get("eligibility", {}),
        "actual_curves": actual.get("curves", {}),
    }

    screen_a = auc_lower(result["screen_endpoint_a"]["A"], result["screen_endpoint_a"]["holdout"])
    screen_b = auc_lower(result["screen_endpoint_b"]["A"], result["screen_endpoint_b"]["holdout"])
    _close(screen["a_auc"], screen_a, f"{cell['cell_id']} screening AUC(A)")
    _close(screen["b_auc"], screen_b, f"{cell['cell_id']} screening AUC(B)")
    return result


def primary_cell_metrics(cell: dict[str, Any], member_index: np.ndarray | None = None,
                         holdout_index: np.ndarray | None = None,
                         include_curves: bool = False) -> dict[str, Any]:
    """Recompute eligibility and the four AUC-MAE estimands from record IDs."""
    if member_index is None:
        member_index = np.arange(len(cell["confirm_ids"]["A"]))
    if holdout_index is None:
        holdout_index = np.arange(len(cell["confirm_ids"]["holdout"]))

    endpoint_a_member = cell["endpoint_a"]["A"][member_index]
    endpoint_a_holdout = cell["endpoint_a"]["holdout"][holdout_index]
    endpoint_b_member = cell["endpoint_b"]["A"][member_index]
    endpoint_b_holdout = cell["endpoint_b"]["holdout"][holdout_index]
    a_auc = auc_lower(endpoint_a_member, endpoint_a_holdout)
    b_auc = auc_lower(endpoint_b_member, endpoint_b_holdout)
    eligible = confirm_eligible(a_auc, b_auc)

    curves = {
        "actual_auc": [],
        "full_logit_auc": [],
        "scalar_endpoint_nll_auc": [],
        "endpoint_auc_interpolation": [],
        "fixed_ceiling_1": [],
    }
    for weight in cell["weights"]:
        key = str(weight)
        curves["actual_auc"].append(auc_lower(
            cell["actual"]["A"][key][member_index],
            cell["actual"]["holdout"][key][holdout_index],
        ))
        curves["full_logit_auc"].append(auc_lower(
            cell["full"]["A"][key][member_index],
            cell["full"]["holdout"][key][holdout_index],
        ))
        scalar_member = (1.0 - weight) * endpoint_a_member + weight * endpoint_b_member
        scalar_holdout = (1.0 - weight) * endpoint_a_holdout + weight * endpoint_b_holdout
        curves["scalar_endpoint_nll_auc"].append(auc_lower(scalar_member, scalar_holdout))
        curves["endpoint_auc_interpolation"].append((1.0 - weight) * a_auc + weight * b_auc)
        curves["fixed_ceiling_1"].append(1.0)

    actual_auc = np.asarray(curves["actual_auc"])
    result: dict[str, Any] = {
        "confirmatory_eligibility": {
            "parent_a_auc": a_auc,
            "parent_b_on_a_auc": b_auc,
            "a_minus_b": a_auc - b_auc,
            "eligible": bool(eligible),
        },
        "full_logit_auc_mae": float(np.mean(np.abs(np.asarray(curves["full_logit_auc"]) - actual_auc))),
        "scalar_endpoint_nll_auc_mae": float(
            np.mean(np.abs(np.asarray(curves["scalar_endpoint_nll_auc"]) - actual_auc))
        ),
        "endpoint_auc_interpolation_mae": float(
            np.mean(np.abs(np.asarray(curves["endpoint_auc_interpolation"]) - actual_auc))
        ),
        "fixed_ceiling_auc_mae": float(
            np.mean(np.abs(np.asarray(curves["fixed_ceiling_1"]) - actual_auc))
        ),
    }
    if include_curves:
        result["auc_curves"] = {
            name: [float(value) for value in values] for name, values in curves.items()
        }
    return result


def reverse_b_cell_metrics(cell: dict[str, Any]) -> dict[str, float]:
    """Secondary, non-rescuing B-versus-holdout forecast errors.

    Stage B deposits the complete B-side endpoint records and curves.  This
    check uses them verbatim, but is not part of selection, eligibility,
    bootstrap, or the registered A-side decision.
    """
    endpoint_a_b, endpoint_a_holdout = cell["endpoint_a"]["B"], cell["endpoint_a"]["holdout"]
    endpoint_b_b, endpoint_b_holdout = cell["endpoint_b"]["B"], cell["endpoint_b"]["holdout"]
    a_auc = auc_lower(endpoint_a_b, endpoint_a_holdout)
    b_auc = auc_lower(endpoint_b_b, endpoint_b_holdout)
    actual, full, scalar, interpolation = [], [], [], []
    for weight in cell["weights"]:
        key = str(weight)
        actual.append(auc_lower(cell["actual"]["B"][key], cell["actual"]["holdout"][key]))
        full.append(auc_lower(cell["full"]["B"][key], cell["full"]["holdout"][key]))
        scalar.append(auc_lower(
            (1.0 - weight) * endpoint_a_b + weight * endpoint_b_b,
            (1.0 - weight) * endpoint_a_holdout + weight * endpoint_b_holdout,
        ))
        interpolation.append((1.0 - weight) * a_auc + weight * b_auc)
    actual_array = np.asarray(actual)
    return {
        "reverse_b_full_logit_auc_mae": float(np.mean(np.abs(np.asarray(full) - actual_array))),
        "reverse_b_scalar_endpoint_nll_auc_mae": float(np.mean(np.abs(np.asarray(scalar) - actual_array))),
        "reverse_b_endpoint_auc_interpolation_mae": float(
            np.mean(np.abs(np.asarray(interpolation) - actual_array))
        ),
        "reverse_b_fixed_ceiling_auc_mae": float(np.mean(np.abs(1.0 - actual_array))),
    }


def reverse_b_secondary_summary(selected_rows: list[dict[str, Any]], families: list[str]) -> dict[str, Any]:
    """Equal-family B-side descriptive summary, explicitly outside primary gates."""
    keys = tuple(f"reverse_b_{key}" for key in METRIC_KEYS)
    per_family = {}
    for family in families:
        rows = [row for row in selected_rows if row["family"] == family]
        per_family[family] = {
            "included_selected_blocks": len(rows),
            **{key: float(np.mean([row[key] for row in rows])) if rows else None for key in keys},
        }
    represented = all(per_family[family]["included_selected_blocks"] for family in families)
    return {
        "analysis_role": "secondary_non_rescuing_reverse_b_forecast_error",
        "may_not_rescue_or_replace_primary": True,
        "definition": "mean_within_all_stage_s_selected_blocks_then_equal_weight_across_fixed_families",
        "all_families_represented": represented,
        "per_family": per_family,
        **{
            key: float(np.mean([per_family[family][key] for family in families])) if represented else None
            for key in keys
        },
    }


def secondary_cell_metrics(cell: dict[str, Any], primary: dict[str, Any]) -> dict[str, Any]:
    """Registered secondary membership, extraction, erosion, and utility outcomes."""
    actual_curve = np.asarray(primary["auc_curves"]["actual_auc"])
    forecast_curve = np.asarray(primary["auc_curves"]["full_logit_auc"])
    signed = forecast_curve - actual_curve
    tpr_errors, extraction_errors, extraction_signed = [], [], []
    conservative = 0
    utility = []
    for weight in cell["weights"]:
        key = str(weight)
        actual_member = cell["actual"]["A"][key]
        actual_holdout = cell["actual"]["holdout"][key]
        forecast_member = cell["full"]["A"][key]
        forecast_holdout = cell["full"]["holdout"][key]
        tpr_errors.append(abs(
            tpr_at_one_percent(forecast_member, forecast_holdout) -
            tpr_at_one_percent(actual_member, actual_holdout)
        ))
        actual_extraction = float(np.mean(cell["actual_tf"][key]))
        forecast_extraction = float(np.mean(cell["forecast_tf"][key]))
        extraction_errors.append(abs(forecast_extraction - actual_extraction))
        extraction_signed.append(forecast_extraction - actual_extraction)
        conservative += int(forecast_extraction <= actual_extraction)
        utility.append({
            "weight_on_b": weight,
            "actual_holdout_mean_nll": float(np.mean(actual_holdout)),
            "actual_parent_b_member_mean_nll": float(np.mean(cell["actual"]["B"][key])),
            "actual_parent_a_member_mean_nll": float(np.mean(actual_member)),
        })
    correlation = (
        float(np.corrcoef(forecast_curve, actual_curve)[0, 1])
        if np.std(forecast_curve) > 0 and np.std(actual_curve) > 0 else None
    )
    midpoint = cell["weights"].index(0.5)
    erosion_error = abs(
        (forecast_curve[0] - forecast_curve[midpoint]) -
        (actual_curve[0] - actual_curve[midpoint])
    )
    return {
        "tpr_1pct_mae": float(np.mean(tpr_errors)),
        "maximum_absolute_auc_error": float(np.max(np.abs(signed))),
        "full_logit_signed_auc_bias": float(np.mean(signed)),
        "endpoint_to_interior_erosion_error": float(erosion_error),
        "curve_correlation": correlation,
        "extraction_affine_margin_mae": float(np.mean(extraction_errors)),
        "extraction_affine_margin_signed_bias": float(np.mean(extraction_signed)),
        "extraction_conservative_points": int(conservative),
        "extraction_total_points": len(cell["weights"]),
        "utility_by_weight": utility,
    }


def _observed_selection(blocks: list[dict[str, Any]], repeats: list[int],
                        deposited: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Rerun and verify the frozen Stage-S selector for the observed panel."""
    result: dict[str, dict[str, Any]] = {}
    if set(deposited) != {block["pair_id"] for block in blocks}:
        raise RuntimeError("Stage-S selection deposit does not cover every frozen block")
    for block in blocks:
        scores = {}
        for repeat in repeats:
            cell = block["cells"][repeat]
            scores[repeat] = {
                "a_auc": auc_lower(cell["screen_endpoint_a"]["A"],
                                   cell["screen_endpoint_a"]["holdout"]),
                "b_auc": auc_lower(cell["screen_endpoint_b"]["A"],
                                   cell["screen_endpoint_b"]["holdout"]),
            }
        repeat, admissible = selection_rule(scores, repeats)
        choice = block["cells"][repeat]
        frozen = deposited[block["pair_id"]]
        if (frozen.get("cell_id") != choice["cell_id"] or frozen.get("repeat") != repeat or
                bool(frozen.get("screen_admissible")) != admissible):
            raise RuntimeError(f"Stage-S frozen selector mismatch for {block['pair_id']}")
        result[block["pair_id"]] = {
            "pair_id": block["pair_id"],
            "family": block["family"],
            "cell_id": choice["cell_id"],
            "repeat": repeat,
            "screen_admissible": admissible,
            "screen_scores": {str(key): value for key, value in scores.items()},
        }
    return result


def _family_macro(rows: list[dict[str, Any]], families: list[str]) -> dict[str, Any]:
    """Average blocks within family, then give each named family equal weight."""
    by_family = {family: [row for row in rows if row["family"] == family] for family in families}
    per_family: dict[str, Any] = {}
    for family in families:
        per_family[family] = {
            "included_selected_blocks": len(by_family[family]),
            **{
                key: (
                    float(np.mean([row[key] for row in by_family[family]]))
                    if by_family[family] else None
                )
                for key in METRIC_KEYS
            },
        }
    all_represented = all(by_family[family] for family in families)
    macro = {
        key: (
            float(np.mean([per_family[family][key] for family in families]))
            if all_represented else None
        )
        for key in METRIC_KEYS
    }
    return {
        "definition": "mean_within_included_blocks_then_equal_weight_across_fixed_families",
        "all_families_represented": all_represented,
        "per_family": per_family,
        **macro,
    }


def _upper_bound(values: list[float], total: int, quantile_method: str) -> dict[str, Any]:
    """Return the registered one-sided bound from defined bootstrap draws."""
    if len(values) != total or total < 1:
        raise ValueError("every bootstrap replicate must contribute one finite statistic")
    if quantile_method != "higher":
        raise ValueError(f"unsupported registered quantile method: {quantile_method}")
    bound = float(np.quantile(values, 0.95, method=quantile_method))
    return {
        "one_sided_upper_95": bound,
        "replicates": total,
        "all_replicates_defined": True,
    }


def _legacy_linear_quantile_with_infinite_failures(values: list[float], failure_count: int,
                                                    total: int, quantile: float) -> float | None:
    """Reproduce the completed panel's conservative eligible-only bound."""
    if len(values) + failure_count != total:
        raise ValueError("legacy bootstrap value/failure counts do not sum to total")
    if not 0.0 <= quantile <= 1.0 or total < 1:
        raise ValueError("invalid legacy quantile request")
    ordered = np.sort(np.asarray(values, dtype=float))
    position = quantile * (total - 1)
    lower, upper = int(math.floor(position)), int(math.ceil(position))

    def at(index: int) -> float:
        return float(ordered[index]) if index < len(ordered) else float("inf")

    low, high = at(lower), at(upper)
    if lower == upper:
        answer = low
    else:
        fraction = position - lower
        answer = low + fraction * (high - low) if np.isfinite(high) else float("inf")
    return float(answer) if np.isfinite(answer) else None


def _legacy_eligible_only_upper_bound(values: list[float], underinformative: int,
                                      total: int) -> dict[str, Any]:
    """Preserve the old conditional and +infinity-conservative summaries."""
    return {
        "one_sided_upper_95": _legacy_linear_quantile_with_infinite_failures(
            values, underinformative, total, 0.95
        ),
        "conditional_on_informative_upper_95": (
            float(np.quantile(values, 0.95)) if values else None
        ),
        "informative_replicates": len(values),
        "underinformative_replicates_treated_as_positive_infinity": underinformative,
    }


def nested_selection_bootstrap(blocks: list[dict[str, Any]], families: list[str],
                               repeats: list[int], n_boot: int, seed: int,
                               quantile_method: str = "higher") -> dict[str, Any]:
    """Execute the all-selected-block nested, selection-aware bootstrap."""
    grouped = {family: [block for block in blocks if block["family"] == family]
               for family in families}
    blocks_per_family = {family: len(grouped[family]) for family in families}
    if not all(blocks_per_family.values()) or len(set(blocks_per_family.values())) != 1:
        raise RuntimeError("bootstrap requires the same positive frozen block count in every fixed family")
    rng = np.random.default_rng(seed)
    full_values: list[float] = []
    differences = {key: [] for key in BASELINE_KEYS}
    selection_counts: dict[str, Counter[int]] = {
        family: Counter() for family in families
    }
    sampled_block_counts: Counter[str] = Counter()
    selected_k_counts: Counter[int] = Counter()

    for _ in range(n_boot):
        family_metrics: dict[str, list[dict[str, Any]]] = {family: [] for family in families}
        selected_k = 0
        for family in families:
            options = grouped[family]
            for pick in rng.integers(0, len(options), size=len(options)):
                block = options[int(pick)]
                sampled_block_counts[block["pair_id"]] += 1
                first = block["cells"][repeats[0]]
                screen_member = rng.integers(0, len(first["screen_ids"]["A"]),
                                             size=len(first["screen_ids"]["A"]))
                screen_holdout = rng.integers(0, len(first["screen_ids"]["holdout"]),
                                              size=len(first["screen_ids"]["holdout"]))
                scores = {
                    repeat: {
                        "a_auc": auc_lower(cell["screen_endpoint_a"]["A"][screen_member],
                                           cell["screen_endpoint_a"]["holdout"][screen_holdout]),
                        "b_auc": auc_lower(cell["screen_endpoint_b"]["A"][screen_member],
                                           cell["screen_endpoint_b"]["holdout"][screen_holdout]),
                    }
                    for repeat, cell in block["cells"].items()
                }
                chosen_repeat, _ = selection_rule(scores, repeats)
                selection_counts[family][chosen_repeat] += 1
                selected = block["cells"][chosen_repeat]
                member_index = rng.integers(0, len(selected["confirm_ids"]["A"]),
                                            size=len(selected["confirm_ids"]["A"]))
                holdout_index = rng.integers(0, len(selected["confirm_ids"]["holdout"]),
                                             size=len(selected["confirm_ids"]["holdout"]))
                family_metrics[family].append(primary_cell_metrics(selected, member_index, holdout_index))
                selected_k += 1
        selected_k_counts[selected_k] += 1
        macro = {
            key: float(np.mean([np.mean([row[key] for row in family_metrics[family]])
                                for family in families]))
            for key in METRIC_KEYS
        }
        full_values.append(macro["full_logit_auc_mae"])
        for baseline in BASELINE_KEYS:
            differences[baseline].append(macro["full_logit_auc_mae"] - macro[baseline])

    if len(full_values) != n_boot:
        raise AssertionError("bootstrap accounting error")
    return {
        "replicates": n_boot,
        "rng": "numpy.random.Generator(PCG64)",
        "seed": seed,
        "one_sided_quantile": {"quantile": 0.95, "method": quantile_method},
        "families_fixed": families,
        "blocks_resampled_within_family": next(iter(blocks_per_family.values())),
        "screen_ids_resampled_jointly_across_exposures": True,
        "selector_rerun_each_sampled_block": True,
        "confirm_ids_resampled_jointly_across_weights_and_predictors": True,
        "weights_resampled": False,
        "eligibility_recomputed": True,
        "defined_replicates": n_boot,
        "all_replicates_defined": True,
        "selected_block_k_distribution": {str(key): value for key, value in sorted(selected_k_counts.items())},
        "selected_repeat_distribution": {
            family: {str(key): value for key, value in sorted(selection_counts[family].items())}
            for family in families
        },
        "sampled_block_distribution": dict(sorted(sampled_block_counts.items())),
        "family_macro_full_logit_auc_mae": _upper_bound(full_values, n_boot, quantile_method),
        "paired_full_minus_baseline": {
            BASELINE_LABELS[key]: _upper_bound(differences[key], n_boot, quantile_method)
            for key in BASELINE_KEYS
        },
        "defined_replicate_policy": (
            "every sampled selected block contributes to its fixed-family macro; "
            "endpoint-regime support never filters a primary or bootstrap block"
        ),
    }


def nested_eligible_only_secondary_bootstrap(
        blocks: list[dict[str, Any]], families: list[str], repeats: list[int],
        n_boot: int = 10000, seed: int = 20260725, minimum_eligible: int = 4,
) -> dict[str, Any]:
    """Repeat the old eligible-only bootstrap as a non-rescuing secondary.

    Unlike the powered primary bootstrap, this deliberately filters on the
    confirmatory endpoint regime and treats K<4 or a missing fixed family as
    positive infinity for its success-bound summaries. It is retained solely
    for continuity with the completed panel and is never read by the powered
    decision rule.
    """
    grouped = {family: [block for block in blocks if block["family"] == family]
               for family in families}
    blocks_per_family = {family: len(grouped[family]) for family in families}
    if not all(blocks_per_family.values()) or len(set(blocks_per_family.values())) != 1:
        raise RuntimeError("secondary bootstrap requires equal positive block counts per fixed family")
    rng = np.random.default_rng(seed)
    full_values: list[float] = []
    differences = {key: [] for key in BASELINE_KEYS}
    selection_counts = {family: Counter() for family in families}
    sampled_block_counts: Counter[str] = Counter()
    eligible_k_counts: Counter[int] = Counter()
    missing_family_counts: Counter[str] = Counter()
    fewer_than_minimum = 0
    underinformative = 0

    for _ in range(n_boot):
        family_metrics = {family: [] for family in families}
        eligible_k = 0
        for family in families:
            options = grouped[family]
            for pick in rng.integers(0, len(options), size=len(options)):
                block = options[int(pick)]
                sampled_block_counts[block["pair_id"]] += 1
                first = block["cells"][repeats[0]]
                screen_member = rng.integers(
                    0, len(first["screen_ids"]["A"]), size=len(first["screen_ids"]["A"])
                )
                screen_holdout = rng.integers(
                    0, len(first["screen_ids"]["holdout"]),
                    size=len(first["screen_ids"]["holdout"])
                )
                scores = {}
                for repeat in repeats:
                    cell = block["cells"][repeat]
                    scores[repeat] = {
                        "a_auc": auc_lower(cell["screen_endpoint_a"]["A"][screen_member],
                                           cell["screen_endpoint_a"]["holdout"][screen_holdout]),
                        "b_auc": auc_lower(cell["screen_endpoint_b"]["A"][screen_member],
                                           cell["screen_endpoint_b"]["holdout"][screen_holdout]),
                    }
                chosen_repeat, _ = selection_rule(scores, repeats)
                selection_counts[family][chosen_repeat] += 1
                selected = block["cells"][chosen_repeat]
                member_index = rng.integers(
                    0, len(selected["confirm_ids"]["A"]), size=len(selected["confirm_ids"]["A"])
                )
                holdout_index = rng.integers(
                    0, len(selected["confirm_ids"]["holdout"]),
                    size=len(selected["confirm_ids"]["holdout"])
                )
                metrics = primary_cell_metrics(selected, member_index, holdout_index)
                if metrics["confirmatory_eligibility"]["eligible"]:
                    family_metrics[family].append(metrics)
                    eligible_k += 1

        eligible_k_counts[eligible_k] += 1
        missing = [family for family in families if not family_metrics[family]]
        for family in missing:
            missing_family_counts[family] += 1
        if eligible_k < minimum_eligible:
            fewer_than_minimum += 1
        if eligible_k < minimum_eligible or missing:
            underinformative += 1
            continue
        per_family = {
            family: {key: float(np.mean([row[key] for row in family_metrics[family]]))
                     for key in METRIC_KEYS}
            for family in families
        }
        macro = {key: float(np.mean([per_family[family][key] for family in families]))
                 for key in METRIC_KEYS}
        full_values.append(macro["full_logit_auc_mae"])
        for baseline in BASELINE_KEYS:
            differences[baseline].append(macro["full_logit_auc_mae"] - macro[baseline])

    if len(full_values) + underinformative != n_boot:
        raise AssertionError("secondary bootstrap accounting error")
    return {
        "analysis_role": "secondary_non_rescuing_eligible_only_legacy_repeat",
        "may_not_rescue_or_replace_primary": True,
        "replicates": n_boot,
        "rng": "numpy.random.Generator(PCG64)",
        "seed": seed,
        "families_fixed": families,
        "blocks_resampled_within_family": next(iter(blocks_per_family.values())),
        "screen_ids_resampled_jointly_across_exposures": True,
        "selector_rerun_each_sampled_block": True,
        "confirm_ids_resampled_jointly_across_weights_and_predictors": True,
        "weights_resampled": False,
        "eligibility_recomputed": True,
        "underinformative_replicates": underinformative,
        "informative_replicates": n_boot - underinformative,
        "informative_replicate_fraction": (n_boot - underinformative) / n_boot,
        "fewer_than_four_eligible_replicates": fewer_than_minimum,
        "missing_family_replicates": dict(sorted(missing_family_counts.items())),
        "eligible_k_distribution": {str(key): value for key, value in sorted(eligible_k_counts.items())},
        "selected_repeat_distribution": {
            family: {str(key): value for key, value in sorted(selection_counts[family].items())}
            for family in families
        },
        "sampled_block_distribution": dict(sorted(sampled_block_counts.items())),
        "family_macro_full_logit_auc_mae": _legacy_eligible_only_upper_bound(
            full_values, underinformative, n_boot
        ),
        "paired_full_minus_baseline": {
            BASELINE_LABELS[key]: _legacy_eligible_only_upper_bound(
                differences[key], underinformative, n_boot
            )
            for key in BASELINE_KEYS
        },
        "undefined_replicate_policy": (
            "a replicate with K<4 or a missing family is under-informative; "
            "for this secondary-only summary its statistic is conservatively +infinity"
        ),
    }


def leave_one_block_out_primary(selected_rows: list[dict[str, Any]],
                                families: list[str]) -> list[dict[str, Any]]:
    """Recompute equal-family primary macro estimates after omitting each block."""
    results = []
    for omitted in selected_rows:
        remaining = [row for row in selected_rows if row["pair_id"] != omitted["pair_id"]]
        macro = _family_macro(remaining, families)
        results.append({
            "omitted_pair_id": omitted["pair_id"],
            "omitted_family": omitted["family"],
            "remaining_selected_blocks": len(remaining),
            "family_macro": macro,
        })
    return results


def exact_paired_sign_test(selected_rows: list[dict[str, Any]], baseline_key: str) -> dict[str, Any]:
    """Exact two-sided binomial sign test for lower full-logit error."""
    if baseline_key not in BASELINE_KEYS:
        raise ValueError(f"unregistered sign-test baseline: {baseline_key}")
    better = sum(row["full_logit_auc_mae"] < row[baseline_key] for row in selected_rows)
    worse = sum(row["full_logit_auc_mae"] > row[baseline_key] for row in selected_rows)
    ties = len(selected_rows) - better - worse
    non_ties = better + worse
    smaller_tail = min(better, worse)
    two_sided = (
        min(1.0, 2.0 * sum(math.comb(non_ties, k) for k in range(smaller_tail + 1)) / (2 ** non_ties))
        if non_ties else 1.0
    )
    return {
        "comparison": f"full_logit_auc_mae_vs_{baseline_key}",
        "full_logit_lower_error": better,
        "full_logit_higher_error": worse,
        "ties": ties,
        "non_ties": non_ties,
        "two_sided_exact_p_value": two_sided,
    }


def eligibility_boundary_distances(selected_rows: list[dict[str, Any]], regime: dict[str, Any]) -> list[dict[str, Any]]:
    """Report unrounded signed distances to every frozen endpoint boundary."""
    a_low, a_high = regime["a_auc_inclusive"]
    b_low, b_high = regime["b_auc_inclusive"]
    gap = regime["minimum_a_minus_b"]
    result = []
    for row in selected_rows:
        endpoint = row["confirmatory_eligibility"]
        distances = {
            "a_auc_minus_lower": endpoint["parent_a_auc"] - a_low,
            "upper_a_auc_minus_a_auc": a_high - endpoint["parent_a_auc"],
            "b_auc_minus_lower": endpoint["parent_b_on_a_auc"] - b_low,
            "upper_b_auc_minus_b_auc": b_high - endpoint["parent_b_on_a_auc"],
            "a_minus_b_minus_minimum": endpoint["a_minus_b"] - gap,
        }
        result.append({
            "pair_id": row["pair_id"], "family": row["family"],
            "repeat": row["repeat"], "eligible": endpoint["eligible"],
            "signed_distances": distances,
            "minimum_signed_distance": min(distances.values()),
        })
    return result


def observed_non_saturation_support(selected_rows: list[dict[str, Any]],
                                   families: list[str], regime: dict[str, Any],
                                   blocks_per_family: int) -> dict[str, Any]:
    """Evaluate the endpoint regime as a reported support gate, not a filter."""
    per_family: dict[str, Any] = {}
    a_low, a_high = regime["a_auc_inclusive"]
    b_low, b_high = regime["b_auc_inclusive"]
    min_gap = regime["minimum_a_minus_b"]
    minimum = regime["minimum_selected_blocks_per_family"]
    for family in families:
        rows = [row for row in selected_rows if row["family"] == family]
        meeting = sum(
            a_low <= row["confirmatory_eligibility"]["parent_a_auc"] <= a_high and
            b_low <= row["confirmatory_eligibility"]["parent_b_on_a_auc"] <= b_high and
            row["confirmatory_eligibility"]["a_minus_b"] >= min_gap
            for row in rows
        )
        per_family[family] = {
            "selected_blocks": len(rows),
            "expected_selected_blocks": blocks_per_family,
            "meeting_endpoint_regime": meeting,
            "minimum_meeting_blocks": minimum,
            "passed": len(rows) == blocks_per_family and meeting >= minimum,
        }
    return {
        "definition": regime["definition"],
        "per_family": per_family,
        "passed": all(per_family[family]["passed"] for family in families),
    }


def classify_registered_outcome(selected_rows: list[dict[str, Any]],
                                families: list[str], family_macro: dict[str, Any],
                                bootstrap: dict[str, Any], gates: dict[str, Any],
                                support: dict[str, Any], blocks_per_family: int) -> dict[str, Any]:
    """Apply primary all-selected-block performance gates plus support gate."""
    k = len(selected_rows)
    represented = sorted({row["family"] for row in selected_rows})
    all_selected_gate = (
        k == gates["required_selected_blocks"] and
        len(represented) == gates["required_families"] == len(families) and
        all(sum(row["family"] == family for row in selected_rows) == blocks_per_family for family in families)
    )
    full = family_macro["full_logit_auc_mae"]
    macro_gate = full is not None and full < gates["macro_auc_mae_lt"]
    full_upper = bootstrap["family_macro_full_logit_auc_mae"]["one_sided_upper_95"]
    uncertainty_gate = (
        full_upper is not None and
        full_upper < gates["bootstrap_upper_macro_auc_mae_lt"]
    )

    point_comparisons = {
        BASELINE_LABELS[key]: (
            full is not None and family_macro[key] is not None and full < family_macro[key]
        )
        for key in BASELINE_KEYS
    }
    upper_comparisons = {
        label: (
            bootstrap["paired_full_minus_baseline"][label]["one_sided_upper_95"] is not None and
            bootstrap["paired_full_minus_baseline"][label]["one_sided_upper_95"] <
            gates["paired_bootstrap_upper_full_minus_each_baseline_lt"]
        )
        for label in BASELINE_LABELS.values()
    }
    baseline_gate = all(point_comparisons.values()) and all(upper_comparisons.values())

    joint_wins = sum(
        row["full_logit_auc_mae"] < row["scalar_endpoint_nll_auc_mae"] and
        row["full_logit_auc_mae"] < row["endpoint_auc_interpolation_mae"]
        for row in selected_rows
    )
    if gates["joint_block_wins_over_scalar_and_endpoint_auc"] != "at_least_8_of_12":
        raise RuntimeError("powered analysis has an unregistered joint-wins gate")
    required_joint_wins = 8
    block_win_gate = joint_wins >= required_joint_wins
    represented_family_means = [
        family_macro["per_family"][family]["full_logit_auc_mae"]
        for family in represented
    ]
    family_cap_gate = bool(represented_family_means) and all(
        value is not None and value <= gates["maximum_family_mean_auc_mae"]
        for value in represented_family_means
    )

    numerical_gates = (
        macro_gate, uncertainty_gate, baseline_gate, block_win_gate, family_cap_gate
    )
    if not support["passed"]:
        outcome = "underinformative"
    elif all_selected_gate and all(numerical_gates):
        outcome = "success"
    else:
        outcome = "falsified"
    return {
        "outcome": outcome,
        "success": outcome == "success",
        "falsified": outcome == "falsified",
        "underinformative": outcome == "underinformative",
        "all_selected_blocks_k": k,
        "represented_families": represented,
        "gates": {
            "1_all_selected_blocks_and_all_families": {
                "passed": all_selected_gate,
                "required_selected_blocks": gates["required_selected_blocks"],
                "required_families": gates["required_families"],
            },
            "2_family_macro_full_mae_below_0_05": {
                "passed": macro_gate,
                "value": full,
                "strict_threshold": gates["macro_auc_mae_lt"],
            },
            "3_bootstrap_upper_full_mae_below_0_05": {
                "passed": uncertainty_gate,
                "upper_95": full_upper,
                "strict_threshold": gates["bootstrap_upper_macro_auc_mae_lt"],
            },
            "4_full_below_all_three_baselines_with_negative_upper_differences": {
                "passed": baseline_gate,
                "point_comparisons": point_comparisons,
                "bootstrap_upper_comparisons": upper_comparisons,
            },
            "5_joint_block_wins_over_scalar_and_endpoint_auc": {
                "passed": block_win_gate,
                "joint_wins": joint_wins,
                "required_ceil_2k_over_3": required_joint_wins,
            },
            "6_no_represented_family_mean_exceeds_0_08": {
                "passed": family_cap_gate,
                "inclusive_maximum": gates["maximum_family_mean_auc_mae"],
            },
            "7_observed_confirmatory_non_saturation_support": support,
        },
    }


def _load_registered_panel(root: Path, panel: Path) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], dict[str, Any],
        dict[str, str], dict[str, Any]]:
    """Verify seals and load every immutable Stage-S/B/C cell."""
    preliminary = load_json(root / "stage_a_lock.json")
    preliminary_cells = preliminary.get("level_cells", [])
    counts = panel_cardinalities(read_spec(panel))
    if len(preliminary_cells) != counts["cell_count"]:
        raise RuntimeError("registered analysis requires every spec-derived Stage-A cell")
    index, stage_b, _ = verify_stage_b(root, panel, preliminary_cells[0]["cell_id"])
    stage_b_path = root / "stage_b" / "stage_b_lock.json"
    stage_b_sha256 = sha256_file(stage_b_path)
    stage_s_path = root / "stage_s" / "stage_s_lock.json"
    stage_s = load_json(stage_s_path)
    verify_hash(stage_s["scores_path"], stage_s["scores_sha256"], "Stage-S score deposit")
    stage_s_scores = load_json(stage_s["scores_path"])
    predictions_path = Path(stage_b["predictions_path"])
    verify_hash(predictions_path, stage_b["predictions_sha256"], "Stage-B prediction deposit")
    forecasts = load_json(predictions_path)["cell_forecasts"]

    spec = read_spec(panel)
    weights = spec["forecast"]["weights_on_b"]
    screen_n = spec["panel"]["screening_per_role"]
    confirm_n = spec["panel"]["confirmatory_per_role"]
    expected_ids = {cell["cell_id"] for cell in index["level_cells"]}
    marker_dir = root / "actual" / "started"
    expected_marker_names = {f"{cell_id}.started.json" for cell_id in expected_ids}
    observed_marker_names = ({item.name for item in marker_dir.iterdir()}
                             if marker_dir.is_dir() else set())
    if observed_marker_names != expected_marker_names:
        raise RuntimeError("Stage-C started markers do not cover exactly every planned cell")
    cells, actual_hashes = [], {}
    for frozen_cell in index["level_cells"]:
        cell_id = frozen_cell["cell_id"]
        file_info = stage_b["cell_files"][cell_id]
        verify_hash(file_info["path"], file_info["sha256"], f"Stage-B forecast {cell_id}")
        if load_json(file_info["path"]) != forecasts[cell_id]:
            raise RuntimeError(f"per-cell/global Stage-B forecast mismatch for {cell_id}")
        actual_path = root / "actual" / f"{cell_id}.actual.json"
        if not actual_path.is_file():
            raise FileNotFoundError(f"missing one planned Stage-C cell: {actual_path}")
        actual = load_json(actual_path)
        if (actual.get("stage_a_lock_sha256") != sha256_file(root / "stage_a_lock.json") or
                actual.get("stage_s_lock_sha256") != sha256_file(stage_s_path) or
                actual.get("stage_b_lock_sha256") != stage_b_sha256):
            raise RuntimeError(f"Stage-C cell has wrong firewall provenance: {actual_path}")
        if actual.get("manifest_sha256") != forecasts[cell_id].get("manifest_sha256"):
            raise RuntimeError(f"Stage-C manifest changed after forecast: {actual_path}")
        if actual.get("parent_checkpoint_sha256") != forecasts[cell_id].get("parent_checkpoint_sha256"):
            raise RuntimeError(f"Stage-C parent hashes differ from forecast: {actual_path}")
        verify_stage_c_start_marker(stage_c_marker_path(root, cell_id), frozen_cell, actual)
        cells.append(_load_cell(
            frozen_cell, stage_s_scores["all_cells"][cell_id], forecasts[cell_id],
            actual, screen_n, confirm_n, weights
        ))
        actual_hashes[cell_id] = sha256_file(actual_path)
    if {cell["cell_id"] for cell in cells} != expected_ids:
        raise AssertionError("report-all cell accounting failure")

    blocks = []
    for pair in index["pairs"]:
        by_repeat = {
            cell["repeat"]: cell for cell in cells if cell["pair_id"] == pair["pair_id"]
        }
        if set(by_repeat) != set(spec["panel"]["exposure_repeats"]):
            raise RuntimeError(f"block lacks every registered exposure level: {pair['pair_id']}")
        first = by_repeat[spec["panel"]["exposure_repeats"][0]]
        for cell in by_repeat.values():
            if cell["screen_ids"] != first["screen_ids"]:
                raise RuntimeError(f"screen IDs are not joint across exposures for {pair['pair_id']}")
            if cell["confirm_ids"] != first["confirm_ids"]:
                raise RuntimeError(f"confirm IDs are not joint across exposures for {pair['pair_id']}")
        blocks.append({
            "pair_id": pair["pair_id"],
            "family": pair["family"],
            "cells": by_repeat,
        })
    return cells, blocks, stage_s_scores["selected"], actual_hashes, stage_b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    out = root / "analysis" / "registered_analysis.json"
    require_new(out)

    spec = read_spec(panel)
    counts = panel_cardinalities(spec)
    gates = spec["forecast"]["primary_success"]
    if gates.get("bootstrap_replicates") != 20000 or gates.get("bootstrap_seed") != 20260726:
        raise RuntimeError("panel specification differs from the frozen 20,000/20260726 analysis")
    if (gates.get("full_point_mae_below_all_baselines") is not True or
            gates.get("paired_bootstrap_upper_full_minus_each_baseline_lt") != 0.0 or
            gates.get("joint_block_wins_over_scalar_and_endpoint_auc") != "at_least_8_of_12" or
            gates.get("required_selected_blocks") != counts["pair_count"] or
            gates.get("bootstrap_resampling") !=
            "resample four blocks per fixed family with replacement; rerun Stage-S selection using joint screening-ID resampling; jointly resample confirmatory member/holdout IDs; include every selected block regardless of endpoint regime" or
            gates.get("bootstrap_quantile_method") != "higher" or
            gates.get("bootstrap_bound_policy") !=
            "all 20000 replicates are defined because every sampled selected block contributes to the primary family macro; no eligibility filtering or positive-infinity substitution"):
        raise RuntimeError("panel specification differs from the frozen baseline/bootstrap gates")
    families = list(dict.fromkeys(
        pair["family"] for pair in spec["panel"]["families"]
    ))
    if len(families) != 3 or gates.get("required_families") != 3:
        raise RuntimeError("registered analysis requires the three fixed named families")
    blocks_per_family = set(counts["blocks_by_family"].values())
    if blocks_per_family != {4}:
        raise RuntimeError("registered analysis requires four frozen blocks per fixed family")
    repeats = spec["panel"]["exposure_repeats"]

    cells, blocks, deposited_selection, actual_hashes, stage_b = _load_registered_panel(
        root, panel
    )
    selected = _observed_selection(blocks, repeats, deposited_selection)
    all_rows = []
    for cell in cells:
        primary = primary_cell_metrics(cell, include_curves=True)
        eligibility = primary["confirmatory_eligibility"]
        deposited_eligibility = cell["forecast_eligibility"]
        _close(deposited_eligibility["parent_a_auc"], eligibility["parent_a_auc"],
               f"{cell['cell_id']} confirm parent-A AUC")
        _close(deposited_eligibility["parent_b_on_a_auc"], eligibility["parent_b_on_a_auc"],
               f"{cell['cell_id']} confirm parent-B-on-A AUC")
        if bool(deposited_eligibility["eligible"]) != eligibility["eligible"]:
            raise RuntimeError(f"deposited confirmatory eligibility mismatch for {cell['cell_id']}")
        chosen = selected[cell["pair_id"]]
        all_rows.append({
            "cell_id": cell["cell_id"],
            "pair_id": cell["pair_id"],
            "family": cell["family"],
            "repeat": cell["repeat"],
            "selected_by_stage_s": cell["cell_id"] == chosen["cell_id"],
            "selected_repeat_for_block": chosen["repeat"],
            "selected_screen_admissible": chosen["screen_admissible"],
            **primary,
            **reverse_b_cell_metrics(cell),
            **secondary_cell_metrics(cell, primary),
        })

    selected_rows = [row for row in all_rows if row["selected_by_stage_s"]]
    if len(selected_rows) != counts["pair_count"]:
        raise AssertionError("Stage-S must select exactly one exposure for each frozen block")
    conditional_eligible_rows = [
        row for row in selected_rows if row["confirmatory_eligibility"]["eligible"]
    ]
    family_macro = _family_macro(selected_rows, families)
    support = observed_non_saturation_support(
        selected_rows, families, spec["forecast"]["confirmatory_non_saturation_support"], 4
    )
    bootstrap = nested_selection_bootstrap(
        blocks, families, repeats, gates["bootstrap_replicates"], gates["bootstrap_seed"],
        gates["bootstrap_quantile_method"]
    )
    legacy_eligible_only_bootstrap = nested_eligible_only_secondary_bootstrap(
        blocks, families, repeats, n_boot=10000, seed=20260725, minimum_eligible=4
    )
    decision = classify_registered_outcome(
        selected_rows, families, family_macro, bootstrap, gates, support, 4
    )
    observed_repeat_distribution = Counter(
        row["repeat"] for row in selected_rows
    )

    result = {
        "schema_version": 2,
        "stage": "registered-selection-aware-analysis",
        "study_id": spec["study_id"],
        "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"),
        "stage_s_lock_sha256": sha256_file(root / "stage_s" / "stage_s_lock.json"),
        "stage_b_lock_sha256": sha256_file(root / "stage_b" / "stage_b_lock.json"),
        "stage_b_predictions_sha256": stage_b["predictions_sha256"],
        "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "actual_files_sha256": dict(sorted(actual_hashes.items())),
        "report_all": {
            "planned_exposure_cells": counts["cell_count"],
            "reported_exposure_cells": len(all_rows),
            "planned_weights_per_cell": counts["weight_count"],
            "planned_actual_merges": counts["actual_merge_count"],
            "reported_actual_merges": len(all_rows) * len(spec["forecast"]["weights_on_b"]),
            "all_selected_and_nonselected_cells_included": len(all_rows) == counts["cell_count"],
        },
        "stage_s_selected": selected,
        "observed_selected_repeat_distribution": {
            str(key): value for key, value in sorted(observed_repeat_distribution.items())
        },
        "all_candidate_outcomes": all_rows,
        "primary_all_stage_s_selected_outcomes": selected_rows,
        "conditional_eligible_secondary": {
            "analysis_role": "secondary_non_rescuing_eligible_only_legacy_repeat",
            "may_not_rescue_or_replace_primary": True,
            "definition": "eligible selected subset is descriptive only; it never filters primary metrics or bootstrap replicates",
            "outcomes": conditional_eligible_rows,
            "count": len(conditional_eligible_rows),
            "family_macro": _family_macro(conditional_eligible_rows, families),
            "legacy_nested_bootstrap": legacy_eligible_only_bootstrap,
        },
        "family_macro": family_macro,
        "leave_one_block_out_primary": leave_one_block_out_primary(selected_rows, families),
        "exact_paired_sign_tests": {
            BASELINE_LABELS[key]: exact_paired_sign_test(selected_rows, key)
            for key in ("scalar_endpoint_nll_auc_mae", "endpoint_auc_interpolation_mae")
        },
        "eligibility_boundary_distances": eligibility_boundary_distances(
            selected_rows, spec["forecast"]["confirmatory_non_saturation_support"]
        ),
        "reverse_b_forecast_error_secondary": reverse_b_secondary_summary(selected_rows, families),
        "observed_confirmatory_non_saturation_support": support,
        "bootstrap": bootstrap,
        "registered_decision": decision,
        "decision_rule": gates,
        "primary_claim_scope": (
            "conditional on the frozen Stage-S endpoint-only screening design; "
            "unselected cells are secondary and cannot rescue the claim"
        ),
    }
    write_json_atomic(out, result, mode=0o444)
    print(
        f"REGISTERED_ANALYSIS {out} outcome={decision['outcome']} "
        f"selected={len(selected_rows)} reported_merges={counts['actual_merge_count']}"
    )


if __name__ == "__main__":
    main()
