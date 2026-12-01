"""Deterministically recompute the sanitized MUSE-News uncertainty trace.

The input contains only numeric per-example ROUGE-L and Min-40% values.  It
does not contain prompts, completions, source text, or record identifiers.

Usage:
    python recompute_muse_uncertainty.py [INPUT_JSON] [OUTPUT_JSON]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "headline_trace_data" / "muse_uncertainty_numeric_arrays.json"
DEFAULT_OUTPUT = HERE / "headline_trace_data" / "muse_uncertainty_trace.json"
TAGS = ("target", "merge", "retrain")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 0


def attacker_optimal_auc(forget: np.ndarray, holdout: np.ndarray) -> float:
    """AUC for Min-40%, choosing the attacker-favorable score orientation."""
    raw_auc = (
        np.greater.outer(forget, holdout).mean()
        + 0.5 * np.equal.outer(forget, holdout).mean()
    )
    return float(max(raw_auc, 1.0 - raw_auc))


def percentile_interval(samples: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(samples, (0.025, 0.975))]


def numeric_arrays(payload: dict[str, object]) -> dict[str, dict[str, np.ndarray]]:
    arrays = payload["arrays"]
    assert isinstance(arrays, dict)
    result: dict[str, dict[str, np.ndarray]] = {}
    for tag in TAGS:
        values = arrays[tag]
        assert isinstance(values, dict)
        result[tag] = {
            key: np.asarray(values[key], dtype=float)
            for key in (
                "verbmem_rougeL",
                "privleak_min40_forget",
                "privleak_min40_holdout",
            )
        }
        if any(len(vector) != 100 for vector in result[tag].values()):
            raise ValueError(f"{tag} must have exactly 100 values for every metric vector")
    return result


def recompute(payload: dict[str, object], input_sha256: str) -> dict[str, object]:
    arrays = numeric_arrays(payload)

    # This single legacy RandomState stream is intentionally retained so every
    # individual-AUC interval is bit-for-bit reproducible from the release.
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    individual_auc: dict[str, dict[str, object]] = {}
    for tag in TAGS:
        forget = arrays[tag]["privleak_min40_forget"]
        holdout = arrays[tag]["privleak_min40_holdout"]
        draws = np.empty(BOOTSTRAP_REPLICATES)
        for draw in range(BOOTSTRAP_REPLICATES):
            draws[draw] = attacker_optimal_auc(
                forget[rng.randint(len(forget), size=len(forget))],
                holdout[rng.randint(len(holdout), size=len(holdout))],
            )
        individual_auc[tag] = {
            "point_estimate": attacker_optimal_auc(forget, holdout),
            "percentile_ci_95": percentile_interval(draws),
        }

    # Target and merge score rows are aligned.  Use the same resampled forget
    # and holdout indices across both models for the paired AUC difference.
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    paired_auc_difference = np.empty(BOOTSTRAP_REPLICATES)
    for draw in range(BOOTSTRAP_REPLICATES):
        forget_index = rng.randint(100, size=100)
        holdout_index = rng.randint(100, size=100)
        paired_auc_difference[draw] = (
            attacker_optimal_auc(
                arrays["merge"]["privleak_min40_forget"][forget_index],
                arrays["merge"]["privleak_min40_holdout"][holdout_index],
            )
            - attacker_optimal_auc(
                arrays["target"]["privleak_min40_forget"][forget_index],
                arrays["target"]["privleak_min40_holdout"][holdout_index],
            )
        )

    # The published wide merge--retrain VerbMem gap interval is reproduced by
    # independently resampling the two 100-example ROUGE-L arrays.
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    merge = arrays["merge"]["verbmem_rougeL"]
    retrain = arrays["retrain"]["verbmem_rougeL"]
    verbmem_gap = np.empty(BOOTSTRAP_REPLICATES)
    for draw in range(BOOTSTRAP_REPLICATES):
        verbmem_gap[draw] = (
            merge[rng.randint(100, size=100)].mean()
            - retrain[rng.randint(100, size=100)].mean()
        )

    return {
        "schema_version": 1,
        "input_numeric_arrays_sha256": input_sha256,
        "source_raw_sha256": payload["source_sha256"],
        "resampling": {
            "replicates": BOOTSTRAP_REPLICATES,
            "rng": "numpy.random.RandomState",
            "seed": BOOTSTRAP_SEED,
            "interval": "two-sided percentile 95% interval (2.5th and 97.5th percentiles)",
            "individual_auc": "independently resample forget and holdout score arrays within each checkpoint",
            "merge_minus_target_auc": "resample aligned forget and holdout row indices once per draw and apply them to both checkpoints",
            "merge_minus_retrain_verbmem": "independently resample merge and retrain ROUGE-L arrays",
        },
        "individual_attacker_optimal_auc": individual_auc,
        "merge_minus_target_attacker_optimal_auc": {
            "point_estimate": float(
                individual_auc["merge"]["point_estimate"]
                - individual_auc["target"]["point_estimate"]
            ),
            "percentile_ci_95": percentile_interval(paired_auc_difference),
        },
        "merge_minus_retrain_verbmem_percentage_points": {
            "point_estimate": float((merge.mean() - retrain.mean()) * 100.0),
            "percentile_ci_95": [value * 100.0 for value in percentile_interval(verbmem_gap)],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    input_bytes = args.input.read_bytes()
    payload = json.loads(input_bytes)
    result = recompute(payload, hashlib.sha256(input_bytes).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
