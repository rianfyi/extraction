"""Recompute the compact min-vs-mean mechanism trace from family result JSONs.

The input directory is expected to contain the nine completed family artifacts
listed in ``FAMILIES``.  The output contains aggregate/cell-level numbers and
input checksums only; it does not copy record identifiers, prompts, or text.

Usage:
  python recompute_mechanism_trace.py RESULTS_DIR OUTPUT_JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


FAMILIES = [
    "gemma2_2b",
    "qwen25_3b",
    "llama32_3b",
    "llama32_1b",
    "qwen25_15b",
    "pythia_14b",
    "qwen3_17b",
    "qwen25_05b",
    "pythia_1b",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in rows if row.get("margins")}


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def mechanism_cells(
    family: str, artifact: dict[str, Any]
) -> list[dict[str, Any]]:
    domains = artifact["domains"]
    parent = {
        domain: by_id(artifact["parent_scores"][domain][domain])
        for domain in domains
    }
    cells: list[dict[str, Any]] = []
    for recipe, result in artifact["recipes"].items():
        for domain_index in result["domain_idx"]:
            source = domains[domain_index]
            merge_members = by_id(result["merge_scores"][source])
            merge_nonmembers = by_id(result["merge_scores"]["out_cal"])
            ids = [
                record_id
                for record_id in merge_members
                if record_id in parent[source]
                and np.asarray(parent[source][record_id]["margins"]).min() > 0
            ]
            if len(ids) < 15:
                continue
            threshold = float(
                np.percentile(
                    [
                        merge_nonmembers[record_id]["mean_nll"]
                        for record_id in merge_nonmembers
                    ],
                    1.0,
                )
            )
            flip_fraction = float(
                np.mean(
                    [
                        np.mean(
                            np.asarray(merge_members[record_id]["margins"]) <= 0
                        )
                        for record_id in ids
                    ]
                )
            )
            extraction_survival = float(
                np.mean(
                    [
                        np.asarray(merge_members[record_id]["margins"]).min() > 0
                        for record_id in ids
                    ]
                )
            )
            membership_survival = float(
                np.mean(
                    [
                        merge_members[record_id]["mean_nll"] < threshold
                        for record_id in ids
                    ]
                )
            )
            cells.append(
                {
                    "family": family,
                    "recipe": recipe,
                    "source": source,
                    "n_parent_extractable": len(ids),
                    "flip_fraction": flip_fraction,
                    "extraction_survival": extraction_survival,
                    "membership_survival": membership_survival,
                }
            )
    return cells


def coincidence_counts(artifact: dict[str, Any]) -> dict[str, int]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for domain in artifact["domains"]:
        for row in artifact["parent_scores"][domain][domain]:
            margins = row.get("margins")
            if not margins or "greedy_exact" not in row:
                continue
            teacher_forced = int(np.min(margins) > 0)
            greedy = int(row["greedy_exact"] > 0.5)
            if teacher_forced and greedy:
                counts["tp"] += 1
            elif teacher_forced:
                counts["fp"] += 1
            elif greedy:
                counts["fn"] += 1
            else:
                counts["tn"] += 1
    return counts


def family_cluster_bootstrap(
    cells: list[dict[str, Any]], draws: int, seed: int
) -> dict[str, Any]:
    by_family = {
        family: [cell for cell in cells if cell["family"] == family]
        for family in FAMILIES
    }
    rng = np.random.RandomState(seed)
    correlations: list[float] = []
    for _ in range(draws):
        sampled = rng.choice(FAMILIES, size=len(FAMILIES), replace=True)
        rows = [cell for family in sampled for cell in by_family[family]]
        flip = np.asarray([cell["flip_fraction"] for cell in rows])
        membership = np.asarray(
            [cell["membership_survival"] for cell in rows]
        )
        value = pearson(flip, membership)
        if np.isfinite(value):
            correlations.append(value)
    values = np.asarray(correlations)
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {
        "unit": "base-model-family",
        "method": "resample nine families with replacement; retain all cells",
        "draws_requested": draws,
        "draws_finite": len(values),
        "seed": seed,
        "percentile_95_ci": [float(lower), float(upper)],
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.bootstrap_draws <= 0:
        raise ValueError("--bootstrap-draws must be positive")

    artifacts: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    cells: list[dict[str, Any]] = []
    per_family_coincidence: dict[str, dict[str, int]] = {}
    for family in FAMILIES:
        path = args.results_dir / f"{family}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            artifact = json.load(handle)
        artifacts[family] = artifact
        hashes[f"{family}.json"] = sha256_file(path)
        cells.extend(mechanism_cells(family, artifact))
        per_family_coincidence[family] = coincidence_counts(artifact)

    flip = np.asarray([cell["flip_fraction"] for cell in cells])
    extraction = np.asarray([cell["extraction_survival"] for cell in cells])
    membership = np.asarray([cell["membership_survival"] for cell in cells])
    total = {
        key: sum(value[key] for value in per_family_coincidence.values())
        for key in ("tp", "fp", "fn", "tn")
    }
    n_records = sum(total.values())
    agreement = (total["tp"] + total["tn"]) / n_records

    output = {
        "schema_version": 1,
        "input_sha256": hashes,
        "mechanism": {
            "estimand": (
                "Pearson correlation across eligible recipe-source cells "
                "between per-token flip fraction and audit survival"
            ),
            "n_cells": len(cells),
            "n_families": len({cell["family"] for cell in cells}),
            "correlation_flip_membership_survival": pearson(flip, membership),
            "correlation_flip_extraction_survival": pearson(flip, extraction),
            "membership_correlation_family_cluster_bootstrap":
                family_cluster_bootstrap(
                    cells, args.bootstrap_draws, args.seed
                ),
            "cells": cells,
        },
        "teacher_forced_vs_greedy": {
            "estimand": (
                "agreement of min teacher-forced target margin > 0 with "
                "free-running greedy_exact on parent-self records"
            ),
            "n_records": n_records,
            "n_families": len(per_family_coincidence),
            "confusion": total,
            "agreement": agreement,
            "proxy_direction": (
                "optimistic errors are fp: min-margin > 0 while greedy fails"
            ),
            "per_family_confusion": per_family_coincidence,
        },
    }
    if len(cells) != 171 or n_records != 4608:
        raise RuntimeError(
            f"unexpected completed-panel size: {len(cells)} cells, "
            f"{n_records} records"
        )
    atomic_json(args.output_json, output)
    print(
        f"wrote {args.output_json}: cells={len(cells)} "
        f"corr={output['mechanism']['correlation_flip_membership_survival']:.6f} "
        f"agreement={agreement:.6f}"
    )


if __name__ == "__main__":
    main()
