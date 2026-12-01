"""Globally seal every immutable Stage-B endpoint-only forecast."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from common import (load_json, panel_cardinalities, read_spec, require_new,
                    sha256_file, sha256_tree, verify_hash, write_json_atomic)
from forecast_stage_b import (STAGE_B_CODE_FILES, confirmatory_records, stage_b_code_hashes,
                              verify_stage_s)
from verify_stage_a import verify_stage_a


SETS = ("A", "B", "holdout")


def _require_finite(values: Any, label: str) -> None:
    """Reject non-finite deposits before the irreversible Stage-B seal."""
    try:
        flattened = list(values)
    except TypeError as exc:
        raise RuntimeError(f"{label} is not an array") from exc
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               for value in flattened):
        raise RuntimeError(f"{label} contains non-finite or non-numeric values")


def _expected_vocab_size(parent: Path, label: str) -> int:
    try:
        value = json.loads((parent / "config.json").read_text(encoding="utf-8")).get("vocab_size")
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read {label} tokenizer/model vocabulary size") from exc
    if not isinstance(value, int) or value < 2:
        raise RuntimeError(f"{label} checkpoint config lacks a valid vocab_size")
    return value


def _require_endpoint_logit_payloads(endpoint_dir: Path, expected_records: list[dict[str, Any]],
                                     parent_a: Path, parent_b: Path) -> None:
    """Stream-validate every Stage-B endpoint-logit payload before sealing.

    Tree hashes establish immutability; this validator establishes that the
    hashed tree actually contains the complete registered full-vocabulary,
    teacher-forced continuation payload rather than arbitrary bytes.
    """
    files = sorted(endpoint_dir.rglob("*.pt"))
    all_files = sorted(path for path in endpoint_dir.rglob("*") if path.is_file())
    if not files or files != all_files:
        raise RuntimeError("endpoint-logit directory must contain only .pt payload chunks")
    expected_names = [f"chunk_{number:04d}.pt" for number in range(len(files))]
    if [path.name for path in files] != expected_names or any(path.parent != endpoint_dir for path in files):
        raise RuntimeError("endpoint-logit chunks are not the contiguous registered chunk sequence")
    vocab_a = _expected_vocab_size(parent_a, "parent A")
    vocab_b = _expected_vocab_size(parent_b, "parent B")
    if vocab_a != vocab_b:
        raise RuntimeError("endpoint parents use incompatible configured vocabularies")
    observed_gids: list[str] = []
    observed_sets: list[str] = []
    observed_partitions: list[str] = []
    required = {
        "schema_version", "logit_scope", "gids", "sets", "partitions",
        "continuation_target_ids", "continuation_mask", "parent_a_logits", "parent_b_logits",
    }
    for path in files:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # torch reports several exception classes by release.
            raise RuntimeError(f"cannot load endpoint-logit payload: {path}") from exc
        if not isinstance(payload, dict) or set(payload) != required:
            raise RuntimeError(f"endpoint-logit payload has the wrong schema: {path}")
        if (payload["schema_version"] != 2 or
                payload["logit_scope"] != "teacher_forced_full_vocabulary_first_64_continuation_tokens"):
            raise RuntimeError(f"endpoint-logit payload has unregistered scope: {path}")
        gids, sets, partitions = payload["gids"], payload["sets"], payload["partitions"]
        if (not isinstance(gids, list) or not isinstance(sets, list) or not isinstance(partitions, list) or
                not gids or len(gids) != len(sets) == len(partitions) or
                any(not isinstance(gid, str) or not gid for gid in gids) or
                any(set_name not in SETS for set_name in sets) or any(partition != "confirm" for partition in partitions)):
            raise RuntimeError(f"endpoint-logit payload has invalid record metadata: {path}")
        a_logits, b_logits = payload["parent_a_logits"], payload["parent_b_logits"]
        targets, mask = payload["continuation_target_ids"], payload["continuation_mask"]
        if (not all(isinstance(value, torch.Tensor) for value in (a_logits, b_logits, targets, mask)) or
                a_logits.ndim != 3 or b_logits.shape != a_logits.shape or
                targets.ndim != 2 or mask.ndim != 2 or
                targets.shape != mask.shape or targets.shape != a_logits.shape[:2] or
                a_logits.shape[0] != len(gids) or not 1 <= a_logits.shape[1] <= 64 or
                a_logits.shape[2] != vocab_a or
                not a_logits.is_floating_point() or not b_logits.is_floating_point() or
                targets.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64) or
                mask.dtype is not torch.bool or
                not torch.isfinite(a_logits).all().item() or not torch.isfinite(b_logits).all().item()):
            raise RuntimeError(f"endpoint-logit payload tensor shape/content invalid: {path}")
        lengths = mask.sum(dim=1)
        if not bool(torch.all((lengths >= 1) & (lengths <= 64)).item()):
            raise RuntimeError(f"endpoint-logit payload has invalid continuation positions: {path}")
        for row, length in enumerate(lengths.tolist()):
            if not bool(mask[row, :length].all().item()) or bool(mask[row, length:].any().item()):
                raise RuntimeError(f"endpoint-logit payload mask is not a continuation prefix: {path}")
        if (torch.any(targets[mask] < 0).item() or torch.any(targets[mask] >= vocab_a).item() or
                torch.any(targets[~mask] != 0).item()):
            raise RuntimeError(f"endpoint-logit payload continuation targets invalid: {path}")
        observed_gids.extend(gids)
        observed_sets.extend(sets)
        observed_partitions.extend(partitions)
    expected = [(row["gid"], row["set"], row.get("partition")) for row in expected_records]
    observed = list(zip(observed_gids, observed_sets, observed_partitions))
    if observed != expected or len(set(observed_gids)) != len(observed_gids):
        raise RuntimeError("endpoint-logit payloads do not exactly cover registered confirmatory IDs")


def _require_confirmatory_record_artifacts(forecast: dict[str, Any], expected_weights: list[float], per_role: int,
                                          expected_ids: dict[str, list[str]]) -> None:
    scores = forecast.get("record_scores", {})
    counts = forecast.get("confirmatory_counts", {})
    if set(scores) != set(SETS) or counts != {name: per_role for name in SETS}:
        raise RuntimeError(f"forecast lacks the exact registered {per_role}-per-role confirmatory artifacts")
    for set_name in SETS:
        item = scores[set_name]
        if item.get("ids") != expected_ids[set_name]:
            raise RuntimeError(f"forecast has invalid {set_name} record IDs")
        if len(item.get("scalar_nll_a", [])) != per_role or len(item.get("scalar_nll_b", [])) != per_role:
            raise RuntimeError(f"forecast has incomplete {set_name} endpoint NLLs")
        _require_finite(item["scalar_nll_a"], f"forecast {set_name} scalar_nll_a")
        _require_finite(item["scalar_nll_b"], f"forecast {set_name} scalar_nll_b")
        if set(item.get("full_logit_nll", {})) != {str(w) for w in expected_weights}:
            raise RuntimeError(f"forecast has wrong {set_name} full-logit weight grid")
        if set(item.get("tf_all_margin_positive", {})) != {str(w) for w in expected_weights}:
            raise RuntimeError(f"forecast has wrong {set_name} extraction weight grid")
        for weight in expected_weights:
            key = str(weight)
            if len(item["full_logit_nll"][key]) != per_role or len(item["tf_all_margin_positive"][key]) != per_role:
                raise RuntimeError(f"forecast has incomplete {set_name} per-record artifact at w={weight}")
            _require_finite(item["full_logit_nll"][key], f"forecast {set_name} full_logit_nll/{weight}")
            _require_finite(item["tf_all_margin_positive"][key], f"forecast {set_name} tf_all_margin_positive/{weight}")


def _require_forecast(forecast: dict[str, Any], cell: dict[str, Any], root: Path, panel: Path,
                      stage_a_sha256: str, stage_s_sha256: str, stage_s_scores_sha256: str,
                      stage_s_parent_hashes: dict[str, str], expected_weights: list[float], per_role: int,
                      code_hashes: dict[str, str]) -> None:
    if forecast.get("stage") != "B-confirmatory-endpoint-forecast" or forecast.get("schema_version") != 2:
        raise RuntimeError(f"wrong Stage-B forecast schema for {cell['cell_id']}")
    for key in ("cell_id", "pair_id", "family", "repeat"):
        if forecast.get(key) != cell[key]:
            raise RuntimeError(f"forecast {key} does not match immutable cell {cell['cell_id']}")
    if (forecast.get("stage_a_lock_sha256") != stage_a_sha256 or
            forecast.get("stage_s_lock_sha256") != stage_s_sha256 or
            forecast.get("stage_s_scores_sha256") != stage_s_scores_sha256):
        raise RuntimeError(f"forecast has wrong Stage-A/Stage-S provenance: {cell['cell_id']}")
    if forecast.get("panel_spec_sha256") != sha256_file(panel / "panel_spec.json"):
        raise RuntimeError(f"forecast has wrong panel specification: {cell['cell_id']}")
    if forecast.get("code_hashes") != code_hashes:
        raise RuntimeError(f"forecast code changed after its Stage-B prediction: {cell['cell_id']}")
    if forecast.get("manifest") != str(cell["manifest"]) or forecast.get("manifest_sha256") != sha256_file(cell["manifest"]):
        raise RuntimeError(f"forecast manifest changed: {cell['cell_id']}")
    parent_hashes = {"A": sha256_tree(cell["parent_A"]), "B": sha256_tree(cell["parent_B"])}
    if forecast.get("parent_checkpoint_sha256") != parent_hashes:
        raise RuntimeError(f"forecast parent checkpoint changed: {cell['cell_id']}")
    if stage_s_parent_hashes != parent_hashes:
        raise RuntimeError(f"sealed Stage-S endpoints differ from Stage-B parents: {cell['cell_id']}")
    if forecast.get("tokenizer_checkpoint") != str(cell["parent_A"]):
        raise RuntimeError(f"forecast tokenizer checkpoint changed: {cell['cell_id']}")
    if forecast.get("weights_on_b") != expected_weights or forecast.get("baselines") != ["scalar_endpoint_nll", "endpoint_auc_interpolation", "fixed_ceiling_1"]:
        raise RuntimeError(f"forecast grid or registered baselines wrong: {cell['cell_id']}")
    if forecast.get("endpoint_logit_scope") != "teacher_forced_full_vocabulary_first_64_continuation_tokens":
        raise RuntimeError(f"forecast did not deposit the registered endpoint logits: {cell['cell_id']}")
    endpoint_dir = Path(forecast.get("endpoint_logit_dir", ""))
    if not endpoint_dir.is_dir() or sha256_tree(endpoint_dir) != forecast.get("endpoint_logit_sha256"):
        raise RuntimeError(f"endpoint-logit artifact hash mismatch: {cell['cell_id']}")
    if set(forecast.get("curves", {})) != {"A", "B"} or any(len(forecast["curves"][side]) != len(expected_weights) for side in ("A", "B")):
        raise RuntimeError(f"forecast curve grid incomplete: {cell['cell_id']}")
    for side in ("A", "B"):
        for row, weight in zip(forecast["curves"][side], expected_weights):
            required = {"forecast_auc", "forecast_tpr_1pct", "scalar_endpoint_nll_auc",
                        "endpoint_auc_interpolation", "fixed_ceiling_auc",
                        "forecast_tf_all_margin_positive", "n_member", "n_holdout"}
            if row.get("weight_on_b") != weight or not required.issubset(row) or row["fixed_ceiling_auc"] != 1.0 or row["n_member"] != per_role or row["n_holdout"] != per_role:
                raise RuntimeError(f"forecast has an invalid registered curve row: {cell['cell_id']}/{side}/w={weight}")
            _require_finite(
                [row[key] for key in required if key not in {"n_member", "n_holdout"}],
                f"forecast curve {cell['cell_id']}/{side}/w={weight}",
            )
    eligibility = forecast.get("eligibility", {})
    _require_finite(
        [eligibility.get(key) for key in ("parent_a_auc", "parent_b_on_a_auc", "a_minus_b")],
        f"forecast eligibility {cell['cell_id']}",
    )
    expected_records = confirmatory_records(load_json(cell["manifest"]), per_role)
    expected_ids = {set_name: [row["gid"] for row in expected_records if row["set"] == set_name] for set_name in SETS}
    _require_endpoint_logit_payloads(endpoint_dir, expected_records, Path(cell["parent_A"]), Path(cell["parent_B"]))
    _require_confirmatory_record_artifacts(forecast, expected_weights, per_role, expected_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    _, index = verify_stage_a(root, panel)
    stage_a_sha256 = sha256_file(root / "stage_a_lock.json")
    stage_s, stage_s_scores = verify_stage_s(root, index, stage_a_sha256)
    stage_s_sha256 = sha256_file(root / "stage_s" / "stage_s_lock.json")
    spec = read_spec(panel)
    expected_cell_count = panel_cardinalities(spec)["cell_count"]
    if len(index["level_cells"]) != expected_cell_count:
        raise RuntimeError(
            "refusing Stage-B seal without every spec-derived exposure cell: "
            f"expected={expected_cell_count} observed={len(index['level_cells'])}"
        )
    expected_weights = spec["forecast"]["weights_on_b"]
    code_hashes = stage_b_code_hashes(panel)
    forecasts, files = {}, {}
    manifest_hashes: dict[str, str] = {}
    checkpoint_hashes: dict[str, dict[str, str]] = {}
    endpoint_logit_hashes: dict[str, str] = {}
    for cell in index["level_cells"]:
        path = root / "stage_b" / f"{cell['cell_id']}.forecast.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"cannot seal Stage B before all {expected_cell_count} forecasts exist: {path}"
            )
        forecast = load_json(path)
        _require_forecast(forecast, cell, root, panel, stage_a_sha256, stage_s_sha256,
                          stage_s["scores_sha256"], stage_s_scores["all_cells"][cell["cell_id"]]["parent_checkpoint_sha256"], expected_weights,
                          spec["panel"]["confirmatory_per_role"], code_hashes)
        files[cell["cell_id"]] = {"path": str(path), "sha256": sha256_file(path)}
        forecasts[cell["cell_id"]] = forecast
        manifest_hashes[cell["cell_id"]] = forecast["manifest_sha256"]
        checkpoint_hashes[cell["cell_id"]] = forecast["parent_checkpoint_sha256"]
        endpoint_logit_hashes[cell["cell_id"]] = forecast["endpoint_logit_sha256"]

    predictions_path, lock_path = root / "stage_b" / "stage_b_predictions.json", root / "stage_b" / "stage_b_lock.json"
    require_new(predictions_path)
    require_new(lock_path)
    deposit = {
        "schema_version": 2, "stage": "B-prediction-deposit",
        "stage_a_lock_sha256": stage_a_sha256, "stage_s_lock_sha256": stage_s_sha256,
        "stage_s_scores_sha256": stage_s["scores_sha256"],
        "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
        "code_hashes": code_hashes, "cell_forecasts": forecasts,
    }
    write_json_atomic(predictions_path, deposit, mode=0o444)
    lock = {
        "schema_version": 2, "stage": "B-sealed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage_a_lock_sha256": stage_a_sha256, "stage_s_lock_sha256": stage_s_sha256,
        "stage_s_scores_sha256": stage_s["scores_sha256"], "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
        "code_hashes": code_hashes, "code_files": list(STAGE_B_CODE_FILES),
        "manifest_hashes": manifest_hashes, "checkpoint_hashes": checkpoint_hashes,
        "endpoint_logit_hashes": endpoint_logit_hashes,
        "cell_files": files, "expected_cell_count": expected_cell_count, "expected_weights_on_b": expected_weights,
        "predictions_path": str(predictions_path), "predictions_sha256": sha256_file(predictions_path),
        "global_stage_b_seal_complete": True,
        "target_merges_permitted_only_after_verified_global_seal": True,
    }
    write_json_atomic(lock_path, lock, mode=0o444)
    print(f"STAGE_B_SEALED {lock_path} sha256={sha256_file(lock_path)}")


if __name__ == "__main__":
    main()
