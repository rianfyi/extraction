"""Seal all endpoint-only pair forecasts into one global Stage-B lock."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from common import load_json, read_spec, require_new, sha256_file, sha256_tree, verify_hash, write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    stage_a_path = root / "stage_a_lock.json"
    stage_a = load_json(stage_a_path)
    spec = read_spec(panel)
    pair_files = {}
    predictions = {}
    expected_weights = spec["forecast"]["weights_on_b"]
    for pair in spec["panel"]["families"]:
        path = root / "stage_b" / f"{pair['pair_id']}.forecast.json"
        if not path.is_file():
            raise FileNotFoundError(f"cannot seal Stage B before every forecast exists: {path}")
        forecast = load_json(path)
        if forecast.get("stage_a_lock_sha256") != sha256_file(stage_a_path):
            raise RuntimeError(f"forecast does not derive from this Stage-A lock: {path}")
        if forecast.get("pair_id") != pair["pair_id"] or forecast.get("weights_on_b") != expected_weights:
            raise RuntimeError(f"forecast has wrong pair or weight grid: {path}")
        if set(forecast.get("curves", {})) != {"A"}:
            raise RuntimeError(f"forecast must contain the authoritative A-only audit direction: {path}")
        if sha256_tree(forecast["endpoint_logit_dir"]) != forecast["endpoint_logit_sha256"]:
            raise RuntimeError(f"endpoint-logit artifact hash mismatch: {path}")
        pair_files[pair["pair_id"]] = {"path": str(path), "sha256": sha256_file(path)}
        predictions[pair["pair_id"]] = forecast
    predictions_path = root / "stage_b" / "stage_b_predictions.json"
    lock_path = root / "stage_b" / "stage_b_lock.json"
    require_new(predictions_path); require_new(lock_path)
    deposit = {"schema_version": 1, "stage": "B-prediction-deposit", "stage_a_lock_sha256": sha256_file(stage_a_path),
               "panel_spec_sha256": sha256_file(panel / "panel_spec.json"), "pair_forecasts": predictions}
    write_json_atomic(predictions_path, deposit, mode=0o444)
    lock = {
        "schema_version": 1, "stage": "B-sealed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage_a_lock_sha256": sha256_file(stage_a_path), "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path), "pair_files": pair_files,
        "all_target_merges_forbidden_until_this_lock": False,
    }
    write_json_atomic(lock_path, lock, mode=0o444)
    print(f"STAGE_B_SEALED {lock_path} sha256={sha256_file(lock_path)}")


if __name__ == "__main__":
    main()
