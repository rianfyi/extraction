"""Freeze every Stage-S result and one deterministic selection per block."""
from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

from common import (load_json, read_spec, require_new, selection_rule,
                    sha256_file, sha256_tree, write_json_atomic)
from scoring import auc_lower
from verify_stage_a import verify_stage_a


def _require_finite_stage_s_result(result: dict, screen_per_role: int, path: Path) -> None:
    """Reject poisoned score deposits before the irreversible Stage-S seal."""
    for key in ("a_auc", "b_auc", "a_minus_b"):
        value = result.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise RuntimeError(f"Stage-S result has non-finite {key}: {path}")
    if abs(result["a_minus_b"] - (result["a_auc"] - result["b_auc"])) > 1e-12:
        raise RuntimeError(f"Stage-S result has inconsistent a_minus_b: {path}")
    scores = result.get("record_scores", {})
    for endpoint in ("endpoint_nll_a", "endpoint_nll_b"):
        sides = scores.get(endpoint, {})
        for role in ("A", "holdout"):
            values = sides.get(role, [])
            if (not isinstance(values, list) or len(values) != screen_per_role or
                    any(not isinstance(value, (int, float)) or isinstance(value, bool) or
                        not math.isfinite(value) for value in values)):
                raise RuntimeError(f"Stage-S result has invalid {endpoint}/{role}: {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    a = p.parse_args(); root, panel = a.run_root.resolve(), a.panel_dir.resolve(); stage_a, index = verify_stage_a(root, panel); spec = read_spec(panel)
    screen_per_role = spec["panel"]["screening_per_role"]
    results, files = {}, {}
    for cell in index["level_cells"]:
        path = root / "stage_s" / f"{cell['cell_id']}.screen.json"
        if not path.is_file(): raise FileNotFoundError(f"Stage-S result missing: {path}")
        result = load_json(path)
        if result.get("stage_a_lock_sha256") != sha256_file(root / "stage_a_lock.json") or result.get("cell_id") != cell["cell_id"]: raise RuntimeError(f"wrong Stage-S provenance: {path}")
        if result["manifest_sha256"] != sha256_file(cell["manifest"]): raise RuntimeError(f"Stage-S manifest mismatch: {path}")
        current_parents = {
            "A": sha256_tree(cell["parent_A"]),
            "B": sha256_tree(cell["parent_B"]),
        }
        if result.get("parent_checkpoint_sha256") != current_parents:
            raise RuntimeError(f"Stage-S parent checkpoint mismatch: {path}")
        manifest = load_json(cell["manifest"])
        expected_ids = {
            role: [
                row["gid"] for row in manifest
                if row.get("partition") == "screen" and row.get("set") == role
            ]
            for role in ("A", "holdout")
        }
        scores = result.get("record_scores", {})
        ids = scores.get("ids", {})
        if (expected_ids.keys() - ids.keys() or
                ids.get("A") != expected_ids["A"] or
                ids.get("holdout") != expected_ids["holdout"] or
                ids.get("B") not in ([], None) or
                any(len(expected_ids[role]) != screen_per_role for role in ("A", "holdout"))):
            raise RuntimeError(f"Stage-S artifact used records outside the registered screening split: {path}")
        endpoint_a = scores.get("endpoint_nll_a", {})
        endpoint_b = scores.get("endpoint_nll_b", {})
        if (any(len(endpoint_a.get(role, [])) != screen_per_role for role in ("A", "holdout")) or
                any(len(endpoint_b.get(role, [])) != screen_per_role for role in ("A", "holdout")) or
                endpoint_a.get("B") not in ([], None) or endpoint_b.get("B") not in ([], None)):
            raise RuntimeError(f"Stage-S endpoint arrays have the wrong screening scope: {path}")
        _require_finite_stage_s_result(result, screen_per_role, path)
        if (abs(result["a_auc"] - auc_lower(endpoint_a["A"], endpoint_a["holdout"])) > 1e-12 or
                abs(result["b_auc"] - auc_lower(endpoint_b["A"], endpoint_b["holdout"])) > 1e-12):
            raise RuntimeError(f"Stage-S deposited AUC does not match record scores: {path}")
        results[cell["cell_id"]] = result; files[cell["cell_id"]] = {"path": str(path), "sha256": sha256_file(path)}
    selected = {}
    for pair in index["pairs"]:
        cells = [c for c in index["level_cells"] if c["pair_id"] == pair["pair_id"]]
        by_repeat = {c["repeat"]: results[c["cell_id"]] for c in cells}; repeat, admissible = selection_rule({r: {"a_auc": x["a_auc"], "b_auc": x["b_auc"]} for r, x in by_repeat.items()}, spec["panel"]["exposure_repeats"])
        choice = next(c for c in cells if c["repeat"] == repeat)
        selected[pair["pair_id"]] = {"pair_id": pair["pair_id"], "cell_id": choice["cell_id"], "repeat": repeat, "screen_admissible": admissible, "a_auc": by_repeat[repeat]["a_auc"], "b_auc": by_repeat[repeat]["b_auc"]}
    deposit_path, lock_path = root / "stage_s" / "stage_s_scores.json", root / "stage_s" / "stage_s_lock.json"; require_new(deposit_path); require_new(lock_path)
    deposit = {"schema_version": 2, "stage": "S-screening-deposit", "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"), "score_files": files, "all_cells": results, "selected": selected}
    write_json_atomic(deposit_path, deposit, mode=0o444)
    lock = {"schema_version": 2, "stage": "S-sealed", "created_utc": datetime.now(timezone.utc).isoformat(), "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"), "scores_path": str(deposit_path), "scores_sha256": sha256_file(deposit_path), "selected": selected, "all_confirmatory_merges_forbidden_until_stage_b": True}
    write_json_atomic(lock_path, lock, mode=0o444); print(f"STAGE_S_SEALED {lock_path} sha256={sha256_file(lock_path)}")


if __name__ == "__main__": main()
