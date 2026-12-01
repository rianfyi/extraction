"""Verify the immutable Stage-A lock without loading a model."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import (load_json, panel_cardinalities, sha256_file, verify_hash)


def verify_stage_a(root: Path, panel: Path) -> tuple[dict, dict]:
    lock_path = root / "stage_a_lock.json"
    lock = load_json(lock_path)
    if lock.get("stage") != "A" or lock.get("schema_version") != 3:
        raise RuntimeError("missing powered-panel Stage-A lock")
    spec_path = panel / "panel_spec.json"
    verify_hash(spec_path, lock["panel_spec_sha256"], "panel specification")
    spec = load_json(spec_path)
    counts = panel_cardinalities(spec)
    if lock.get("cardinalities") != counts:
        raise RuntimeError("Stage-A lock cardinalities differ from the panel specification")
    preregistration = lock.get("preregistration", {})
    required_prereg_keys = {"path", "sha256", "checksum_path", "checksum_sha256", "prior_inventory_entry_count"}
    if set(preregistration) != required_prereg_keys:
        raise RuntimeError("Stage-A lock does not bind one finalized local preregistration")
    verify_hash(preregistration["path"], preregistration["sha256"], "preregistration")
    verify_hash(preregistration["checksum_path"], preregistration["checksum_sha256"], "preregistration checksum")
    declared = Path(preregistration["checksum_path"]).read_text(encoding="utf-8").split()
    if not declared or declared[0] != preregistration["sha256"]:
        raise RuntimeError("Stage-A preregistration checksum declaration changed")
    prior_outcome = lock.get("prior_outcome", {})
    required_outcome_keys = {"path", "sha256", "checksum_path", "checksum_sha256", "classification"}
    if set(prior_outcome) != required_outcome_keys or prior_outcome["classification"] != "falsified":
        raise RuntimeError("Stage-A lock does not bind the frozen prior falsified outcome")
    verify_hash(prior_outcome["path"], prior_outcome["sha256"], "prior outcome")
    verify_hash(prior_outcome["checksum_path"], prior_outcome["checksum_sha256"], "prior outcome checksum")
    declared_outcome = Path(prior_outcome["checksum_path"]).read_text(encoding="utf-8").split()
    if not declared_outcome or declared_outcome[0] != prior_outcome["sha256"]:
        raise RuntimeError("Stage-A prior-outcome checksum declaration changed")
    inventory = lock.get("prior_inventory")
    if not inventory or inventory.get("entry_count") != preregistration["prior_inventory_entry_count"]:
        raise RuntimeError("Stage-A lock does not bind the preregistered prior inventory")
    verify_hash(inventory["path"], inventory["sha256"], "prior inventory")
    tokenizer_audit = lock.get("tokenizer_boundary_audit")
    if not tokenizer_audit or tokenizer_audit.get("records_checked") != counts["document_count"]:
        raise RuntimeError("Stage-A lock does not bind the complete tokenizer boundary audit")
    verify_hash(tokenizer_audit["path"], tokenizer_audit["sha256"], "tokenizer boundary audit")
    for relative_path, digest in lock["artifact_hashes"].items():
        verify_hash(root / relative_path, digest, f"Stage-A artifact {relative_path}")
    for name, digest in lock["source_hashes"].items():
        verify_hash(panel / name, digest, f"Stage-A package source {name}")
    index = load_json(lock["manifest_index"])
    if len(index.get("level_cells", [])) != counts["cell_count"]:
        raise RuntimeError("Stage-A manifest index has the wrong spec-derived cell count")
    return lock, index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    verify_stage_a(args.run_root.resolve(), args.panel_dir.resolve())
    print(f"STAGE_A_VERIFIED {args.run_root / 'stage_a_lock.json'} sha256={sha256_file(args.run_root / 'stage_a_lock.json')}")


if __name__ == "__main__":
    main()
