"""Verify every Stage-A package, manifest, and external-training hash without loading a model."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import load_json, sha256_file, sha256_tree, verify_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    lock = load_json(root / "stage_a_lock.json")
    if lock.get("stage") != "A":
        raise RuntimeError("missing Stage-A lock")
    authoritative = panel.parent / "oral_swing" / "PREREGISTER_forecast_multipair_stageA.md"
    verify_hash(authoritative, lock["authoritative_preregistration_sha256"], "authoritative pre-registration")
    amendment = panel.parent / "oral_swing" / "AMENDMENT_forecast_multipair_stageA_dedup.md"
    verify_hash(amendment, lock["authoritative_amendment_sha256"], "pre-outcome Stage-A amendment")
    failed_qc = lock["failed_stage_a_qc"]
    if sha256_tree(failed_qc["path"]) != failed_qc["sha256"]:
        raise RuntimeError("preserved failed v1 QC artifact tree changed after the v2 Stage-A freeze")
    verify_hash(failed_qc["record"], failed_qc["record_sha256"], "failed v1 QC record")
    for rel, digest in lock["artifact_hashes"].items():
        verify_hash(root / rel, digest, f"Stage-A artifact {rel}")
    for name, digest in lock["source_hashes"].items():
        verify_hash(panel / name, digest, f"Stage-A package source {name}")
    for path, digest in lock.get("external_source_hashes", {}).items():
        verify_hash(path, digest, f"Stage-A external source {path}")
    print(f"STAGE_A_VERIFIED {root / 'stage_a_lock.json'} sha256={sha256_file(root / 'stage_a_lock.json')}")


if __name__ == "__main__":
    main()
