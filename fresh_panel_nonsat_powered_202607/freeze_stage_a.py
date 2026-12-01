"""Freeze the independently preregistered powered panel before training."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from build_fresh_manifests import AMENDED_STREAM_FILTER, canonical_words
from common import (load_json, normalized_text, panel_cardinalities,
                    require_finalized_preregistration, require_new, sha256_file,
                    resolve_panel_artifact, text_digest, write_json_atomic)
from prepare_prior_inventory import verify_prior_inventory


def _expected_blocks(spec: dict) -> dict[str, dict[str, int]]:
    starts = spec["dataset"]["block_starts"]
    size = spec["dataset"]["block_size"]
    return {
        str(start): {"stop_exclusive": start + size, "selected": size}
        for start in starts
    }


def checksum_of_checksums(path: Path) -> str:
    """Compatibility helper for canonical manifest-tree checksum audits."""
    files = sorted(
        (item for item in path.rglob("*") if item.is_file()),
        key=lambda item: ("./" + item.relative_to(path).as_posix()).encode("utf-8"),
    )
    digest = hashlib.sha256()
    for item in files:
        relative = "./" + item.relative_to(path).as_posix()
        digest.update(f"{sha256_file(item)}  {relative}\n".encode("utf-8"))
    return digest.hexdigest()


def _verify_prior_outcome(panel: Path, spec: dict) -> dict[str, str]:
    """Bind the completed panel's outcome as prior evidence, never pooled data."""
    outcome = spec.get("prior_outcome", {})
    path = resolve_panel_artifact(panel, outcome.get("path", ""))
    checksum_path = resolve_panel_artifact(panel, outcome.get("checksum_path", ""))
    expected = outcome.get("sha256")
    if not path.is_file() or not checksum_path.is_file() or not isinstance(expected, str):
        raise FileNotFoundError("authoritative prior outcome or checksum is unavailable")
    declared = checksum_path.read_text(encoding="utf-8").split()
    if not declared or declared[0] != expected or sha256_file(path) != expected:
        raise RuntimeError("authoritative prior outcome checksum mismatch")
    if outcome.get("classification") != "falsified":
        raise RuntimeError("powered preregistration must bind the completed panel's frozen falsified outcome")
    return {
        "path": str(path),
        "sha256": expected,
        "checksum_path": str(checksum_path),
        "checksum_sha256": sha256_file(checksum_path),
        "classification": outcome["classification"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    spec = load_json(panel / "panel_spec.json")
    preregistration, preregistration_record = require_finalized_preregistration(panel, spec)
    prior_outcome = _verify_prior_outcome(panel, spec)
    counts = panel_cardinalities(spec)
    panel_spec = spec["panel"]
    data = spec["dataset"]

    for forbidden in ("parents", "stage_s", "stage_b", "actual"):
        if (root / forbidden).exists():
            raise RuntimeError(f"refusing Stage-A freeze after model-stage path exists: {root / forbidden}")
    manifests = root / "manifests"
    index_path, audit_path = manifests / "manifest_index.json", manifests / "overlap_audit.json"
    index, audit = load_json(index_path), load_json(audit_path)
    expected_prior_entries = preregistration_record["prior_inventory_entry_count"]
    expected_documents = counts["document_count"]
    if not audit.get("passed"):
        raise RuntimeError("refusing Stage-A freeze: overlap audit did not pass")
    if (audit.get("selected_documents") != expected_documents or
            audit.get("unique_selected_documents") != expected_documents or
            audit.get("selected_audit_prefixes") != expected_documents or
            audit.get("unique_selected_audit_prefixes") != expected_documents or
            audit.get("current_audit_prefix_duplicate_records") != 0 or
            audit.get("overlap_with_prior") != 0 or
            audit.get("prior_manifest_count") != expected_prior_entries):
        raise RuntimeError("corpus does not satisfy spec-derived size, uniqueness, and prior-audit requirements")
    if audit.get("block_starts") != _expected_blocks(spec):
        raise RuntimeError("corpus block starts differ from the finalized preregistration")
    if audit.get("amended_stream_filter") != AMENDED_STREAM_FILTER:
        raise RuntimeError("corpus did not use the required global freshness filters")

    inventory_record = audit.get("prior_inventory")
    if inventory_record != index.get("prior_inventory") or not inventory_record:
        raise RuntimeError("manifest index and overlap audit do not bind one exact prior inventory")
    inventory_path = Path(inventory_record.get("path", ""))
    if (inventory_path != root / "prior_inventory.json" or
            inventory_record.get("entry_count") != expected_prior_entries):
        raise RuntimeError("prior inventory differs from the finalized preregistration")
    if not inventory_path.is_file() or sha256_file(inventory_path) != inventory_record.get("sha256"):
        raise RuntimeError("prior inventory path/hash changed after corpus construction")
    inventory = verify_prior_inventory(inventory_path)
    if len(inventory["entries"]) != expected_prior_entries:
        raise RuntimeError("prior inventory count changed after preregistration finalization")
    expected_provenance = [(entry["path"], entry["sha256"]) for entry in inventory["entries"]]
    observed_provenance = [
        (entry.get("path"), entry.get("sha256"))
        for entry in audit.get("prior_manifest_provenance", [])
    ]
    if observed_provenance != expected_provenance:
        raise RuntimeError("overlap audit provenance differs from the exact prior inventory")

    tokenizer_audit_path = manifests / "tokenizer_boundary_audit.json"
    tokenizer_audit = load_json(tokenizer_audit_path)
    expected_family_records = {
        family: block_count * counts["records_per_pair"]
        for family, block_count in counts["blocks_by_family"].items()
    }
    if (tokenizer_audit.get("passed") is not True or
            tokenizer_audit.get("records_checked") != expected_documents or
            tokenizer_audit.get("records_checked_by_family") != expected_family_records or
            set(tokenizer_audit.get("tokenizer_artifacts", {})) != set(expected_family_records)):
        raise RuntimeError("tokenizer-boundary audit did not cover every spec-derived record")

    expected_pairs = [
        (pair["pair_id"], pair.get("corpus_seed"), start)
        for pair, start in zip(panel_spec["families"], data["block_starts"])
    ]
    observed_pairs = [
        (row["pair_id"], row.get("corpus_seed"), row.get("block_start"))
        for row in index.get("pairs", [])
    ]
    if observed_pairs != expected_pairs or len(index.get("level_cells", [])) != counts["cell_count"]:
        raise RuntimeError("frozen blocks or exposure-cell count differ from the finalized specification")
    repeats = panel_spec["exposure_repeats"]
    if {cell["repeat"] for cell in index["level_cells"]} != set(repeats):
        raise RuntimeError("exposure ladder differs from the finalized specification")

    all_document_digests, all_prefix_digests = [], []
    for pair in index["pairs"]:
        records = load_json(pair["manifest"])
        if len(records) != counts["records_per_pair"]:
            raise RuntimeError(f"wrong manifest size for {pair['pair_id']}")
        gids = [row.get("gid") for row in records]
        if len(gids) != len(set(gids)):
            raise RuntimeError(f"duplicate manifest record ID for {pair['pair_id']}")
        for role in ("A", "B", "holdout"):
            role_rows = [row for row in records if row.get("set") == role]
            partitions = Counter(row.get("partition") for row in role_rows)
            expected_partitions = Counter({
                "confirm": panel_spec["confirmatory_per_role"],
                "screen": panel_spec["screening_per_role"],
            })
            expected_role_count = (
                panel_spec["holdout_per_pair"] if role == "holdout"
                else panel_spec["members_per_source"]
            )
            if len(role_rows) != expected_role_count or partitions != expected_partitions:
                raise RuntimeError(f"wrong role/partition allocation for {pair['pair_id']}/{role}")
            digests = [row.get("doc_sha256") for row in role_rows]
            if digests != sorted(digests):
                raise RuntimeError(f"role allocation is not SHA-sorted for {pair['pair_id']}/{role}")
            if any(text_digest(normalized_text(row["text"])) != row["doc_sha256"] for row in role_rows):
                raise RuntimeError(f"document digest mismatch for {pair['pair_id']}/{role}")
            all_document_digests.extend(digests)
            all_prefix_digests.extend(
                text_digest(canonical_words(row["text"], panel_spec["prefix_words"] + panel_spec["secret_words"]))
                for row in role_rows
            )
        for level in pair["levels"]:
            repeat = int(level["repeat"])
            for role in ("A", "B"):
                expected_texts = Counter(
                    row["text"] for row in records if row["set"] == role
                    for _ in range(repeat)
                )
                observed_texts = Counter(
                    text for text in Path(level[f"train_{role}"]).read_text(encoding="utf-8").split("\n\n")
                    if text.strip()
                )
                if observed_texts != expected_texts:
                    raise RuntimeError(f"training multiplicities differ for {pair['pair_id']}/r{repeat}/{role}")
    if len(all_document_digests) != expected_documents or len(set(all_document_digests)) != expected_documents:
        raise RuntimeError("cross-block document uniqueness failed")
    if len(all_prefix_digests) != expected_documents or len(set(all_prefix_digests)) != expected_documents:
        raise RuntimeError("cross-block audited-prefix uniqueness failed")

    lock_path = root / "stage_a_lock.json"
    require_new(lock_path)
    source_files = sorted(
        item for item in panel.iterdir()
        if item.is_file() and item.suffix in {".py", ".sh", ".md", ".json", ".sh"}
    )
    artifacts = {
        "prior_inventory.json": sha256_file(inventory_path),
        "manifests/manifest_index.json": sha256_file(index_path),
        "manifests/overlap_audit.json": sha256_file(audit_path),
        "manifests/tokenizer_boundary_audit.json": sha256_file(tokenizer_audit_path),
    }
    for pair in index["pairs"]:
        manifest_path = Path(pair["manifest"]).resolve()
        artifacts[str(manifest_path.relative_to(root))] = sha256_file(manifest_path)
        for level in pair["levels"]:
            for role in ("A", "B"):
                train_path = Path(level[f"train_{role}"]).resolve()
                artifacts[str(train_path.relative_to(root))] = sha256_file(train_path)
    for name in ("parents.tsv", "level_cells.tsv"):
        artifacts[f"manifests/{name}"] = sha256_file(manifests / name)
    lock = {
        "schema_version": 3,
        "stage": "A",
        "study_id": index["study_id"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(root),
        "panel_dir": str(panel),
        "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
        "preregistration": preregistration_record,
        "prior_outcome": prior_outcome,
        "prior_inventory": inventory_record,
        "tokenizer_boundary_audit": {
            "path": str(tokenizer_audit_path),
            "sha256": sha256_file(tokenizer_audit_path),
            "records_checked": expected_documents,
        },
        "cardinalities": counts,
        "manifest_index": str(index_path),
        "pairs": index["pairs"],
        "level_cells": index["level_cells"],
        "artifact_hashes": artifacts,
        "source_hashes": {item.name: sha256_file(item) for item in source_files},
        "no_target_merge_before_stage_b": True,
        "stage_s_before_confirmatory_forecast": True,
    }
    write_json_atomic(lock_path, lock, mode=0o444)
    print(f"STAGE_A_LOCKED {lock_path} sha256={sha256_file(lock_path)}")


if __name__ == "__main__":
    main()
