"""Build and verify the legacy and powered immutable prior inventories.

The first 155 entries come verbatim from the completed panel's overlap audit,
whose digest is itself bound by that panel's Stage-A lock.  The final six are
the completed panel manifests bound by the same lock.  Every source file is
parsed nonempty and hash-verified before the immutable inventory is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from common import load_json, require_new, sha256_file, sha256_tree, write_json_atomic


EXPECTED_COMPLETED_PAIRS = (
    "olmo2_1b_s40", "olmo2_1b_s41", "qwen3_17b_s42",
    "qwen3_17b_s43", "llama32_1b_s44", "llama32_1b_s45",
)
POWERED_EARLIER_INVENTORY_SHA256 = "0b1c13f907b2f7e570c3b7df55fdff15106af7a491c641af7971df21fbaded94"
POWERED_TARGETED_STAGE_A_LOCK_SHA256 = "4e98d683e113ce6c05fcb55bd8cc2111dc5c7f22698982ae32bb4d265167d4aa"
POWERED_PRIOR_OUTCOME_SHA256 = "3187771c8f5ad6b0aa316b22744bfd0283ccb18ffc908eedc0ea875a31a3abf3"
POWERED_TARGETED_PAIRS = (
    "olmo2_1b_s46", "olmo2_1b_s47", "qwen3_17b_s48",
    "qwen3_17b_s49", "llama32_1b_s50", "llama32_1b_s51",
)
POWERED_RECORDS_PER_MANIFEST = 1050
# The full historical evidence archive is deliberately external to the
# public source bundle. A verifier supplies a local copy through this
# portable placeholder when an end-to-end provenance check is required.
POWERED_REFERENCE_ROOT = Path(
    os.environ.get("PANEL_REFERENCE_ROOT", Path(__file__).resolve().parent / "reference")
).resolve()
POWERED_FAILED_DRAWS = {
    "v1": {
        "record": "FAILED_STAGE_A_QC_nonsat_v1.md",
        "record_sha256": "4015be093219c75017b99e1eccd9bd586e77c0e5df136714108c03af114101e1",
        "tree_sha256": "66535b215473ed69c7114f26e16b2aedc57817bc4785ce02bc821129c7c1380a",
        "manifest_file_count": 42,
        "manifest_checksum_of_checksums": "2f09c224688858ab94f7fdd899a2a6d5b411d7714555a32397d5d4f862c7f11a",
        "include_indices": False,
    },
    "v2": {
        "record": "FAILED_STAGE_A_QC_nonsat_v2.md",
        "record_sha256": "4b0c4ab90e8cec678b81bf0ac632d528fdfc0b9abb34ef7f9e9a0d604f8bd3b0",
        "tree_sha256": "74e0e9cb26f7d68566cb4fc375a998b575a7ab142faf3ed263b37eb8c6078e9b",
        "manifest_file_count": 46,
        "manifest_checksum_of_checksums": "e1a3e7b5a002a6d8cdf952cb74a5e9bb5c548271f87a2fcff7c89d21ade5ab68",
        "include_indices": True,
    },
}
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def checksum_of_checksums(path: Path) -> str:
    """Canonical manifest-tree checksum used by the prior Stage-A audit."""
    files = sorted((item for item in path.rglob("*") if item.is_file()),
                   key=lambda item: ("./" + item.relative_to(path).as_posix()).encode("utf-8"))
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{sha256_file(item)}  ./{item.relative_to(path).as_posix()}\n".encode("utf-8"))
    return digest.hexdigest()


def _failed_manifest_names(include_indices: bool) -> set[str]:
    names = {f"{pair_id}.json" for pair_id in POWERED_TARGETED_PAIRS}
    names |= {f"{pair_id}_r{repeat}_train_{role}.txt"
              for pair_id in POWERED_TARGETED_PAIRS for repeat in (1, 2, 4)
              for role in ("A", "B")}
    if include_indices:
        names |= {"overlap_audit.json", "manifest_index.json", "parents.tsv", "level_cells.tsv"}
    return names


def flatten_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, list):
        yield from (row for row in value if isinstance(row, dict))
    elif isinstance(value, dict):
        for key in ("records", "canaries", "documents", "rows"):
            if isinstance(value.get(key), list):
                yield from flatten_records(value[key])


def read_manifest_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        return [row for row in records if isinstance(row, dict)]
    return list(flatten_records(load_json(path)))


def _verified_manifest(path_value: str, expected_sha256: str, label: str) -> tuple[Path, int]:
    path = Path(path_value)
    if not path.is_absolute():
        raise RuntimeError(f"{label} path is not absolute: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} unavailable: {path}")
    if not SHA256_RE.fullmatch(expected_sha256) or sha256_file(path) != expected_sha256:
        raise RuntimeError(f"{label} hash mismatch: {path}")
    count = len(read_manifest_records(path))
    if count < 1:
        raise RuntimeError(f"{label} parsed no records: {path}")
    return path, count


def verify_prior_inventory(path: str | Path) -> dict[str, Any]:
    """Revalidate either the legacy 161-entry or powered 179-entry inventory."""
    path = Path(path)
    inventory = load_json(path)
    if (inventory.get("schema_version") == 2 and
            inventory.get("stage") == "frozen-powered-prior-inventory"):
        return _verify_powered_prior_inventory(inventory)
    if (inventory.get("schema_version") != 1 or inventory.get("stage") != "frozen-prior-inventory" or
            inventory.get("prior_manifest_count") != 161 or
            inventory.get("completed_audit_provenance_count") != 155 or
            inventory.get("completed_panel_manifest_count") != 6):
        raise RuntimeError("prior inventory has the wrong frozen schema or counts")
    anchors = inventory.get("anchors", {})
    if set(anchors) != {"completed_stage_a_lock", "completed_overlap_audit"}:
        raise RuntimeError("prior inventory lacks the two completed-panel anchors")
    for label, record in anchors.items():
        anchor_path = Path(record.get("path", ""))
        if not anchor_path.exists() or sha256_tree(anchor_path) != record.get("sha256"):
            raise RuntimeError(f"prior inventory anchor changed: {label}")
    source_lock = load_json(anchors["completed_stage_a_lock"]["path"])
    source_audit = load_json(anchors["completed_overlap_audit"]["path"])
    if (source_lock.get("stage") != "A" or
            source_lock.get("artifact_hashes", {}).get("manifests/overlap_audit.json") != anchors["completed_overlap_audit"]["sha256"] or
            source_audit.get("passed") is not True or source_audit.get("prior_manifest_count") != 155 or
            len(source_audit.get("prior_manifest_provenance", [])) != 155):
        raise RuntimeError("prior inventory anchors no longer establish the completed 155-manifest audit")
    entries = inventory.get("entries", [])
    if len(entries) != 161:
        raise RuntimeError("prior inventory does not contain exactly 161 entries")
    paths = [entry.get("path") for entry in entries]
    path_hashes = [(entry.get("path"), entry.get("sha256")) for entry in entries]
    if len(set(paths)) != 161 or len(set(path_hashes)) != 161:
        raise RuntimeError("prior inventory paths/path-hash pairs are not distinct")
    groups = [entry.get("group") for entry in entries]
    if groups.count("completed-panel-prior-provenance") != 155 or groups.count("completed-panel-manifest") != 6:
        raise RuntimeError("prior inventory groups are not exactly 155 plus six")
    anchored_prior = [(row.get("path"), row.get("sha256"))
                      for row in source_audit["prior_manifest_provenance"]]
    inventory_prior = [(row.get("path"), row.get("sha256")) for row in entries[:155]]
    if inventory_prior != anchored_prior:
        raise RuntimeError("first 155 inventory entries differ from the completed overlap audit")
    source_pairs = source_lock.get("pairs", [])
    if tuple(pair.get("pair_id") for pair in source_pairs) != EXPECTED_COMPLETED_PAIRS:
        raise RuntimeError("prior inventory Stage-A anchor lacks the exact six completed pairs")
    anchored_completed = [(pair["pair_id"], pair.get("manifest"), pair.get("manifest_sha256")) for pair in source_pairs]
    inventory_completed = [(entry.get("pair_id"), entry.get("path"), entry.get("sha256")) for entry in entries[155:]]
    if inventory_completed != anchored_completed:
        raise RuntimeError("final six inventory entries differ from the completed Stage-A lock")
    completed_records = 0
    for ordinal, entry in enumerate(entries):
        if entry.get("ordinal") != ordinal:
            raise RuntimeError("prior inventory ordinal order changed")
        _, count = _verified_manifest(entry["path"], entry["sha256"], f"prior inventory entry {ordinal}")
        if entry.get("record_count") != count:
            raise RuntimeError(f"prior inventory parsed-record count changed: {entry['path']}")
        if entry["group"] == "completed-panel-manifest":
            if count != 750:
                raise RuntimeError(f"completed panel manifest is not 750 records: {entry['path']}")
            completed_records += count
    if completed_records != 4500 or inventory.get("completed_panel_record_count") != 4500:
        raise RuntimeError("the six completed manifests do not parse to exactly 4,500 records")
    return inventory


def _verified_powered_outcome() -> dict[str, str]:
    """Return the one completed outcome that authorizes the targeted anchor."""
    path = (POWERED_REFERENCE_ROOT / "OUTCOME_forecast_nonsat_stageA.md").resolve()
    checksum_path = path.with_suffix(".sha256")
    if not path.is_file() or not checksum_path.is_file():
        raise FileNotFoundError("authoritative completed targeted outcome is unavailable")
    declared = checksum_path.read_text(encoding="utf-8").split()
    if (not declared or declared[0] != POWERED_PRIOR_OUTCOME_SHA256 or
            sha256_file(path) != POWERED_PRIOR_OUTCOME_SHA256 or
            POWERED_TARGETED_STAGE_A_LOCK_SHA256 not in path.read_text(encoding="utf-8")):
        raise RuntimeError("completed targeted outcome does not bind the expected Stage-A lock")
    return {
        "path": str(path), "sha256": POWERED_PRIOR_OUTCOME_SHA256,
        "checksum_path": str(checksum_path), "checksum_sha256": sha256_file(checksum_path),
        "classification": "falsified",
    }


def _verified_powered_targeted_lock(path: Path) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    if sha256_file(path) != POWERED_TARGETED_STAGE_A_LOCK_SHA256:
        raise RuntimeError("targeted Stage-A lock checksum is not the registered completed lock")
    lock = load_json(path)
    pairs = lock.get("pairs", [])
    if lock.get("stage") != "A" or tuple(pair.get("pair_id") for pair in pairs) != POWERED_TARGETED_PAIRS:
        raise RuntimeError("targeted Stage-A lock does not contain the exact registered six pairs")
    manifests = []
    for pair in pairs:
        manifest = Path(pair.get("manifest", ""))
        expected = pair.get("manifest_sha256", "")
        if lock.get("artifact_hashes", {}).get(f"manifests/{manifest.name}") != expected:
            raise RuntimeError(f"targeted Stage-A lock does not bind manifest checksum: {pair['pair_id']}")
        verified_path, count = _verified_manifest(str(manifest), expected, "completed targeted-panel manifest")
        if count != POWERED_RECORDS_PER_MANIFEST:
            raise RuntimeError(f"completed targeted manifest is not {POWERED_RECORDS_PER_MANIFEST} records: {verified_path}")
        manifests.append((pair["pair_id"], str(verified_path), expected))
    return lock, manifests


def _verified_failed_corpus_entries(root: Path, version: str) -> list[dict[str, Any]]:
    expected = POWERED_FAILED_DRAWS[version]
    record_name = expected["record"]
    checksum_name = Path(record_name).with_suffix(".sha256").name
    manifests = root / "manifests"
    source_record = POWERED_REFERENCE_ROOT / record_name
    source_checksum = POWERED_REFERENCE_ROOT / checksum_name
    direct = {item.name for item in root.iterdir()} if root.is_dir() else set()
    if direct != {"manifests", record_name, checksum_name}:
        raise RuntimeError(f"failed-QC root is not the exact preserved evidence tree: {root}")
    if not source_record.is_file() or not source_checksum.is_file():
        raise FileNotFoundError(f"authoritative failed-QC record unavailable: {record_name}")
    declared = source_checksum.read_text(encoding="utf-8").split()
    installed_record, installed_checksum = root / record_name, root / checksum_name
    if (not declared or declared[0] != expected["record_sha256"] or
            sha256_file(source_record) != expected["record_sha256"] or
            sha256_file(installed_record) != expected["record_sha256"] or
            sha256_file(installed_checksum) != sha256_file(source_checksum)):
        raise RuntimeError(f"failed-QC record/checksum is not the authoritative {version} record")
    names = {item.relative_to(manifests).as_posix() for item in manifests.rglob("*") if item.is_file()}
    if names != _failed_manifest_names(bool(expected["include_indices"])):
        raise RuntimeError(f"failed-QC manifests are not the exact registered file set: {root}")
    if checksum_of_checksums(manifests) != expected["manifest_checksum_of_checksums"]:
        raise RuntimeError(f"failed-QC manifest checksum-of-checksums mismatch: {root}")
    if sha256_tree(root) != expected["tree_sha256"]:
        raise RuntimeError(f"failed-QC evidence tree checksum mismatch: {root}")
    entries = []
    for pair_id in POWERED_TARGETED_PAIRS:
        path = manifests / f"{pair_id}.json"
        records = read_manifest_records(path)
        if len(records) != POWERED_RECORDS_PER_MANIFEST or {row.get("pair_id") for row in records} != {pair_id}:
            raise RuntimeError(f"failed-QC manifest does not bind exact pair/record count: {path}")
        entries.append({"group": "failed-qc-corpus-manifest", "pair_id": pair_id,
                        "path": str(path), "sha256": sha256_file(path), "record_count": len(records)})
    return entries


def _verify_powered_prior_inventory(inventory: dict[str, Any]) -> dict[str, Any]:
    """Verify the preregistered 161 + 6 + 12 powered freshness inventory."""
    expected_groups = {
        "earlier-inventory": 161,
        "completed-targeted-panel-manifest": 6,
        "failed-qc-corpus-manifest": 12,
    }
    if inventory.get("prior_manifest_count") != sum(expected_groups.values()):
        raise RuntimeError("powered prior inventory has the wrong frozen entry count")
    anchors = inventory.get("anchors", {})
    if set(anchors) != {
        "earlier_inventory", "completed_targeted_stage_a_lock", "completed_targeted_outcome",
        "failed_stage_a_qc_v1", "failed_stage_a_qc_v2",
    }:
        raise RuntimeError("powered prior inventory lacks required frozen anchors")
    for label, record in anchors.items():
        anchor_path = Path(record.get("path", ""))
        if label.startswith("failed_stage_a_qc_"):
            intact = anchor_path.is_dir() and sha256_tree(anchor_path) == record.get("sha256")
        else:
            intact = anchor_path.is_file() and sha256_file(anchor_path) == record.get("sha256")
        if not intact:
            raise RuntimeError(f"powered prior inventory anchor changed: {label}")
    earlier = verify_prior_inventory(anchors["earlier_inventory"]["path"])
    if (anchors["earlier_inventory"].get("sha256") != POWERED_EARLIER_INVENTORY_SHA256 or
            len(earlier["entries"]) != expected_groups["earlier-inventory"]):
        raise RuntimeError("powered prior inventory earlier anchor does not contain 161 entries")
    outcome = _verified_powered_outcome()
    if anchors["completed_targeted_outcome"] != outcome:
        raise RuntimeError("powered prior inventory does not bind the authoritative completed outcome")
    targeted_path = Path(anchors["completed_targeted_stage_a_lock"]["path"])
    _, targeted_manifests = _verified_powered_targeted_lock(targeted_path)
    if anchors["completed_targeted_stage_a_lock"].get("sha256") != POWERED_TARGETED_STAGE_A_LOCK_SHA256:
        raise RuntimeError("powered prior inventory targeted Stage-A anchor checksum is wrong")
    failed_entries = []
    for version, anchor_name in (("v1", "failed_stage_a_qc_v1"), ("v2", "failed_stage_a_qc_v2")):
        failed_root = Path(anchors[anchor_name]["path"])
        if anchors[anchor_name].get("sha256") != POWERED_FAILED_DRAWS[version]["tree_sha256"]:
            raise RuntimeError(f"powered prior inventory {version} failed-QC tree checksum is wrong")
        failed_entries.extend(_verified_failed_corpus_entries(failed_root, version))
    entries = inventory.get("entries", [])
    if len(entries) != inventory["prior_manifest_count"]:
        raise RuntimeError("powered prior inventory entry count differs from its declaration")
    paths = [entry.get("path") for entry in entries]
    path_hashes = [(entry.get("path"), entry.get("sha256")) for entry in entries]
    if len(set(paths)) != len(entries) or len(set(path_hashes)) != len(entries):
        raise RuntimeError("powered prior inventory path/hash pairs are not distinct")
    groups = Counter(entry.get("group") for entry in entries)
    if dict(groups) != expected_groups:
        raise RuntimeError("powered prior inventory groups are not exactly 161 + 6 + 12")
    expected_earlier = [(entry["path"], entry["sha256"]) for entry in earlier["entries"]]
    observed_earlier = [(entry.get("path"), entry.get("sha256")) for entry in entries[:161]]
    if observed_earlier != expected_earlier:
        raise RuntimeError("powered prior inventory does not preserve the exact earlier 161 entries")
    expected_targeted = [(path, digest) for _, path, digest in targeted_manifests]
    observed_targeted = [(entry.get("path"), entry.get("sha256")) for entry in entries[161:167]]
    if observed_targeted != expected_targeted:
        raise RuntimeError("powered prior inventory targeted manifests differ from its Stage-A anchor")
    if [(entry.get("pair_id"), entry.get("path"), entry.get("sha256")) for entry in entries[161:167]] != targeted_manifests:
        raise RuntimeError("powered prior inventory targeted pair IDs differ from the registered completed lock")
    expected_failed = [(entry["pair_id"], entry["path"], entry["sha256"]) for entry in failed_entries]
    observed_failed = [(entry.get("pair_id"), entry.get("path"), entry.get("sha256")) for entry in entries[167:]]
    if observed_failed != expected_failed:
        raise RuntimeError("powered prior inventory failed-QC manifests differ from the registered evidence trees")
    for ordinal, entry in enumerate(entries):
        if entry.get("ordinal") != ordinal:
            raise RuntimeError("powered prior inventory ordinal order changed")
        _, count = _verified_manifest(entry.get("path", ""), entry.get("sha256", ""),
                                     f"powered prior inventory entry {ordinal}")
        if entry.get("record_count") != count:
            raise RuntimeError(f"powered prior inventory parsed-record count changed: {entry.get('path')}")
        if entry.get("group") != "earlier-inventory" and count != POWERED_RECORDS_PER_MANIFEST:
            raise RuntimeError("powered prior inventory corpus manifest record count is not exactly 1,050")
    return inventory


def prepare_powered_inventory(earlier_inventory_path: Path, targeted_stage_a_lock_path: Path,
                              failed_v1_root: Path, failed_v2_root: Path,
                              output: Path) -> dict[str, Any]:
    """Freeze the preregistered 161 + 6 + 12 powered freshness inventory."""
    earlier_inventory_path = earlier_inventory_path.resolve()
    targeted_stage_a_lock_path = targeted_stage_a_lock_path.resolve()
    failed_v1_root, failed_v2_root = failed_v1_root.resolve(), failed_v2_root.resolve()
    if sha256_file(earlier_inventory_path) != POWERED_EARLIER_INVENTORY_SHA256:
        raise RuntimeError("powered inventory requires the exact registered earlier 161-entry inventory checksum")
    earlier = verify_prior_inventory(earlier_inventory_path)
    if len(earlier["entries"]) != 161:
        raise RuntimeError("powered inventory requires the exact earlier 161-entry inventory")
    _, targeted_manifests = _verified_powered_targeted_lock(targeted_stage_a_lock_path)
    prior_outcome = _verified_powered_outcome()

    entries: list[dict[str, Any]] = []
    for previous in earlier["entries"]:
        entries.append({"ordinal": len(entries), "group": "earlier-inventory",
                        "path": previous["path"], "sha256": previous["sha256"],
                        "record_count": previous["record_count"]})
    for pair_id, path_value, digest in targeted_manifests:
        path, count = _verified_manifest(path_value, digest, "completed targeted-panel manifest")
        entries.append({"ordinal": len(entries), "group": "completed-targeted-panel-manifest",
                        "pair_id": pair_id, "path": str(path), "sha256": digest,
                        "record_count": count})
    for failed_root, version in ((failed_v1_root, "v1"), (failed_v2_root, "v2")):
        for entry in _verified_failed_corpus_entries(failed_root, version):
            entries.append({"ordinal": len(entries), **entry})
    if len(entries) != 179:
        raise RuntimeError("powered prior inventory is not exactly 161 + 6 + 12 entries")
    inventory = {
        "schema_version": 2,
        "stage": "frozen-powered-prior-inventory",
        "prior_manifest_count": 179,
        "anchors": {
            "earlier_inventory": {"path": str(earlier_inventory_path), "sha256": sha256_file(earlier_inventory_path)},
            "completed_targeted_stage_a_lock": {
                "path": str(targeted_stage_a_lock_path), "sha256": POWERED_TARGETED_STAGE_A_LOCK_SHA256,
            },
            "completed_targeted_outcome": prior_outcome,
            "failed_stage_a_qc_v1": {"path": str(failed_v1_root), "sha256": POWERED_FAILED_DRAWS["v1"]["tree_sha256"]},
            "failed_stage_a_qc_v2": {"path": str(failed_v2_root), "sha256": POWERED_FAILED_DRAWS["v2"]["tree_sha256"]},
        },
        "entries": entries,
    }
    require_new(output)
    write_json_atomic(output, inventory, mode=0o444)
    verify_prior_inventory(output)
    return inventory


def prepare_inventory(stage_a_lock_path: Path, overlap_audit_path: Path, output: Path) -> dict[str, Any]:
    stage_a_lock_path, overlap_audit_path = stage_a_lock_path.resolve(), overlap_audit_path.resolve()
    lock, audit = load_json(stage_a_lock_path), load_json(overlap_audit_path)
    if lock.get("stage") != "A":
        raise RuntimeError("completed panel Stage-A lock is not sealed")
    locked_audit_sha = lock.get("artifact_hashes", {}).get("manifests/overlap_audit.json")
    if not locked_audit_sha or sha256_file(overlap_audit_path) != locked_audit_sha:
        raise RuntimeError("completed overlap audit is not the artifact bound by its Stage-A lock")
    provenance = audit.get("prior_manifest_provenance", [])
    if not audit.get("passed") or audit.get("prior_manifest_count") != 155 or len(provenance) != 155:
        raise RuntimeError("completed overlap audit does not contain the exact passing 155-manifest provenance")

    entries: list[dict[str, Any]] = []
    for source in provenance:
        path, count = _verified_manifest(source.get("path", ""), source.get("sha256", ""), "completed audit provenance")
        entries.append({
            "ordinal": len(entries), "group": "completed-panel-prior-provenance",
            "path": str(path), "sha256": source["sha256"], "record_count": count,
            "completed_audit_digest_contributions": {
                key: source.get(key) for key in
                ("new_full120_digests", "new_audit_prefix_digests", "new_legacy_digests")
            },
        })

    pairs = lock.get("pairs", [])
    if tuple(pair.get("pair_id") for pair in pairs) != EXPECTED_COMPLETED_PAIRS:
        raise RuntimeError("completed Stage-A lock does not contain the exact six panel pairs")
    completed_records = 0
    for pair in pairs:
        pair_id, manifest_path = pair["pair_id"], Path(pair["manifest"])
        expected = pair.get("manifest_sha256")
        locked = lock.get("artifact_hashes", {}).get(f"manifests/{manifest_path.name}")
        if expected != locked:
            raise RuntimeError(f"completed manifest hashes disagree inside Stage-A lock: {pair_id}")
        path, count = _verified_manifest(str(manifest_path), expected, f"completed panel manifest {pair_id}")
        if count != 750:
            raise RuntimeError(f"completed panel manifest is not exactly 750 records: {pair_id}")
        completed_records += count
        entries.append({"ordinal": len(entries), "group": "completed-panel-manifest",
                        "pair_id": pair_id, "path": str(path), "sha256": expected, "record_count": count})

    paths = [entry["path"] for entry in entries]
    if len(entries) != 161 or len(set(paths)) != 161 or len(set((entry["path"], entry["sha256"]) for entry in entries)) != 161:
        raise RuntimeError("combined prior inventory is not exactly 161 distinct path/hash entries")
    if completed_records != 4500:
        raise RuntimeError("completed panel manifests do not total exactly 4,500 records")
    inventory = {
        "schema_version": 1, "stage": "frozen-prior-inventory",
        "prior_manifest_count": 161, "completed_audit_provenance_count": 155,
        "completed_panel_manifest_count": 6, "completed_panel_record_count": completed_records,
        "anchors": {
            "completed_stage_a_lock": {"path": str(stage_a_lock_path), "sha256": sha256_file(stage_a_lock_path)},
            "completed_overlap_audit": {"path": str(overlap_audit_path), "sha256": sha256_file(overlap_audit_path)},
        },
        "entries": entries,
    }
    require_new(output)
    write_json_atomic(output, inventory, mode=0o444)
    verify_prior_inventory(output)
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-stage-a-lock", type=Path)
    parser.add_argument("--completed-overlap-audit", type=Path)
    parser.add_argument("--earlier-inventory", type=Path)
    parser.add_argument("--targeted-stage-a-lock", type=Path)
    parser.add_argument("--failed-stage-a-qc-v1-root", type=Path)
    parser.add_argument("--failed-stage-a-qc-v2-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    powered_args = (args.earlier_inventory, args.targeted_stage_a_lock,
                    args.failed_stage_a_qc_v1_root, args.failed_stage_a_qc_v2_root)
    legacy_args = (args.completed_stage_a_lock, args.completed_overlap_audit)
    if all(powered_args) and not any(legacy_args):
        inventory = prepare_powered_inventory(*powered_args, args.output.resolve())
    elif all(legacy_args) and not any(powered_args):
        inventory = prepare_inventory(*legacy_args, args.output.resolve())
    else:
        parser.error("provide exactly the legacy inputs or all four powered-inventory inputs")
    print(f"PRIOR_INVENTORY_FROZEN {args.output} entries={len(inventory['entries'])} sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
