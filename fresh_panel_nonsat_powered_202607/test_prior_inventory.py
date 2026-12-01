"""Focused tests for exact prior-inventory and failed-tree primitives."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import prepare_prior_inventory as inventory_module
from common import sha256_file, write_json_atomic
from freeze_stage_a import checksum_of_checksums
from prepare_prior_inventory import (prepare_inventory, prepare_powered_inventory,
                                     verify_prior_inventory)


class PriorInventoryTest(unittest.TestCase):
    def test_exact_155_plus_six_inventory_allows_duplicate_content_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); prior_dir = root / "prior"; completed_dir = root / "completed"
            prior_dir.mkdir(); completed_dir.mkdir()
            provenance = []
            for number in range(155):
                path = prior_dir / f"prior_{number:03d}.json"
                # The first two intentionally share content and therefore a
                # digest, while their exact paths/path-hash pairs stay unique.
                value = 0 if number < 2 else number
                path.write_text(json.dumps([{"text": f"prior record {value}"}]), encoding="utf-8")
                provenance.append({"path": str(path), "sha256": sha256_file(path),
                                   "new_full120_digests": "1", "new_audit_prefix_digests": "1",
                                   "new_legacy_digests": "0"})
            pair_ids = ("olmo2_1b_s40", "olmo2_1b_s41", "qwen3_17b_s42",
                        "qwen3_17b_s43", "llama32_1b_s44", "llama32_1b_s45")
            pairs, artifacts = [], {}
            for pair_id in pair_ids:
                path = completed_dir / f"{pair_id}.json"
                path.write_text(json.dumps([{"gid": f"{pair_id}-{i}"} for i in range(750)]), encoding="utf-8")
                digest = sha256_file(path)
                pairs.append({"pair_id": pair_id, "manifest": str(path), "manifest_sha256": digest})
                artifacts[f"manifests/{path.name}"] = digest
            audit_path = root / "overlap_audit.json"
            write_json_atomic(audit_path, {"passed": True, "prior_manifest_count": 155,
                                           "prior_manifest_provenance": provenance})
            artifacts["manifests/overlap_audit.json"] = sha256_file(audit_path)
            lock_path = root / "stage_a_lock.json"
            write_json_atomic(lock_path, {"stage": "A", "artifact_hashes": artifacts, "pairs": pairs})
            output = root / "prior_inventory.json"
            inventory = prepare_inventory(lock_path, audit_path, output)
            verified = verify_prior_inventory(output)
            self.assertEqual(len(inventory["entries"]), 161)
            self.assertEqual(verified["completed_panel_record_count"], 4500)
            self.assertEqual(inventory["entries"][0]["sha256"], inventory["entries"][1]["sha256"])
            Path(inventory["entries"][2]["path"]).write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                verify_prior_inventory(output)

    def test_checksum_of_checksums_matches_frozen_shell_canonicalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "sub").mkdir()
            (root / "a.txt").write_bytes(b"a")
            (root / "sub" / "b.txt").write_bytes(b"b")
            self.assertEqual(checksum_of_checksums(root),
                             "5a48988b08ce3cd596384d0880be9ffd70c3c8dddf2cad277be6aff114623e36")

    def test_powered_inventory_requires_exact_161_plus_six_plus_twelve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier = root / "earlier.json"
            earlier_entries = []
            for number in range(161):
                path = root / f"earlier_{number:03d}.json"
                path.write_text(json.dumps([{"pair_id": f"earlier_{number}", "text": str(number)}]), encoding="utf-8")
                earlier_entries.append({"ordinal": number, "path": str(path), "sha256": sha256_file(path),
                                        "record_count": 1, "group": "earlier-inventory"})
            # Provide a minimal valid legacy inventory only through a mock: the
            # powered builder's exact 161-entry import is exercised separately
            # from legacy anchoring in the prior test above.
            targeted_dir = root / "targeted"; targeted_dir.mkdir()
            pairs = []
            for number in range(6):
                pair_id = f"targeted_{number}"
                path = targeted_dir / f"{pair_id}.json"
                path.write_text(json.dumps([{"pair_id": pair_id, "text": pair_id}]), encoding="utf-8")
                pairs.append({"pair_id": pair_id, "manifest": str(path), "manifest_sha256": sha256_file(path)})
            targeted_lock = root / "targeted_stage_a_lock.json"
            write_json_atomic(targeted_lock, {"stage": "A", "pairs": pairs})
            # Six arbitrary pairs and two arbitrary six-manifest directories
            # must never be promoted to the 179-entry prior inventory.
            write_json_atomic(earlier, {"schema_version": 1, "stage": "frozen-prior-inventory", "entries": earlier_entries})
            with (
                mock.patch.object(inventory_module, "POWERED_EARLIER_INVENTORY_SHA256", sha256_file(earlier)),
                mock.patch("prepare_prior_inventory.verify_prior_inventory", return_value={"entries": earlier_entries}),
            ):
                with self.assertRaisesRegex(RuntimeError, "registered completed lock"):
                    prepare_powered_inventory(earlier, targeted_lock, root / "failed_v1", root / "failed_v2", root / "powered.json")


if __name__ == "__main__":
    unittest.main()
