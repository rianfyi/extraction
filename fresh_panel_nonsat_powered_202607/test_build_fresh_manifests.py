from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from build_fresh_manifests import canonical_words, main as build_main, prior_digests
from common import load_json, sha256_file, text_digest


class PriorCanonicalizationTest(unittest.TestCase):
    def test_long_text_is_truncated_identically_to_fresh_documents(self) -> None:
        words = [f"w{i}" for i in range(228)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.jsonl"
            path.write_text(json.dumps({"text": " ".join(words)}) + "\n", encoding="utf-8")
            full, prefixes, legacy, provenance = prior_digests([path], 120, 30)
        self.assertIn(text_digest(" ".join(words[:120])), full)
        self.assertIn(text_digest(" ".join(words[:30])), prefixes)
        self.assertFalse(legacy)
        self.assertEqual(len(provenance), 1)

    def test_prefix_secret_and_digest_only_fallbacks_are_retained(self) -> None:
        prefix = " ".join(f"p{i}" for i in range(10))
        secret = " ".join(f"s{i}" for i in range(20))
        legacy_digest = "a" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.jsonl"
            rows = [
                {"prefix": prefix, "secret": secret},
                {"doc_sha256": legacy_digest},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            full, prefixes, legacy, _ = prior_digests([path], 120, 30)
        self.assertFalse(full)
        self.assertIn(text_digest(canonical_words(prefix + " " + secret, 30)), prefixes)
        self.assertIn(legacy_digest, legacy)

    def test_combined_text_prefix_and_legacy_digest_row_retains_all_evidence(self) -> None:
        words = [f"w{i}" for i in range(120)]
        legacy_digest = "B" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            path.write_text(json.dumps([{"text": " ".join(words),
                                         "prefix": " ".join(words[:10]),
                                         "secret": " ".join(words[10:30]),
                                         "doc_sha256": legacy_digest}]), encoding="utf-8")
            full, prefixes, legacy, _ = prior_digests([path], 120, 30)
        self.assertIn(text_digest(" ".join(words)), full)
        self.assertIn(text_digest(" ".join(words[:30])), prefixes)
        self.assertIn(legacy_digest.lower(), legacy)

    def test_later_current_prefix_duplicate_is_excluded_before_fixed_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); panel = root / "panel"; panel.mkdir()
            output, source = root / "manifests", root / "source.jsonl"
            spec = {
                "preregistration": {"status": "finalized", "path": "prereg.md",
                                    "checksum_path": "prereg.sha256", "prior_inventory_entry_count": 1},
                "study_id": "tiny", "dataset": {"name": "unused", "config": "unused", "split": "train",
                    "revision": "frozen", "source_text_field": "text", "block_size": 3,
                    "block_starts": [0], "document_words": 6, "minimum_words": 6},
                "panel": {"members_per_source": 1, "holdout_per_pair": 1, "screening_per_role": 0,
                    "confirmatory_per_role": 1, "exposure_repeats": [1], "prefix_words": 2, "secret_words": 2,
                    "families": [{"pair_id": "pair", "family": "family", "base": "base", "revision": "rev",
                                  "corpus_seed": 1, "training_seed": 2}]},
                "forecast": {"weights_on_b": [0.5]}}
            preregistration = panel / "prereg.md"
            preregistration.write_text("finalized tiny preregistration\n", encoding="utf-8")
            spec["preregistration"]["sha256"] = sha256_file(preregistration)
            (panel / "prereg.sha256").write_text(
                f"{sha256_file(preregistration)}  prereg.md\n", encoding="utf-8"
            )
            (panel / "panel_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            rows = [
                {"id": "first", "text": "same prefix a b c d"},
                {"id": "later", "text": "same prefix a b e f"},
                {"id": "second", "text": "unique two a b c d"},
                {"id": "third", "text": "unique three a b c d"},
            ]
            source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            argv = ["build_fresh_manifests.py", "--output", str(output), "--panel-dir", str(panel),
                    "--input-jsonl", str(source), "--allow-no-prior"]
            with mock.patch.object(sys, "argv", argv):
                build_main()
            audit = load_json(output / "overlap_audit.json")
            manifest = load_json(output / "pair.json")
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["source_scan"]["current_audit_prefix_duplicates_excluded_before_index"], 1)
        self.assertEqual(audit["unique_selected_audit_prefixes"], 3)
        self.assertNotIn("later", {row["source_id"] for row in manifest})


if __name__ == "__main__":
    unittest.main()
