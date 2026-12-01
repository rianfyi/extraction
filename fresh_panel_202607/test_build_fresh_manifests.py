from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_fresh_manifests import canonical_words, prior_digests
from common import text_digest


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


if __name__ == "__main__":
    unittest.main()
