from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import merge_audit


def write_rows(path: Path, *, member_loss: float, include_exact: bool) -> None:
    rows = [
        {
            "set": "A",
            "loss": member_loss,
            **({"exact": 0} if include_exact else {}),
        }
        for _ in range(20)
    ]
    rows.extend({"set": "holdout", "loss": 10.0, "exact": 0} for _ in range(100))
    path.write_text(json.dumps({"model": "mock", "rows": rows}))


class MergeAuditTests(unittest.TestCase):
    def test_missing_extraction_is_insufficient_not_clean(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scores.json"
            write_rows(path, member_loss=0.0, include_exact=False)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                false_clear, insufficient = merge_audit.audit(
                    path, ["A"], "loss", 0.02, 0.05
                )
        self.assertFalse(false_clear)
        self.assertTrue(insufficient)
        self.assertIn("INSUFFICIENT DATA", output.getvalue())

    def test_negative_audit_is_inconclusive_not_clear(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scores.json"
            write_rows(path, member_loss=20.0, include_exact=True)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                false_clear, insufficient = merge_audit.audit(
                    path, ["A"], "loss", 0.02, 0.05
                )
        self.assertFalse(false_clear)
        self.assertFalse(insufficient)
        self.assertIn("NO SIGNAL DETECTED / INCONCLUSIVE", output.getvalue())
        self.assertNotIn(" CLEAR", output.getvalue())


if __name__ == "__main__":
    unittest.main()
