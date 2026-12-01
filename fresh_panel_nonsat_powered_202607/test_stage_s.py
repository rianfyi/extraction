from __future__ import annotations

import unittest

from score_exposure_levels import screening_records
from scoring import batches


class _Encoding:
    def __init__(self, ids: list[int]):
        self.input_ids = ids


class BoundaryTokenizer:
    """Mock byte-BPE where a terminal space would create an extra token."""

    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True) -> _Encoding:
        ids = [1] if add_special_tokens else []
        ids.extend(10 + int(word.removeprefix("w")) for word in text.split())
        if text.endswith(" "):
            ids.append(999)
        return _Encoding(ids)


class StageSScopeTests(unittest.TestCase):
    def test_word_11_is_first_continuation_token(self) -> None:
        row = {
            "gid": "boundary",
            "set": "A",
            "prefix": " ".join(f"w{i}" for i in range(1, 11)),
            "secret": " ".join(f"w{i}" for i in range(11, 31)),
        }
        _, _, _, full_ids, prefix_lengths = next(
            batches([row], BoundaryTokenizer(), batch_size=1)
        )
        boundary = prefix_lengths[0]
        self.assertEqual(full_ids[0][boundary], 21)  # token for w11
        self.assertNotEqual(full_ids[0][boundary], 22)  # must not begin at w12

    def test_only_a_and_holdout_screening_rows_are_admitted(self) -> None:
        rows = [
            {"gid": f"{role}_{partition}_{i}", "set": role, "partition": partition}
            for role in ("A", "B", "holdout")
            for partition, count in (("screen", 2), ("confirm", 3))
            for i in range(count)
        ]
        selected = screening_records(rows, per_role=2)
        self.assertEqual(len(selected), 4)
        self.assertEqual({row["set"] for row in selected}, {"A", "holdout"})
        self.assertEqual({row["partition"] for row in selected}, {"screen"})

    def test_wrong_screening_count_fails(self) -> None:
        rows = [
            {"gid": f"A_{i}", "set": "A", "partition": "screen"}
            for i in range(2)
        ] + [
            {"gid": "H_0", "set": "holdout", "partition": "screen"}
        ]
        with self.assertRaisesRegex(RuntimeError, "exactly 2"):
            screening_records(rows, per_role=2)


if __name__ == "__main__":
    unittest.main()
