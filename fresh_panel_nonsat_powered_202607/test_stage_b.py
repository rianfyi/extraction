"""Focused unit tests for the registered all-cell Stage-B firewall."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

PANEL = Path(__file__).parent
sys.path.insert(0, str(PANEL))

from common import sha256_file, sha256_tree, write_json_atomic  # noqa: E402
from forecast_stage_b import (  # noqa: E402
    _save_teacher_forced_logits,
    confirmatory_records,
    stage_b_code_hashes,
    summarize,
    verify_stage_s,
)
from freeze_level_selection import _require_finite_stage_s_result  # noqa: E402
from seal_stage_b import _require_forecast  # noqa: E402


SETS = ("A", "B", "holdout")
WEIGHTS = [round(n / 10, 1) for n in range(1, 10)]


def records(per_role: int, partition: str = "confirm") -> list[dict[str, str]]:
    return [{"set": set_name, "partition": partition, "gid": f"{set_name}-{number:03d}"}
            for set_name in SETS for number in range(per_role)]


def raw_scores(per_role: int) -> dict:
    # Deterministic, valid-length arrays are enough to exercise every registered
    # forecast baseline without loading a model.
    raw = {"record_ids": {}, "full_logit_nll": {}, "endpoint_nll_a": {},
           "endpoint_nll_b": {}, "tf_all_margin_positive": {}}
    for set_name in SETS:
        offset = 0.0 if set_name == "A" else (0.5 if set_name == "B" else 2.0)
        raw["record_ids"][set_name] = [f"{set_name}-{i:03d}" for i in range(per_role)]
        raw["endpoint_nll_a"][set_name] = [offset + i / 10000 for i in range(per_role)]
        raw["endpoint_nll_b"][set_name] = [offset + 0.2 + i / 10000 for i in range(per_role)]
        raw["full_logit_nll"][set_name] = {str(w): [offset + w / 100 + i / 10000 for i in range(per_role)] for w in WEIGHTS}
        raw["tf_all_margin_positive"][set_name] = {str(w): [float(i % 2 == 0) for i in range(per_role)] for w in WEIGHTS}
    return raw


class StageBTests(unittest.TestCase):
    def test_stage_s_nonfinite_scores_are_rejected_before_sealing(self) -> None:
        result = {
            "a_auc": 0.8, "b_auc": 0.5, "a_minus_b": 0.3,
            "record_scores": {
                "endpoint_nll_a": {"A": [0.0, 1.0], "holdout": [1.0, 2.0]},
                "endpoint_nll_b": {"A": [0.0, 1.0], "holdout": [1.0, 2.0]},
            },
        }
        _require_finite_stage_s_result(result, 2, Path("stage_s.json"))
        result["a_minus_b"] = 0.4
        with self.assertRaisesRegex(RuntimeError, "inconsistent a_minus_b"):
            _require_finite_stage_s_result(result, 2, Path("stage_s.json"))
        result["a_minus_b"] = 0.3
        result["record_scores"]["endpoint_nll_b"]["holdout"][1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "invalid endpoint_nll_b/holdout"):
            _require_finite_stage_s_result(result, 2, Path("stage_s.json"))

    def test_confirmatory_partition_is_exactly_250_each(self) -> None:
        all_records = records(100, "screen") + records(250, "confirm")
        selected = confirmatory_records(all_records, 250)
        self.assertEqual(len(selected), 750)
        self.assertEqual({row["partition"] for row in selected}, {"confirm"})
        self.assertEqual({row["set"] for row in selected}, set(SETS))
        with self.assertRaisesRegex(RuntimeError, "exactly 250"):
            confirmatory_records(records(249), 250)

    def test_logit_deposit_is_continuation_only_and_full_vocab(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            logits_a = torch.arange(2 * 9 * 4, dtype=torch.float32).reshape(2, 9, 4)
            logits_b = logits_a + 1000
            _save_teacher_forced_logits(
                out, 0, [{"gid": "a", "set": "A"}, {"gid": "h", "set": "holdout"}],
                logits_a, logits_b,
                [[9, 8, 7, 6, 5], [1, 2, 3, 4, 5, 6]], [2, 3],
            )
            stored = torch.load(out / "chunk_0000.pt", weights_only=True)
            self.assertEqual(stored["parent_a_logits"].shape, (2, 3, 4))
            self.assertEqual(stored["parent_b_logits"].shape, (2, 3, 4))
            self.assertTrue(torch.equal(stored["parent_a_logits"][0], logits_a[0, 1:4]))
            self.assertTrue(torch.equal(stored["continuation_target_ids"][1], torch.tensor([4, 5, 6])))
            self.assertTrue(stored["continuation_mask"].all())
            self.assertEqual(stored["partitions"], ["confirm", "confirm"])
            self.assertEqual(stored["logit_scope"], "teacher_forced_full_vocabulary_first_64_continuation_tokens")
            with self.assertRaisesRegex(RuntimeError, "continuation length"):
                _save_teacher_forced_logits(out, 1, [{"gid": "x", "set": "A"}],
                                             torch.zeros(1, 66, 4), torch.zeros(1, 66, 4),
                                             [list(range(66))], [1])

    def test_summary_has_full_logit_and_all_three_registered_baselines(self) -> None:
        curves, eligibility, detail = summarize(raw_scores(250), WEIGHTS)
        self.assertEqual(set(curves), {"A", "B"})
        self.assertEqual(len(curves["A"]), 9)
        first = curves["A"][0]
        self.assertEqual(first["fixed_ceiling_auc"], 1.0)
        self.assertIn("scalar_endpoint_nll_auc", first)
        self.assertIn("endpoint_auc_interpolation", first)
        self.assertEqual(len(detail["record_scores"]["holdout"]["full_logit_nll"]["0.9"]), 250)
        self.assertEqual(eligibility["a_minus_b"], 0.0)

    def test_stage_s_requires_exact_all_cell_deposit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cells = [{"cell_id": f"p{p}_r{repeat}", "pair_id": f"p{p}", "repeat": repeat}
                     for p in range(12) for repeat in (1, 2, 4)]
            index = {"level_cells": cells, "pairs": [{"pair_id": f"p{p}"} for p in range(12)]}
            stage_s = root / "stage_s"; stage_s.mkdir()
            results = {cell["cell_id"]: {"cell_id": cell["cell_id"], "repeat": cell["repeat"], "stage_a_lock_sha256": "stage-a",
                                           "a_auc": 0.8, "b_auc": 0.5} for cell in cells}
            deposit = {"stage": "S-screening-deposit", "stage_a_lock_sha256": "stage-a",
                       "all_cells": results,
                       "score_files": {},
                       "selected": {f"p{p}": {"cell_id": f"p{p}_r1", "repeat": 1, "screen_admissible": True} for p in range(12)}}
            deposit_path = stage_s / "stage_s_scores.json"; write_json_atomic(deposit_path, deposit)
            for cell in cells:
                artifact = stage_s / f"{cell['cell_id']}.screen.json"
                write_json_atomic(artifact, deposit["all_cells"][cell["cell_id"]])
                deposit["score_files"][cell["cell_id"]] = {"path": str(artifact), "sha256": sha256_file(artifact)}
            write_json_atomic(deposit_path, deposit)
            write_json_atomic(stage_s / "stage_s_lock.json", {
                "stage": "S-sealed", "stage_a_lock_sha256": "stage-a", "scores_path": str(deposit_path),
                "scores_sha256": sha256_file(deposit_path),
            })
            lock, loaded = verify_stage_s(root, index, "stage-a")
            self.assertEqual(lock["stage"], "S-sealed")
            self.assertEqual(len(loaded["all_cells"]), 36)
            deposit["all_cells"].pop("p0_r1")
            write_json_atomic(deposit_path, deposit)
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                verify_stage_s(root, index, "stage-a")
            write_json_atomic(stage_s / "stage_s_lock.json", {
                "stage": "S-sealed", "stage_a_lock_sha256": "stage-a", "scores_path": str(deposit_path),
                "scores_sha256": sha256_file(deposit_path),
            })
            with self.assertRaisesRegex(RuntimeError, "does not cover"):
                verify_stage_s(root, index, "stage-a")

    def test_seal_validation_binds_checkpoint_manifest_and_per_record_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root, parent_a, parent_b = Path(temp), Path(temp) / "a", Path(temp) / "b"
            parent_a.mkdir(); parent_b.mkdir()
            (parent_a / "config.json").write_text('{"vocab_size": 4}', encoding="utf-8")
            (parent_b / "config.json").write_text('{"vocab_size": 4}', encoding="utf-8")
            manifest = root / "manifest.json"; write_json_atomic(manifest, records(250))
            logits = root / "logits"; logits.mkdir()
            confirm = records(250)
            _save_teacher_forced_logits(
                logits, 0, confirm,
                torch.zeros((len(confirm), 2, 4)), torch.ones((len(confirm), 2, 4)),
                [[0, 1] for _ in confirm], [1 for _ in confirm],
            )
            cell = {"cell_id": "pair_r1", "pair_id": "pair", "family": "family", "repeat": 1,
                    "manifest": str(manifest), "parent_A": str(parent_a), "parent_B": str(parent_b)}
            curves, eligibility, detail = summarize(raw_scores(250), WEIGHTS)
            code_hashes = stage_b_code_hashes(PANEL)
            forecast = {
                "schema_version": 2, "stage": "B-confirmatory-endpoint-forecast",
                **{key: cell[key] for key in ("cell_id", "pair_id", "family", "repeat")},
                "stage_a_lock_sha256": "a", "stage_s_lock_sha256": "s", "stage_s_scores_sha256": "scores",
                "panel_spec_sha256": sha256_file(PANEL / "panel_spec.json"), "code_hashes": code_hashes,
                "manifest": str(manifest), "manifest_sha256": sha256_file(manifest),
                "parent_checkpoint_sha256": {"A": sha256_tree(parent_a), "B": sha256_tree(parent_b)},
                "tokenizer_checkpoint": str(parent_a),
                "endpoint_logit_dir": str(logits), "endpoint_logit_sha256": sha256_tree(logits),
                "endpoint_logit_scope": "teacher_forced_full_vocabulary_first_64_continuation_tokens",
                "confirmatory_counts": {name: 250 for name in SETS}, "weights_on_b": WEIGHTS,
                "baselines": ["scalar_endpoint_nll", "endpoint_auc_interpolation", "fixed_ceiling_1"],
                "curves": curves, "eligibility": eligibility, **detail,
            }
            parent_hashes = {"A": sha256_tree(parent_a), "B": sha256_tree(parent_b)}
            _require_forecast(forecast, cell, root, PANEL, "a", "s", "scores", parent_hashes, WEIGHTS, 250, code_hashes)
            forecast["manifest_sha256"] = "bad"
            with self.assertRaisesRegex(RuntimeError, "manifest changed"):
                _require_forecast(forecast, cell, root, PANEL, "a", "s", "scores", parent_hashes, WEIGHTS, 250, code_hashes)
            forecast["manifest_sha256"] = sha256_file(manifest)
            forecast["record_scores"]["A"]["ids"][0] = "screening-id"
            with self.assertRaisesRegex(RuntimeError, "invalid A record IDs"):
                _require_forecast(forecast, cell, root, PANEL, "a", "s", "scores", parent_hashes, WEIGHTS, 250, code_hashes)
            forecast["record_scores"]["A"]["ids"][0] = "A-000"
            payload_path = logits / "chunk_0000.pt"
            payload = torch.load(payload_path, weights_only=True)
            payload["parent_a_logits"][0, 0, 0] = float("nan")
            torch.save(payload, payload_path)
            forecast["endpoint_logit_sha256"] = sha256_tree(logits)
            with self.assertRaisesRegex(RuntimeError, "tensor shape/content invalid"):
                _require_forecast(forecast, cell, root, PANEL, "a", "s", "scores", parent_hashes, WEIGHTS, 250, code_hashes)


if __name__ == "__main__":
    unittest.main()
