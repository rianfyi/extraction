"""Focused tests for Stage-C Linear merges and the registered analysis."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analyze_panel import (
    _family_macro,
    auc_lower,
    classify_registered_outcome,
    eligibility_boundary_distances,
    exact_paired_sign_test,
    leave_one_block_out_primary,
    nested_eligible_only_secondary_bootstrap,
    nested_selection_bootstrap,
    observed_non_saturation_support,
    primary_cell_metrics,
    reverse_b_cell_metrics,
    reverse_b_secondary_summary,
)
from common import panel_cardinalities, read_spec, sha256_file, sha256_tree
from evaluate_after_stage_b import (
    confirmatory_records,
    create_stage_c_start_marker,
    linear_merge_state,
    stage_c_marker_path,
    verify_stage_b,
    verify_stage_c_start_marker,
)


WEIGHTS = [0.1, 0.5, 0.9]
REPEATS = [1, 2, 4]
FAMILIES = ["olmo2_1b", "qwen3_17b", "llama32_1b"]


def synthetic_cell(pair_id: str, family: str, repeat: int, n: int = 6) -> dict:
    """Small record-level cell with a selectable screen and eligible confirm endpoints."""
    holdout = np.ones(n)
    screen_zeros = {1: 4, 2: 5, 4: 6}[repeat]
    screen_a = np.asarray([0.0] * screen_zeros + [2.0] * (n - screen_zeros))
    screen_b = np.asarray([0.0] * 3 + [2.0] * (n - 3))
    endpoint_a = np.asarray([0.0] * 5 + [2.0])
    endpoint_b = np.asarray([0.0] * 3 + [2.0] * 3)
    # Actual/full curves are identical; their absolute level varies with weight
    # but their rank order is preserved.
    actual_a = {str(w): endpoint_a + w * 0.01 for w in WEIGHTS}
    actual_h = {str(w): holdout + w * 0.01 for w in WEIGHTS}
    return {
        "cell_id": f"{pair_id}_r{repeat}",
        "pair_id": pair_id,
        "family": family,
        "repeat": repeat,
        "weights": WEIGHTS,
        "screen_ids": {
            "A": [f"{pair_id}_screen_A_{i}" for i in range(n)],
            "holdout": [f"{pair_id}_screen_H_{i}" for i in range(n)],
        },
        "screen_endpoint_a": {"A": screen_a, "holdout": holdout},
        "screen_endpoint_b": {"A": screen_b, "holdout": holdout},
        "confirm_ids": {
            "A": [f"{pair_id}_confirm_A_{i}" for i in range(n)],
            "B": [f"{pair_id}_confirm_B_{i}" for i in range(n)],
            "holdout": [f"{pair_id}_confirm_H_{i}" for i in range(n)],
        },
        "endpoint_a": {"A": endpoint_a, "B": endpoint_b, "holdout": holdout},
        "endpoint_b": {"A": endpoint_b, "B": endpoint_b, "holdout": holdout},
        "full": {
            "A": copy.deepcopy(actual_a),
            "B": {str(w): endpoint_b + w * 0.01 for w in WEIGHTS},
            "holdout": copy.deepcopy(actual_h),
        },
        "actual": {
            "A": copy.deepcopy(actual_a),
            "B": {str(w): endpoint_b + w * 0.01 for w in WEIGHTS},
            "holdout": copy.deepcopy(actual_h),
        },
        "forecast_tf": {str(w): np.zeros(n) for w in WEIGHTS},
        "actual_tf": {str(w): np.zeros(n) for w in WEIGHTS},
    }


def synthetic_blocks() -> list[dict]:
    blocks = []
    for family in FAMILIES:
        for number in range(4):
            pair_id = f"{family}_s{number}"
            blocks.append({
                "pair_id": pair_id,
                "family": family,
                "cells": {
                    repeat: synthetic_cell(pair_id, family, repeat)
                    for repeat in REPEATS
                },
            })
    return blocks


class StageCLinearTests(unittest.TestCase):
    def test_stage_c_started_marker_blocks_retry_and_binds_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cell = {"cell_id": "pair_r1", "pair_id": "pair", "family": "family", "repeat": 1}
            parent_hashes = {"A": "a" * 64, "B": "b" * 64}
            marker, digest = create_stage_c_start_marker(
                root, cell, "1" * 64, "2" * 64, "3" * 64, "4" * 64, parent_hashes
            )
            self.assertEqual(marker, stage_c_marker_path(root, "pair_r1"))
            actual = {
                **cell,
                "stage_a_lock_sha256": "1" * 64,
                "stage_s_lock_sha256": "2" * 64,
                "stage_b_lock_sha256": "3" * 64,
                "manifest_sha256": "4" * 64,
                "parent_checkpoint_sha256": parent_hashes,
                "stage_c_started_marker": {"path": str(marker), "sha256": digest},
            }
            self.assertEqual(verify_stage_c_start_marker(marker, cell, actual), digest)
            with self.assertRaisesRegex(FileExistsError, "retry blocked"):
                create_stage_c_start_marker(
                    root, cell, "1" * 64, "2" * 64, "3" * 64, "4" * 64, parent_hashes
                )
            actual["stage_c_started_marker"]["sha256"] = "bad"
            with self.assertRaisesRegex(RuntimeError, "does not bind"):
                verify_stage_c_start_marker(marker, cell, actual)

    def test_linear_operation_and_base_buffer_fallback(self) -> None:
        base = {
            "floating": torch.tensor([0.0, 10.0], dtype=torch.bfloat16),
            "float32_buffer": torch.tensor([0.0], dtype=torch.float32),
            "buffer": torch.tensor([7], dtype=torch.int64),
        }
        parent_a = {
            "floating": torch.tensor([2.0, 6.0], dtype=torch.bfloat16),
            "float32_buffer": torch.tensor([2.0], dtype=torch.float32),
            "buffer": torch.tensor([8], dtype=torch.int64),
        }
        parent_b = {
            "floating": torch.tensor([6.0, 2.0], dtype=torch.bfloat16),
            "float32_buffer": torch.tensor([6.0], dtype=torch.float32),
            "buffer": torch.tensor([9], dtype=torch.int64),
        }
        merged = linear_merge_state(base, parent_a, parent_b, 0.25)
        np.testing.assert_allclose(merged["floating"].float().numpy(), [3.0, 5.0])
        self.assertEqual(merged["floating"].dtype, torch.bfloat16)
        self.assertEqual(merged["float32_buffer"].dtype, torch.bfloat16)
        self.assertEqual(merged["float32_buffer"].item(), 3.0)
        self.assertEqual(merged["buffer"].item(), 7)
        merged["buffer"][0] = 99
        self.assertEqual(base["buffer"].item(), 7, "non-floating base buffer must be cloned")

    def test_linear_operation_rejects_incompatible_states(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "key sets"):
            linear_merge_state(
                {"x": torch.tensor([1.0])},
                {"x": torch.tensor([1.0])},
                {"y": torch.tensor([1.0])},
                0.5,
            )

    def test_confirmatory_partition_is_exact(self) -> None:
        records = [
            {"gid": f"{role}_{i}", "set": role, "partition": "confirm"}
            for role in ("A", "B", "holdout") for i in range(2)
        ]
        self.assertEqual(len(confirmatory_records(records, 2)), 6)
        bad = records + [{"gid": "unknown", "set": "other", "partition": "confirm"}]
        with self.assertRaisesRegex(RuntimeError, "exactly 2"):
            confirmatory_records(bad, 2)

    def test_stage_b_guard_requires_complete_all_36_seal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "run"
            panel = Path(temporary) / "panel"
            (root / "stage_b").mkdir(parents=True)
            (root / "stage_s").mkdir()
            panel.mkdir()
            spec = read_spec(Path(__file__).parent)
            weights = [0.1, 0.2]
            spec["forecast"]["weights_on_b"] = weights
            (panel / "panel_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            (root / "stage_a_lock.json").write_text("{}\n", encoding="utf-8")
            (root / "stage_s" / "stage_s_lock.json").write_text("{}\n", encoding="utf-8")
            stage_a_sha = sha256_file(root / "stage_a_lock.json")
            stage_s_sha = sha256_file(root / "stage_s" / "stage_s_lock.json")
            expected_cell_count = panel_cardinalities(spec)["cell_count"]
            cells = [{"cell_id": f"cell_{i}"} for i in range(expected_cell_count)]
            expected = {cell["cell_id"] for cell in cells}
            endpoint_dir = root / "stage_b" / "endpoint"
            endpoint_dir.mkdir()
            (endpoint_dir / "chunk.pt").write_bytes(b"prospective logits")
            endpoint_sha = sha256_tree(endpoint_dir)
            forecast = {
                "schema_version": 2,
                "stage": "B-confirmatory-endpoint-forecast",
                "cell_id": "cell_0",
                "stage_a_lock_sha256": stage_a_sha,
                "stage_s_lock_sha256": stage_s_sha,
                "weights_on_b": weights,
                "endpoint_logit_dir": str(endpoint_dir),
                "endpoint_logit_sha256": endpoint_sha,
            }
            forecast_path = root / "stage_b" / "cell_0.forecast.json"
            forecast_path.write_text(json.dumps(forecast), encoding="utf-8")
            forecasts = {
                cell_id: (
                    forecast if cell_id == "cell_0" else {
                        "cell_id": cell_id,
                        "endpoint_logit_dir": str(endpoint_dir),
                        "endpoint_logit_sha256": endpoint_sha,
                    }
                )
                for cell_id in expected
            }
            deposit = {
                "schema_version": 2,
                "stage": "B-prediction-deposit",
                "stage_a_lock_sha256": stage_a_sha,
                "stage_s_lock_sha256": stage_s_sha,
                "stage_s_scores_sha256": "scores",
                "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
                "code_hashes": {},
                "cell_forecasts": forecasts,
            }
            deposit_path = root / "stage_b" / "stage_b_predictions.json"
            deposit_path.write_text(json.dumps(deposit), encoding="utf-8")
            lock = {
                "schema_version": 2,
                "stage": "B-sealed",
                "global_stage_b_seal_complete": True,
                "stage_a_lock_sha256": stage_a_sha,
                "stage_s_lock_sha256": stage_s_sha,
                "stage_s_scores_sha256": "scores",
                "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
                "code_hashes": {},
                "expected_cell_count": expected_cell_count,
                "expected_weights_on_b": weights,
                "cell_files": {
                    cell_id: (
                        {"path": str(forecast_path), "sha256": sha256_file(forecast_path)}
                        if cell_id == "cell_0" else {"path": "sealed", "sha256": "sealed"}
                    )
                    for cell_id in expected
                },
                "manifest_hashes": {cell_id: "sealed" for cell_id in expected},
                "checkpoint_hashes": {cell_id: {"A": "sealed", "B": "sealed"} for cell_id in expected},
                "endpoint_logit_hashes": {
                    cell_id: endpoint_sha
                    for cell_id in expected
                },
                "predictions_path": str(deposit_path),
                "predictions_sha256": sha256_file(deposit_path),
            }
            lock_path = root / "stage_b" / "stage_b_lock.json"
            lock_path.write_text(json.dumps(lock), encoding="utf-8")
            with (
                patch("evaluate_after_stage_b.verify_stage_a", return_value=({}, {"level_cells": cells})),
                patch("evaluate_after_stage_b.verify_stage_s",
                      return_value=({"scores_sha256": "scores"}, {})),
                patch("evaluate_after_stage_b.stage_b_code_hashes", return_value={}),
            ):
                returned_index, _, returned_forecast = verify_stage_b(root, panel, "cell_0")
                self.assertEqual(len(returned_index["level_cells"]), expected_cell_count)
                self.assertEqual(returned_forecast["cell_id"], "cell_0")
                lock["global_stage_b_seal_complete"] = False
                lock_path.write_text(json.dumps(lock), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "complete v2 global seal"):
                    verify_stage_b(root, panel, "cell_0")


class RegisteredAnalysisTests(unittest.TestCase):
    def test_auc_ties_and_primary_baselines(self) -> None:
        self.assertEqual(auc_lower([0.0, 1.0], [1.0, 2.0]), 0.875)
        cell = synthetic_cell("pair", FAMILIES[0], 2)
        metrics = primary_cell_metrics(cell, include_curves=True)
        self.assertTrue(metrics["confirmatory_eligibility"]["eligible"])
        self.assertAlmostEqual(metrics["confirmatory_eligibility"]["parent_a_auc"], 5 / 6)
        self.assertAlmostEqual(metrics["confirmatory_eligibility"]["parent_b_on_a_auc"], 0.5)
        self.assertEqual(metrics["full_logit_auc_mae"], 0.0)
        self.assertEqual(len(metrics["auc_curves"]["actual_auc"]), len(WEIGHTS))

    def test_nested_bootstrap_is_deterministic_fixed_family_and_accounted(self) -> None:
        blocks = synthetic_blocks()
        first = nested_selection_bootstrap(
            blocks, FAMILIES, REPEATS, n_boot=24, seed=20260725
        )
        second = nested_selection_bootstrap(
            blocks, FAMILIES, REPEATS, n_boot=24, seed=20260725
        )
        self.assertEqual(first, second)
        self.assertEqual(first["families_fixed"], FAMILIES)
        self.assertEqual(first["defined_replicates"], 24)
        self.assertTrue(first["all_replicates_defined"])
        self.assertIsNotNone(first["family_macro_full_logit_auc_mae"]["one_sided_upper_95"])
        for family in FAMILIES:
            self.assertEqual(sum(first["selected_repeat_distribution"][family].values()), 96)
        self.assertEqual(sum(first["sampled_block_distribution"].values()), 24 * 12)
        self.assertEqual(first["selected_block_k_distribution"], {"12": 24})
        self.assertFalse(first["weights_resampled"])
        self.assertTrue(first["selector_rerun_each_sampled_block"])

    def test_legacy_eligible_only_secondary_is_conservative_and_non_rescuing(self) -> None:
        blocks = synthetic_blocks()
        secondary = nested_eligible_only_secondary_bootstrap(blocks, FAMILIES, REPEATS, n_boot=16)
        self.assertEqual(secondary["analysis_role"], "secondary_non_rescuing_eligible_only_legacy_repeat")
        self.assertTrue(secondary["may_not_rescue_or_replace_primary"])
        self.assertEqual(secondary["seed"], 20260725)
        self.assertEqual(secondary["replicates"], 16)
        self.assertEqual(secondary["informative_replicates"] + secondary["underinformative_replicates"], 16)

        ineligible = copy.deepcopy(blocks)
        for block in ineligible:
            for cell in block["cells"].values():
                for endpoint in ("endpoint_a", "endpoint_b"):
                    cell[endpoint]["A"] = np.ones(6)
                    cell[endpoint]["holdout"] = np.ones(6)
        conservative = nested_eligible_only_secondary_bootstrap(ineligible, FAMILIES, REPEATS, n_boot=16)
        self.assertEqual(conservative["underinformative_replicates"], 16)
        self.assertIsNone(conservative["family_macro_full_logit_auc_mae"]["one_sided_upper_95"])
        self.assertIn("+infinity", conservative["undefined_replicate_policy"])

    def test_registered_sensitivities_and_reverse_b_are_descriptive_only(self) -> None:
        spec = read_spec(Path(__file__).parent)
        rows = []
        for block in synthetic_blocks():
            metrics = primary_cell_metrics(block["cells"][2])
            rows.append({
                "pair_id": block["pair_id"], "family": block["family"], "repeat": 2,
                **metrics,
                **reverse_b_cell_metrics(block["cells"][2]),
            })
        leave_one_out = leave_one_block_out_primary(rows, FAMILIES)
        self.assertEqual(len(leave_one_out), 12)
        self.assertTrue(all(item["remaining_selected_blocks"] == 11 for item in leave_one_out))
        sign_rows = [dict(row, full_logit_auc_mae=0.01,
                          scalar_endpoint_nll_auc_mae=0.03,
                          endpoint_auc_interpolation_mae=0.04)
                     for row in rows]
        sign = exact_paired_sign_test(sign_rows, "scalar_endpoint_nll_auc_mae")
        self.assertEqual((sign["full_logit_lower_error"], sign["full_logit_higher_error"], sign["ties"]), (12, 0, 0))
        self.assertAlmostEqual(sign["two_sided_exact_p_value"], 2 / (2 ** 12))
        distances = eligibility_boundary_distances(
            rows, spec["forecast"]["confirmatory_non_saturation_support"]
        )
        self.assertEqual(len(distances), 12)
        self.assertTrue(all("minimum_signed_distance" in item for item in distances))
        reverse = reverse_b_secondary_summary(rows, FAMILIES)
        self.assertTrue(reverse["may_not_rescue_or_replace_primary"])
        self.assertEqual(reverse["reverse_b_full_logit_auc_mae"], 0.0)

    def test_outcome_classification_has_three_exclusive_states(self) -> None:
        spec = read_spec(Path(__file__).parent)
        gates = spec["forecast"]["primary_success"]
        rows = []
        for family in FAMILIES:
            for number in range(4):
                rows.append({
                    "pair_id": f"{family}_{number}",
                    "family": family,
                    "full_logit_auc_mae": 0.01,
                    "scalar_endpoint_nll_auc_mae": 0.03,
                    "endpoint_auc_interpolation_mae": 0.04,
                    "fixed_ceiling_auc_mae": 0.20,
                    "confirmatory_eligibility": {
                        "parent_a_auc": 0.8,
                        "parent_b_on_a_auc": 0.5,
                        "a_minus_b": 0.3,
                        "eligible": True,
                    },
                })
        macro = _family_macro(rows, FAMILIES)
        support = observed_non_saturation_support(
            rows, FAMILIES, spec["forecast"]["confirmatory_non_saturation_support"], 4
        )
        bootstrap = {
            "family_macro_full_logit_auc_mae": {"one_sided_upper_95": 0.02},
            "paired_full_minus_baseline": {
                label: {"one_sided_upper_95": -0.005}
                for label in (
                    "scalar_endpoint_nll",
                    "endpoint_auc_interpolation",
                    "fixed_ceiling_1",
                )
            },
        }
        success = classify_registered_outcome(rows, FAMILIES, macro, bootstrap, gates, support, 4)
        self.assertEqual(success["outcome"], "success")

        incomplete_support = observed_non_saturation_support(
            rows[:3], FAMILIES, spec["forecast"]["confirmatory_non_saturation_support"], 4
        )
        incomplete = classify_registered_outcome(
            rows[:3], FAMILIES, _family_macro(rows[:3], FAMILIES), bootstrap, gates,
            incomplete_support, 4
        )
        self.assertEqual(incomplete["outcome"], "underinformative")

        bad_rows = copy.deepcopy(rows)
        for row in bad_rows:
            row["full_logit_auc_mae"] = 0.06
        falsified = classify_registered_outcome(
            bad_rows, FAMILIES, _family_macro(bad_rows, FAMILIES), bootstrap, gates, support, 4
        )
        self.assertEqual(falsified["outcome"], "falsified")


if __name__ == "__main__":
    unittest.main()
