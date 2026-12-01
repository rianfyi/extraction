"""Regression tests for the powered panel's spec-derived workload."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from common import panel_cardinalities, read_spec, require_finalized_preregistration
from freeze_stage_a import _verify_prior_outcome


PANEL = Path(__file__).parent


class PoweredPanelCardinalityTests(unittest.TestCase):
    def test_exact_planned_12_blocks_36_cells_72_parents_and_324_merges(self) -> None:
        spec = read_spec(PANEL)
        counts = panel_cardinalities(spec)
        self.assertEqual(counts["pair_count"], 12)
        self.assertEqual(counts["blocks_by_family"], {
            "olmo2_1b": 4,
            "qwen3_17b": 4,
            "llama32_1b": 4,
        })
        self.assertEqual(counts["cell_count"], 36)
        self.assertEqual(counts["parent_count"], 72)
        self.assertEqual(counts["actual_merge_count"], 324)
        self.assertEqual(spec["forecast"]["primary_success"]["bootstrap_replicates"], 20000)
        self.assertEqual(spec["forecast"]["primary_success"]["bootstrap_seed"], 20260726)
        self.assertEqual(spec["forecast"]["primary_success"]["bootstrap_quantile_method"], "higher")
        self.assertEqual(spec["forecast"]["primary_success"]["required_selected_blocks"], 12)
        self.assertEqual(spec["forecast"]["confirmatory_non_saturation_support"]["minimum_selected_blocks_per_family"], 3)

    @unittest.skipUnless(os.environ.get("PANEL_REFERENCE_ROOT"),
                         "requires the non-redistributed historical reference archive")
    def test_authoritative_preregistration_is_finalized_and_hashed(self) -> None:
        spec = read_spec(PANEL)
        _, record = require_finalized_preregistration(PANEL, spec)
        self.assertEqual(record["sha256"], "c7de1ea701463555299e0461cea04e798500452124c485eed2788cca90df4514")
        self.assertEqual(record["prior_inventory_entry_count"], 179)

    @unittest.skipUnless(os.environ.get("PANEL_REFERENCE_ROOT"),
                         "requires the non-redistributed historical reference archive")
    def test_prior_falsified_outcome_is_bound_as_nonpooled_evidence(self) -> None:
        outcome = _verify_prior_outcome(PANEL, read_spec(PANEL))
        self.assertEqual(outcome["classification"], "falsified")
        self.assertEqual(outcome["sha256"], "3187771c8f5ad6b0aa316b22744bfd0283ccb18ffc908eedc0ea875a31a3abf3")


if __name__ == "__main__":
    unittest.main()
