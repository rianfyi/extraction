"""Stage B: all-cell, confirmatory endpoint-only forecasts.

This executable deliberately has no base-checkpoint or parameter-merge code.
It may only load the two already-trained endpoint parents after Stage A and the
all-cell Stage-S deposit have been verified.  Each invocation forecasts exactly
one exposure cell and deposits the teacher-forced full-vocabulary endpoint
logits needed to reproduce its registered predictions.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (cell_by_index, confirm_eligible, load_json, read_spec, require_new, selection_rule,
                    sha256_file, sha256_tree, verify_hash, write_json_atomic)
from scoring import auc_lower, batches, tpr_at_one_percent
from verify_stage_a import verify_stage_a


STAGE_B_CODE_FILES = (
    "common.py",
    "scoring.py",
    "verify_stage_a.py",
    "score_exposure_levels.py",
    "freeze_level_selection.py",
    "forecast_stage_b.py",
    "seal_stage_b.py",
    "forecast_stage_b.sh",
)
SETS = ("A", "B", "holdout")


def stage_b_code_hashes(panel_dir: Path) -> dict[str, str]:
    """Hash every source that defines the Stage-B firewall and forecast."""
    return {name: sha256_file(panel_dir / name) for name in STAGE_B_CODE_FILES}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--cell-index", type=int, required=True,
                        help="immutable zero-based index into every frozen exposure cell")
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("FORECAST_BATCH", "2")))
    return parser.parse_args()


def verify_stage_s(root: Path, index: dict[str, Any], stage_a_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Require an intact all-cell Stage-S deposit before confirmation."""
    lock_path = root / "stage_s" / "stage_s_lock.json"
    if not lock_path.is_file():
        raise RuntimeError("STAGE_B_BLOCKED: immutable Stage-S lock is missing")
    lock = load_json(lock_path)
    if lock.get("stage") != "S-sealed":
        raise RuntimeError("STAGE_B_BLOCKED: Stage-S lock is not sealed")
    if lock.get("stage_a_lock_sha256") != stage_a_sha256:
        raise RuntimeError("STAGE_B_BLOCKED: Stage-S lock derives from another Stage-A lock")
    scores_path = Path(lock.get("scores_path", ""))
    if not scores_path.is_file():
        raise RuntimeError("STAGE_B_BLOCKED: Stage-S score deposit is missing")
    verify_hash(scores_path, lock["scores_sha256"], "Stage-S score deposit")
    scores = load_json(scores_path)
    expected = {cell["cell_id"] for cell in index["level_cells"]}
    if (scores.get("stage") != "S-screening-deposit" or
            scores.get("stage_a_lock_sha256") != stage_a_sha256 or
            set(scores.get("all_cells", {})) != expected or
            set(scores.get("score_files", {})) != expected or
            set(scores.get("selected", {})) != {pair["pair_id"] for pair in index["pairs"]}):
        raise RuntimeError("STAGE_B_BLOCKED: Stage-S deposit does not cover every frozen cell")
    for cell in index["level_cells"]:
        cell_id = cell["cell_id"]
        result, score_file = scores["all_cells"][cell_id], scores["score_files"][cell_id]
        path = Path(score_file.get("path", ""))
        if (not path.is_file() or sha256_file(path) != score_file.get("sha256") or
                load_json(path) != result or
                result.get("cell_id") != cell_id or result.get("repeat") != cell["repeat"] or
                result.get("stage_a_lock_sha256") != stage_a_sha256):
            raise RuntimeError(f"STAGE_B_BLOCKED: invalid Stage-S artifact for {cell_id}")
    for pair in index["pairs"]:
        pair_cells = [cell for cell in index["level_cells"] if cell["pair_id"] == pair["pair_id"]]
        repeats = sorted(cell["repeat"] for cell in pair_cells)
        chosen_repeat, admissible = selection_rule(
            {cell["repeat"]: {"a_auc": scores["all_cells"][cell["cell_id"]]["a_auc"],
                              "b_auc": scores["all_cells"][cell["cell_id"]]["b_auc"]}
             for cell in pair_cells}, repeats)
        expected_choice = next(cell for cell in pair_cells if cell["repeat"] == chosen_repeat)
        chosen = scores["selected"][pair["pair_id"]]
        if (chosen.get("cell_id") != expected_choice["cell_id"] or chosen.get("repeat") != chosen_repeat or
                chosen.get("screen_admissible") is not admissible):
            raise RuntimeError(f"STAGE_B_BLOCKED: Stage-S selection is not the frozen deterministic rule for {pair['pair_id']}")
    return lock, scores


def confirmatory_records(records: list[dict[str, Any]], per_role: int) -> list[dict[str, Any]]:
    """Return only the registered per-role A, B, and holdout confirmation records."""
    by_set = {set_name: [r for r in records if r.get("set") == set_name and r.get("partition") == "confirm"]
              for set_name in SETS}
    if set(by_set) != set(SETS) or any(len(by_set[name]) != per_role for name in SETS):
        counts = {name: len(values) for name, values in by_set.items()}
        raise RuntimeError(f"Stage B requires exactly {per_role} confirmatory records per role, got {counts}")
    gids = [row.get("gid") for rows in by_set.values() for row in rows]
    if any(not gid for gid in gids) or len(gids) != len(set(gids)):
        raise RuntimeError("confirmatory record IDs are missing or duplicated")
    # Manifest order is already deterministic, but explicitly retain its order
    # for a later joint-within-record bootstrap.  Do not silently admit a
    # fourth set or an unregistered extra confirmatory record.
    selected = [row for row in records if row.get("partition") == "confirm"]
    if len(selected) != 3 * per_role or any(row.get("set") not in SETS for row in selected):
        raise RuntimeError("confirmatory manifest contains records outside the registered A/B/holdout partition")
    return selected


def _save_teacher_forced_logits(logit_dir: Path, chunk_number: int, chunk: list[dict[str, Any]],
                                logits_a: torch.Tensor, logits_b: torch.Tensor,
                                full_ids: list[list[int]], prefix_lengths: list[int]) -> None:
    """Persist only first-64 teacher-forced continuation positions, full vocab."""
    continuation_lengths = [len(full) - prefix for full, prefix in zip(full_ids, prefix_lengths)]
    if not continuation_lengths or min(continuation_lengths) < 1 or max(continuation_lengths) > 64:
        raise RuntimeError("invalid continuation length while depositing Stage-B logits")
    batch_size, width = len(chunk), max(continuation_lengths)
    vocab = logits_a.shape[-1]
    if logits_b.shape[-1] != vocab:
        raise RuntimeError("endpoint parents use incompatible vocabularies")
    parent_a = torch.zeros((batch_size, width, vocab), dtype=logits_a.dtype, device="cpu")
    parent_b = torch.zeros((batch_size, width, vocab), dtype=logits_b.dtype, device="cpu")
    targets = torch.zeros((batch_size, width), dtype=torch.long)
    mask = torch.zeros((batch_size, width), dtype=torch.bool)
    for i, (full, prefix_len, length) in enumerate(zip(full_ids, prefix_lengths, continuation_lengths)):
        # logit t predicts token t + 1, so prefix_len - 1 predicts the first
        # continuation token.  The batch constructor already caps this at 64.
        parent_a[i, :length].copy_(logits_a[i, prefix_len - 1:prefix_len - 1 + length].detach().cpu())
        parent_b[i, :length].copy_(logits_b[i, prefix_len - 1:prefix_len - 1 + length].detach().cpu())
        targets[i, :length] = torch.tensor(full[prefix_len:], dtype=torch.long)
        mask[i, :length] = True
    torch.save({
        "schema_version": 2,
        "logit_scope": "teacher_forced_full_vocabulary_first_64_continuation_tokens",
        "gids": [row["gid"] for row in chunk],
        "sets": [row["set"] for row in chunk],
        "partitions": [row.get("partition", "confirm") for row in chunk],
        "continuation_target_ids": targets,
        "continuation_mask": mask,
        "parent_a_logits": parent_a,
        "parent_b_logits": parent_b,
    }, logit_dir / f"chunk_{chunk_number:04d}.pt")


@torch.no_grad()
def endpoint_forecast(model_a: Any, model_b: Any, tokenizer: Any, records: list[dict[str, Any]],
                      weights: list[float], batch_size: int, logit_dir: Path) -> dict[str, Any]:
    """Transport endpoint logits; no actual target-model logit is ever queried."""
    full = {name: {str(w): [] for w in weights} for name in SETS}
    extraction = {name: {str(w): [] for w in weights} for name in SETS}
    endpoint_a = {name: [] for name in SETS}
    endpoint_b = {name: [] for name in SETS}
    record_ids = {name: [] for name in SETS}
    device = model_a.get_input_embeddings().weight.device
    for chunk_number, (chunk, ids, attn, full_ids, prefix_lengths) in enumerate(batches(records, tokenizer, batch_size)):
        ids, attn = ids.to(device), attn.to(device)
        logits_a = model_a(ids, attention_mask=attn).logits
        logits_b = model_b(ids, attention_mask=attn).logits
        _save_teacher_forced_logits(logit_dir, chunk_number, chunk, logits_a, logits_b, full_ids, prefix_lengths)
        for row_number, (row, token_ids, prefix_len) in enumerate(zip(chunk, full_ids, prefix_lengths)):
            targets = torch.tensor(token_ids[prefix_len:], device=device)
            za = logits_a[row_number, prefix_len - 1:prefix_len - 1 + len(targets)].float()
            zb = logits_b[row_number, prefix_len - 1:prefix_len - 1 + len(targets)].float()

            def nll(logits: torch.Tensor) -> float:
                return float((torch.logsumexp(logits, -1) - logits.gather(1, targets[:, None]).squeeze(1)).mean())

            set_name = row["set"]
            record_ids[set_name].append(row["gid"])
            endpoint_a[set_name].append(nll(za))
            endpoint_b[set_name].append(nll(zb))
            for weight in weights:
                key, transported = str(weight), (1.0 - weight) * za + weight * zb
                full[set_name][key].append(nll(transported))
                correct = transported.gather(1, targets[:, None]).squeeze(1)
                alternatives = transported.clone()
                alternatives.scatter_(1, targets[:, None], float("-inf"))
                extraction[set_name][key].append(float(bool(torch.all(correct > alternatives.max(-1).values))))
    return {"record_ids": record_ids, "full_logit_nll": full,
            "endpoint_nll_a": endpoint_a, "endpoint_nll_b": endpoint_b,
            "tf_all_margin_positive": extraction}


def _curve_for_member_set(raw: dict[str, Any], member_set: str, weights: list[float]) -> list[dict[str, float]]:
    parent_a_auc = auc_lower(raw["endpoint_nll_a"][member_set], raw["endpoint_nll_a"]["holdout"])
    parent_b_auc = auc_lower(raw["endpoint_nll_b"][member_set], raw["endpoint_nll_b"]["holdout"])
    result = []
    for weight in weights:
        key = str(weight)
        scalar_member = [(1.0 - weight) * a + weight * b
                         for a, b in zip(raw["endpoint_nll_a"][member_set], raw["endpoint_nll_b"][member_set])]
        scalar_holdout = [(1.0 - weight) * a + weight * b
                          for a, b in zip(raw["endpoint_nll_a"]["holdout"], raw["endpoint_nll_b"]["holdout"])]
        result.append({
            "weight_on_b": weight,
            "forecast_auc": auc_lower(raw["full_logit_nll"][member_set][key], raw["full_logit_nll"]["holdout"][key]),
            "forecast_tpr_1pct": tpr_at_one_percent(raw["full_logit_nll"][member_set][key], raw["full_logit_nll"]["holdout"][key]),
            "scalar_endpoint_nll_auc": auc_lower(scalar_member, scalar_holdout),
            "endpoint_auc_interpolation": (1.0 - weight) * parent_a_auc + weight * parent_b_auc,
            "fixed_ceiling_auc": 1.0,
            "forecast_tf_all_margin_positive": float(np.mean(raw["tf_all_margin_positive"][member_set][key])),
            "n_member": len(raw["full_logit_nll"][member_set][key]),
            "n_holdout": len(raw["full_logit_nll"]["holdout"][key]),
        })
    return result


def summarize(raw: dict[str, Any], weights: list[float]) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any], dict[str, Any]]:
    """Produce registered A predictions plus B-side utility and bootstrap inputs."""
    endpoints = {
        "A": {"parent_a_auc": auc_lower(raw["endpoint_nll_a"]["A"], raw["endpoint_nll_a"]["holdout"]),
              "parent_b_auc": auc_lower(raw["endpoint_nll_b"]["A"], raw["endpoint_nll_b"]["holdout"])},
        "B": {"parent_a_auc": auc_lower(raw["endpoint_nll_a"]["B"], raw["endpoint_nll_a"]["holdout"]),
              "parent_b_auc": auc_lower(raw["endpoint_nll_b"]["B"], raw["endpoint_nll_b"]["holdout"])},
    }
    a = endpoints["A"]
    eligibility = {"parent_a_auc": a["parent_a_auc"], "parent_b_on_a_auc": a["parent_b_auc"],
                   "a_minus_b": a["parent_a_auc"] - a["parent_b_auc"],
                   "eligible": confirm_eligible(a["parent_a_auc"], a["parent_b_auc"])}
    record_scores = {
        set_name: {"ids": raw["record_ids"][set_name],
                   "full_logit_nll": raw["full_logit_nll"][set_name],
                   "scalar_nll_a": raw["endpoint_nll_a"][set_name],
                   "scalar_nll_b": raw["endpoint_nll_b"][set_name],
                   "tf_all_margin_positive": raw["tf_all_margin_positive"][set_name]}
        for set_name in SETS
    }
    return {"A": _curve_for_member_set(raw, "A", weights), "B": _curve_for_member_set(raw, "B", weights)}, eligibility, {"endpoints": endpoints, "record_scores": record_scores}


def main() -> None:
    args = parse_args()
    root, panel_dir = args.run_root.resolve(), Path(__file__).parent.resolve()
    stage_a, index = verify_stage_a(root, panel_dir)
    stage_a_sha256 = sha256_file(root / "stage_a_lock.json")
    stage_s, stage_s_scores = verify_stage_s(root, index, stage_a_sha256)
    spec, cell = read_spec(panel_dir), cell_by_index(index, args.cell_index)
    expected_cell = next((c for c in spec["panel"]["families"] if c["pair_id"] == cell["pair_id"]), None)
    if expected_cell is None or cell["repeat"] not in spec["panel"]["exposure_repeats"]:
        raise RuntimeError("Stage-A cell is outside the frozen non-saturated specification")

    out = root / "stage_b" / f"{cell['cell_id']}.forecast.json"
    logit_dir = root / "stage_b" / "endpoint_logits" / cell["cell_id"]
    require_new(out)
    require_new(logit_dir)
    records = confirmatory_records(load_json(cell["manifest"]), spec["panel"]["confirmatory_per_role"])
    weights = spec["forecast"]["weights_on_b"]
    parent_a, parent_b = Path(cell["parent_A"]), Path(cell["parent_B"])
    if not (parent_a / "config.json").is_file() or not (parent_b / "config.json").is_file():
        raise FileNotFoundError("parent checkpoint incomplete")
    parent_hashes = {"A": sha256_tree(parent_a), "B": sha256_tree(parent_b)}
    if stage_s_scores["all_cells"][cell["cell_id"]].get("parent_checkpoint_sha256") != parent_hashes:
        raise RuntimeError("STAGE_B_BLOCKED: parent endpoints differ from their sealed Stage-S artifacts")

    # All filesystem/protocol gates have passed.  Only endpoint parents are
    # permitted below this line; this file contains no base or merge operation.
    model_a = AutoModelForCausalLM.from_pretrained(parent_a, torch_dtype="auto", trust_remote_code=True).to("cuda").eval()
    model_b = AutoModelForCausalLM.from_pretrained(parent_b, torch_dtype="auto", trust_remote_code=True).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(parent_a, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    logit_dir.mkdir(parents=True)
    raw = endpoint_forecast(model_a, model_b, tokenizer, records, weights, args.batch_size, logit_dir)
    curves, eligibility, detail = summarize(raw, weights)
    result = {
        "schema_version": 2,
        "stage": "B-confirmatory-endpoint-forecast",
        "cell_id": cell["cell_id"], "pair_id": cell["pair_id"], "family": cell["family"], "repeat": cell["repeat"],
        "stage_a_lock_sha256": stage_a_sha256,
        "stage_s_lock_sha256": sha256_file(root / "stage_s" / "stage_s_lock.json"),
        "stage_s_scores_sha256": stage_s["scores_sha256"],
        "panel_spec_sha256": sha256_file(panel_dir / "panel_spec.json"),
        "code_hashes": stage_b_code_hashes(panel_dir),
        "manifest": str(cell["manifest"]), "manifest_sha256": sha256_file(cell["manifest"]),
        "parent_checkpoint_sha256": parent_hashes,
        "endpoint_logit_dir": str(logit_dir), "endpoint_logit_sha256": sha256_tree(logit_dir),
        "endpoint_logit_scope": "teacher_forced_full_vocabulary_first_64_continuation_tokens",
        "tokenizer_checkpoint": str(parent_a),
        "confirmatory_counts": {set_name: len(detail["record_scores"][set_name]["ids"]) for set_name in SETS},
        "weights_on_b": weights,
        "method": "endpoint_only_full_logit_transport_no_target_merge",
        "baselines": ["scalar_endpoint_nll", "endpoint_auc_interpolation", "fixed_ceiling_1"],
        "curves": curves, "eligibility": eligibility, **detail,
    }
    write_json_atomic(out, result, mode=0o444)
    print(f"STAGE_B_CELL_FORECAST {out} sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
