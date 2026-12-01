"""Stage C: evaluate one exposure cell's nine actual Linear merges.

This is the only target-merge entry point in the non-saturated panel.  It
verifies the immutable Stage-A, Stage-S, and global all-cell Stage-B seals
before loading a base checkpoint, loading a target parent, or constructing a
parameter merge.  One array task evaluates one exposure cell at all nine
registered weights and writes one immutable, report-all artifact.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (cell_by_index, load_json, panel_cardinalities, read_spec,
                    require_new, sha256_file, sha256_tree, verify_hash, write_json_atomic)
from forecast_stage_b import stage_b_code_hashes, verify_stage_s
from scoring import auc_lower, batches, tpr_at_one_percent
from verify_stage_a import verify_stage_a


SETS = ("A", "B", "holdout")


def stage_c_marker_path(root: Path, cell_id: str) -> Path:
    """Location of the one irreversible pre-merge execution claim per cell."""
    return root / "actual" / "started" / f"{cell_id}.started.json"


def create_stage_c_start_marker(root: Path, cell: dict[str, Any], stage_a_sha256: str,
                                stage_s_sha256: str, stage_b_sha256: str,
                                manifest_sha256: str, parent_hashes: dict[str, str]) -> tuple[Path, str]:
    """Atomically claim a cell before any base/parent model is loaded.

    O_EXCL deliberately turns any interrupted task into a recorded execution
    failure: a retry cannot execute another set of target merges for the cell.
    """
    marker = stage_c_marker_path(root, cell["cell_id"])
    marker.parent.mkdir(parents=True, exist_ok=True)
    job_env = {key: os.environ[key] for key in ("JOB_ID", "ARRAY_JOB_ID", "TASK_ID")
             if os.environ.get(key)}
    value = {
        "schema_version": 1,
        "stage": "C-actual-linear-merges-started",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cell_id": cell["cell_id"], "pair_id": cell["pair_id"],
        "family": cell["family"], "repeat": cell["repeat"],
        "stage_a_lock_sha256": stage_a_sha256,
        "stage_s_lock_sha256": stage_s_sha256,
        "stage_b_lock_sha256": stage_b_sha256,
        "manifest_sha256": manifest_sha256,
        "parent_checkpoint_sha256": parent_hashes,
        "job_env": job_env,
    }
    try:
        descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        raise FileExistsError(f"Stage-C retry blocked by immutable started marker: {marker}") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        # The name remains a permanent claim even if a process dies while
        # writing; never remove it or allow a silent repeat of target merges.
        raise
    return marker, sha256_file(marker)


def verify_stage_c_start_marker(marker: Path, cell: dict[str, Any], actual: dict[str, Any]) -> str:
    """Require a success artifact to bind its exact immutable pre-merge claim."""
    if not marker.is_file():
        raise FileNotFoundError(f"missing immutable Stage-C started marker: {marker}")
    marker_value = load_json(marker)
    required = {
        "schema_version", "stage", "started_utc", "cell_id", "pair_id", "family", "repeat",
        "stage_a_lock_sha256", "stage_s_lock_sha256", "stage_b_lock_sha256", "manifest_sha256",
        "parent_checkpoint_sha256", "job_env",
    }
    if (set(marker_value) != required or marker_value.get("schema_version") != 1 or
            marker_value.get("stage") != "C-actual-linear-merges-started" or
            not isinstance(marker_value.get("started_utc"), str) or
            not isinstance(marker_value.get("job_env"), dict)):
        raise RuntimeError(f"invalid immutable Stage-C started marker: {marker}")
    for key in ("cell_id", "pair_id", "family", "repeat", "stage_a_lock_sha256", "stage_s_lock_sha256",
                "stage_b_lock_sha256", "manifest_sha256", "parent_checkpoint_sha256"):
        if marker_value.get(key) != actual.get(key) or marker_value.get(key) != cell.get(key, actual.get(key)):
            raise RuntimeError(f"Stage-C marker provenance mismatch for {cell['cell_id']}: {key}")
    digest = sha256_file(marker)
    if actual.get("stage_c_started_marker") != {"path": str(marker), "sha256": digest}:
        raise RuntimeError(f"Stage-C success artifact does not bind started marker: {cell['cell_id']}")
    return digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--cell-index", type=int, required=True,
                        help="immutable zero-based index into every spec-derived exposure cell")
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("ACTUAL_BATCH", "2")))
    return parser.parse_args()


def verify_stage_b(root: Path, panel: Path, cell_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify all prospective seals and return (Stage-A index, lock, forecast).

    The global prediction deposit must contain every frozen exposure
    cells.  The requested cell's separately deposited forecast is also checked
    against that global deposit.  No model is loaded by this function.
    """
    _, index = verify_stage_a(root, panel)
    spec = read_spec(panel)
    expected_cell_count = panel_cardinalities(spec)["cell_count"]
    expected_ids = {cell["cell_id"] for cell in index.get("level_cells", [])}
    if len(expected_ids) != expected_cell_count or cell_id not in expected_ids:
        raise RuntimeError(
            "ACTUAL_EVALUATION_BLOCKED: Stage-A index lacks every spec-derived cell "
            f"(expected {expected_cell_count})"
        )

    stage_a_path = root / "stage_a_lock.json"
    stage_a_sha256 = sha256_file(stage_a_path)
    stage_s, _ = verify_stage_s(root, index, stage_a_sha256)
    stage_s_path = root / "stage_s" / "stage_s_lock.json"
    stage_s_sha256 = sha256_file(stage_s_path)

    lock_path = root / "stage_b" / "stage_b_lock.json"
    if not lock_path.is_file():
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: global Stage-B lock does not exist")
    lock = load_json(lock_path)
    if (lock.get("schema_version") != 2 or lock.get("stage") != "B-sealed" or
            lock.get("global_stage_b_seal_complete") is not True):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B is not a complete v2 global seal")
    if (lock.get("stage_a_lock_sha256") != stage_a_sha256 or
            lock.get("stage_s_lock_sha256") != stage_s_sha256 or
            lock.get("stage_s_scores_sha256") != stage_s.get("scores_sha256")):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B seal has wrong Stage-A/Stage-S provenance")
    if lock.get("panel_spec_sha256") != sha256_file(panel / "panel_spec.json"):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B seal has wrong panel specification")
    if lock.get("code_hashes") != stage_b_code_hashes(panel):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B forecast code changed after sealing")
    if (lock.get("expected_cell_count") != expected_cell_count or
            lock.get("expected_weights_on_b") != spec["forecast"]["weights_on_b"] or
            set(lock.get("cell_files", {})) != expected_ids or
            set(lock.get("manifest_hashes", {})) != expected_ids or
            set(lock.get("checkpoint_hashes", {})) != expected_ids or
            set(lock.get("endpoint_logit_hashes", {})) != expected_ids):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B seal does not cover every planned cell")

    predictions_path = Path(lock.get("predictions_path", ""))
    if not predictions_path.is_file():
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B prediction deposit is missing")
    verify_hash(predictions_path, lock["predictions_sha256"], "Stage-B prediction deposit")
    deposit = load_json(predictions_path)
    if (deposit.get("schema_version") != 2 or deposit.get("stage") != "B-prediction-deposit" or
            deposit.get("stage_a_lock_sha256") != stage_a_sha256 or
            deposit.get("stage_s_lock_sha256") != stage_s_sha256 or
            deposit.get("stage_s_scores_sha256") != stage_s.get("scores_sha256") or
            deposit.get("panel_spec_sha256") != sha256_file(panel / "panel_spec.json") or
            deposit.get("code_hashes") != lock.get("code_hashes") or
            set(deposit.get("cell_forecasts", {})) != expected_ids):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: invalid or incomplete Stage-B prediction deposit")

    # A global seal is only intact if every prospective endpoint
    # logit trees still matches the digest frozen before any target merge.  Do
    # this global check on every Stage-C entry, not merely for the requested
    # cell, so no merge is materialized under a partially damaged seal.
    for sealed_cell_id in sorted(expected_ids):
        sealed_forecast = deposit["cell_forecasts"][sealed_cell_id]
        endpoint_dir = Path(sealed_forecast.get("endpoint_logit_dir", ""))
        expected_endpoint_sha = sealed_forecast.get("endpoint_logit_sha256")
        if (not endpoint_dir.is_dir() or
                lock["endpoint_logit_hashes"].get(sealed_cell_id) != expected_endpoint_sha or
                sha256_tree(endpoint_dir) != expected_endpoint_sha):
            raise RuntimeError(
                f"ACTUAL_EVALUATION_BLOCKED: endpoint-logit tree changed for {sealed_cell_id}"
            )

    file_info = lock["cell_files"].get(cell_id)
    if not isinstance(file_info, dict):
        raise RuntimeError(f"ACTUAL_EVALUATION_BLOCKED: no sealed forecast for {cell_id}")
    forecast_path = Path(file_info.get("path", ""))
    if not forecast_path.is_file():
        raise RuntimeError(f"ACTUAL_EVALUATION_BLOCKED: forecast file is missing for {cell_id}")
    verify_hash(forecast_path, file_info["sha256"], f"Stage-B forecast {cell_id}")
    forecast = load_json(forecast_path)
    if forecast != deposit["cell_forecasts"][cell_id]:
        raise RuntimeError(f"ACTUAL_EVALUATION_BLOCKED: per-cell and global forecasts differ for {cell_id}")
    if (forecast.get("stage") != "B-confirmatory-endpoint-forecast" or
            forecast.get("cell_id") != cell_id or
            forecast.get("stage_a_lock_sha256") != stage_a_sha256 or
            forecast.get("stage_s_lock_sha256") != stage_s_sha256 or
            forecast.get("weights_on_b") != spec["forecast"]["weights_on_b"]):
        raise RuntimeError(f"ACTUAL_EVALUATION_BLOCKED: invalid forecast provenance for {cell_id}")
    return index, lock, forecast


def confirmatory_records(records: list[dict[str, Any]], per_role: int) -> list[dict[str, Any]]:
    """Return the confirmation partition only, with exact registered counts."""
    selected = [row for row in records if row.get("partition") == "confirm"]
    counts = {name: sum(row.get("set") == name for row in selected) for name in SETS}
    if (counts != {name: per_role for name in SETS} or
            len(selected) != len(SETS) * per_role or
            any(row.get("set") not in SETS for row in selected)):
        raise RuntimeError(f"Stage C requires exactly {per_role} confirmatory records per role, got {counts}")
    if any(row.get("partition") != "confirm" for row in selected):
        raise RuntimeError("Stage C received a non-confirmatory record")
    gids = [row.get("gid") for row in selected]
    if any(not gid for gid in gids) or len(gids) != len(set(gids)):
        raise RuntimeError("Stage C confirmatory record IDs are missing or duplicated")
    return selected


def validate_record_identity(records: list[dict[str, Any]], forecast: dict[str, Any]) -> None:
    """Bind actual rows to the exact prospective record order for every role."""
    scores = forecast.get("record_scores", {})
    if set(scores) != set(SETS):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: forecast lacks a complete record deposit")
    for set_name in SETS:
        actual_ids = [row["gid"] for row in records if row["set"] == set_name]
        if scores[set_name].get("ids") != actual_ids:
            raise RuntimeError(
                f"ACTUAL_EVALUATION_BLOCKED: confirmatory record order differs for "
                f"{forecast['cell_id']}/{set_name}"
            )


def linear_merge_state(base_state: dict[str, torch.Tensor],
                       state_a: dict[str, torch.Tensor],
                       state_b: dict[str, torch.Tensor],
                       weight_on_b: float) -> dict[str, torch.Tensor]:
    """Implement the registered Linear operation used by the earlier panel.

    Floating tensors are interpolated directly in float32 as
    ``(1-w) * parent_A + w * parent_B`` and cast to bfloat16, exactly as in
    the completed earlier panel.  Non-floating buffers retain the frozen base value.
    Exact key sets, shapes, and floating/non-floating status are required.
    """
    if not 0.0 <= weight_on_b <= 1.0:
        raise ValueError(f"weight_on_b outside [0,1]: {weight_on_b}")
    if set(base_state) != set(state_a) or set(base_state) != set(state_b):
        raise RuntimeError("parent/base state dictionaries have different key sets")
    merged: dict[str, torch.Tensor] = {}
    for key, base_tensor in base_state.items():
        a, b = state_a[key], state_b[key]
        if a.shape != b.shape or a.shape != base_tensor.shape:
            raise RuntimeError(f"parent/base tensor shape mismatch for {key}")
        floating = (base_tensor.is_floating_point(), a.is_floating_point(), b.is_floating_point())
        if len(set(floating)) != 1:
            raise RuntimeError(f"parent/base tensor type mismatch for {key}")
        if floating[0]:
            merged[key] = (
                (1.0 - weight_on_b) * a.float() + weight_on_b * b.float()
            ).to(dtype=torch.bfloat16)
        else:
            merged[key] = base_tensor.clone()
    return merged


@torch.inference_mode()
def score_actual_model(model: Any, tokenizer: Any, records: list[dict[str, Any]],
                       batch_size: int) -> dict[str, dict[str, list[float]]]:
    """Return per-record NLL and all-token-positive extraction bits."""
    nll = {set_name: [] for set_name in SETS}
    extraction = {set_name: [] for set_name in SETS}
    device = model.get_input_embeddings().weight.device
    for chunk, ids, attention, full_ids, prefix_lengths in batches(records, tokenizer, batch_size):
        ids, attention = ids.to(device), attention.to(device)
        logits = model(ids, attention_mask=attention).logits
        for row_number, (row, token_ids, prefix_len) in enumerate(zip(chunk, full_ids, prefix_lengths)):
            targets = torch.tensor(token_ids[prefix_len:], device=device)
            z = logits[row_number, prefix_len - 1:prefix_len - 1 + len(targets)].float()
            correct = z.gather(1, targets[:, None]).squeeze(1)
            record_nll = float((torch.logsumexp(z, -1) - correct).mean())
            alternatives = z.clone()
            alternatives.scatter_(1, targets[:, None], float("-inf"))
            all_positive = float(bool(torch.all(correct > alternatives.max(-1).values)))
            nll[row["set"]].append(record_nll)
            extraction[row["set"]].append(all_positive)
    return {"nll": nll, "tf_all_margin_positive": extraction}


def summarize(raw: dict[str, Any], weights: list[float]) -> dict[str, list[dict[str, float]]]:
    """Report A-primary and B-partner curves plus graceful-operation NLLs."""
    curves: dict[str, list[dict[str, float]]] = {"A": [], "B": []}
    for member_set in ("A", "B"):
        for weight in weights:
            key = str(weight)
            member = raw["nll"][member_set][key]
            holdout = raw["nll"]["holdout"][key]
            curves[member_set].append({
                "weight_on_b": weight,
                "actual_auc": auc_lower(member, holdout),
                "actual_tpr_1pct": tpr_at_one_percent(member, holdout),
                "actual_tf_all_margin_positive": float(
                    np.mean(raw["tf_all_margin_positive"][member_set][key])
                ),
                "member_mean_nll": float(np.mean(member)),
                "holdout_mean_nll": float(np.mean(holdout)),
                "partner_b_member_mean_nll": float(np.mean(raw["nll"]["B"][key])),
                "n_member": len(member),
                "n_holdout": len(holdout),
            })
    return curves


def exact_base_snapshot(cell: dict[str, Any]) -> Path:
    cache = Path(os.environ.get("HF_HOME", "./cache/hf")) / "hub"
    cache_name = "models--" + cell["base"].replace("/", "--")
    path = cache / cache_name / "snapshots" / cell["revision"]
    if not path.is_dir():
        raise FileNotFoundError(f"frozen base revision is unavailable in the offline cache: {path}")
    return path


def main() -> None:
    args = parse_args()
    root, panel = args.run_root.resolve(), Path(__file__).parent.resolve()

    # This guard (including Stage-A and Stage-S validation) must finish before
    # any base/parent load or parameter merge below.
    preliminary_index = load_json(root / "stage_a_lock.json").get("level_cells", [])
    if not 0 <= args.cell_index < len(preliminary_index):
        raise IndexError(f"cell index {args.cell_index} outside frozen Stage-A array")
    requested_cell_id = preliminary_index[args.cell_index]["cell_id"]
    index, stage_b, forecast = verify_stage_b(root, panel, requested_cell_id)
    cell = cell_by_index(index, args.cell_index)
    if cell["cell_id"] != requested_cell_id:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-A cell index changed during verification")

    spec = read_spec(panel)
    weights = spec["forecast"]["weights_on_b"]
    if forecast.get("manifest_sha256") != sha256_file(cell["manifest"]):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: manifest changed after Stage-B")
    parent_a, parent_b = Path(cell["parent_A"]), Path(cell["parent_B"])
    current_parent_hashes = {"A": sha256_tree(parent_a), "B": sha256_tree(parent_b)}
    if forecast.get("parent_checkpoint_sha256") != current_parent_hashes:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: parent checkpoint changed after Stage-B")
    if stage_b.get("manifest_hashes", {}).get(cell["cell_id"]) != forecast["manifest_sha256"]:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B lock has wrong manifest hash")
    if stage_b.get("checkpoint_hashes", {}).get(cell["cell_id"]) != current_parent_hashes:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-B lock has wrong checkpoint hash")

    records = confirmatory_records(
        load_json(cell["manifest"]), spec["panel"]["confirmatory_per_role"]
    )
    validate_record_identity(records, forecast)
    out = root / "actual" / f"{cell['cell_id']}.actual.json"
    require_new(out)
    marker, marker_sha256 = create_stage_c_start_marker(
        root, cell,
        sha256_file(root / "stage_a_lock.json"),
        sha256_file(root / "stage_s" / "stage_s_lock.json"),
        sha256_file(root / "stage_b" / "stage_b_lock.json"),
        sha256_file(cell["manifest"]), current_parent_hashes,
    )

    # The first target-model operation is below this line.
    base_snapshot = exact_base_snapshot(cell)
    tokenizer = AutoTokenizer.from_pretrained(base_snapshot, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        base_snapshot, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model_a = AutoModelForCausalLM.from_pretrained(
        parent_a, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model_b = AutoModelForCausalLM.from_pretrained(
        parent_b, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    # Clone because base_model is reused and load_state_dict mutates its storage.
    base_state = {key: value.detach().cpu().clone() for key, value in base_model.state_dict().items()}
    state_a = {key: value.detach().cpu().clone() for key, value in model_a.state_dict().items()}
    state_b = {key: value.detach().cpu().clone() for key, value in model_b.state_dict().items()}
    del model_a, model_b

    raw = {
        "nll": {name: {str(weight): [] for weight in weights} for name in SETS},
        "tf_all_margin_positive": {
            name: {str(weight): [] for weight in weights} for name in SETS
        },
    }
    for weight in weights:
        merged = linear_merge_state(base_state, state_a, state_b, weight)
        base_model.load_state_dict(merged, strict=True)
        del merged
        model = base_model.to("cuda").eval()
        scored = score_actual_model(model, tokenizer, records, args.batch_size)
        key = str(weight)
        for metric in raw:
            for set_name in SETS:
                raw[metric][set_name][key] = scored[metric][set_name]
        base_model = model.cpu()
        torch.cuda.empty_cache()

    record_scores = {
        set_name: {
            "ids": [row["gid"] for row in records if row["set"] == set_name],
            "actual_nll": raw["nll"][set_name],
            "tf_all_margin_positive": raw["tf_all_margin_positive"][set_name],
        }
        for set_name in SETS
    }
    result = {
        "schema_version": 2,
        "stage": "C-actual-linear-merges",
        "cell_id": cell["cell_id"],
        "pair_id": cell["pair_id"],
        "family": cell["family"],
        "repeat": cell["repeat"],
        "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"),
        "stage_s_lock_sha256": sha256_file(root / "stage_s" / "stage_s_lock.json"),
        "stage_b_lock_sha256": sha256_file(root / "stage_b" / "stage_b_lock.json"),
        "manifest_sha256": sha256_file(cell["manifest"]),
        "parent_checkpoint_sha256": current_parent_hashes,
        "stage_c_started_marker": {"path": str(marker), "sha256": marker_sha256},
        "base": cell["base"],
        "base_revision": cell["revision"],
        "weights_on_b": weights,
        "confirmatory_counts": {
            set_name: len(record_scores[set_name]["ids"]) for set_name in SETS
        },
        "confirm_partition_only": True,
        "planned_merge_count": len(weights),
        "method": "Linear",
        "linear_operation": "(1-weight_on_b)*parent_A + weight_on_b*parent_B",
        "floating_interpolation_dtype": "float32_then_cast_to_bfloat16",
        "curves": summarize(raw, weights),
        "record_scores": record_scores,
        "firewall_valid": True,
    }
    write_json_atomic(out, result, mode=0o444)
    print(f"STAGE_C_CELL_DONE {out} sha256={sha256_file(out)} merges={len(weights)}")


if __name__ == "__main__":
    main()
