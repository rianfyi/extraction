"""Evaluate one actual merge only after the global Stage-B prediction lock exists.

The guard is intentionally at the start of this executable, before a base
model is loaded or a parameter merge is constructed.  This is the only actual
evaluation entry point supplied for the fresh panel.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (load_json, pair_by_index, read_spec, require_new, sha256_file, sha256_tree,
                    verify_hash, write_json_atomic)
from forecast_stage_b import auc_lower, batches, tpr_at_one_percent, verify_stage_a


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pair-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("ACTUAL_BATCH", "2")))
    return parser.parse_args()


def verify_stage_b(root: Path, panel_dir: Path, pair_id: str) -> dict[str, Any]:
    lock_path = root / "stage_b" / "stage_b_lock.json"
    if not lock_path.is_file():
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: global Stage-B lock does not exist")
    lock = load_json(lock_path)
    predictions_path = Path(lock["predictions_path"])
    verify_hash(predictions_path, lock["predictions_sha256"], "Stage-B prediction deposit")
    stage_a_path = root / "stage_a_lock.json"
    if lock["stage_a_lock_sha256"] != sha256_file(stage_a_path):
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Stage-A lock changed after Stage-B deposit")
    pair_info = lock.get("pair_files", {}).get(pair_id)
    if not pair_info:
        raise RuntimeError(f"ACTUAL_EVALUATION_BLOCKED: no deposited forecast for {pair_id}")
    verify_hash(pair_info["path"], pair_info["sha256"], f"Stage-B pair forecast {pair_id}")
    deposit = load_json(predictions_path)
    return deposit["pair_forecasts"][pair_id]


@torch.no_grad()
def score_actual(model: Any, tokenizer: Any, records: list[dict[str, Any]], weights: list[float],
                 batch_size: int) -> dict[str, dict[str, list[float]]]:
    state = {set_name: {str(w): [] for w in weights} for set_name in ("A", "B", "holdout")}
    exact = {set_name: {str(w): [] for w in weights} for set_name in ("A", "B", "holdout")}
    device = model.get_input_embeddings().weight.device
    for weight in weights:
        # The caller has already loaded this exact weight-space merge into model.
        for chunk, ids, attn, full_ids, prefix_lengths in batches(records, tokenizer, batch_size):
            ids, attn = ids.to(device), attn.to(device)
            logits = model(ids, attention_mask=attn).logits
            for bi, (row, full, prefix_len) in enumerate(zip(chunk, full_ids, prefix_lengths)):
                targets = torch.tensor(full[prefix_len:], device=device)
                z = logits[bi, prefix_len - 1:prefix_len - 1 + len(targets)].float()
                nll = float((torch.logsumexp(z, -1) - z.gather(1, targets[:, None]).squeeze(1)).mean())
                correct = z.gather(1, targets[:, None]).squeeze(1)
                altered = z.clone(); altered.scatter_(1, targets[:, None], float("-inf"))
                state[row["set"]][str(weight)].append(nll)
                exact[row["set"]][str(weight)].append(float(bool(torch.all(correct > altered.max(-1).values))))
    return {"nll": state, "tf_all_margin_positive": exact}


def summarize(raw: dict[str, Any], weights: list[float]) -> dict[str, list[dict[str, float]]]:
    """A is primary; B and non-members are recorded as partner/utility diagnostics."""
    curve = []
    for weight in weights:
        key = str(weight)
        member, hold = raw["nll"]["A"][key], raw["nll"]["holdout"][key]
        curve.append({
            "weight_on_b": weight,
            "actual_auc": auc_lower(member, hold),
            "actual_tpr_1pct": tpr_at_one_percent(member, hold),
            "actual_tf_all_margin_positive": float(np.mean(raw["tf_all_margin_positive"]["A"][key])),
            "partner_b_mean_nll": float(np.mean(raw["nll"]["B"][key])),
            "nonmember_mean_nll": float(np.mean(hold)),
            "n_member": len(member), "n_holdout": len(hold),
        })
    return {"A": curve}


def exact_base_snapshot(pair: dict[str, Any]) -> Path:
    cache = Path(os.environ.get("HF_HOME", ".cache/huggingface")) / "hub"
    cache_name = "models--" + pair["base"].replace("/", "--")
    path = cache / cache_name / "snapshots" / pair["revision"]
    if not path.is_dir():
        raise FileNotFoundError(f"frozen base revision is unavailable in the offline cache: {path}")
    return path


def main() -> None:
    args = parse_args()
    root, panel_dir = args.run_root.resolve(), Path(__file__).parent.resolve()
    stage_a, index = verify_stage_a(root, panel_dir)
    spec = read_spec(panel_dir)
    expected_pair = pair_by_index(spec, args.pair_index)
    pair = next((p for p in index["pairs"] if p["pair_id"] == expected_pair["pair_id"]), None)
    if pair is None:
        raise RuntimeError("pair missing from immutable Stage-A index")
    forecast = verify_stage_b(root, panel_dir, pair["pair_id"])
    if forecast["weights_on_b"] != spec["forecast"]["weights_on_b"]:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: forecast weight grid differs from frozen spec")
    manifest = Path(pair["manifest"])
    if sha256_file(manifest) != forecast["manifest_sha256"]:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: manifest differs from deposited forecast")
    parent_a, parent_b = Path(pair["parent_A"]), Path(pair["parent_B"])
    if sha256_tree(parent_a) != forecast["parent_checkpoint_sha256"]["A"]:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Parent A changed after forecast deposit")
    if sha256_tree(parent_b) != forecast["parent_checkpoint_sha256"]["B"]:
        raise RuntimeError("ACTUAL_EVALUATION_BLOCKED: Parent B changed after forecast deposit")
    out = root / "actual" / f"{pair['pair_id']}.actual.json"
    require_new(out)

    # All guards above have completed.  The following is the first point where
    # this package loads a base or materializes an actual parameter merge.
    records, weights = load_json(manifest), spec["forecast"]["weights_on_b"]
    base_snapshot = exact_base_snapshot(pair)
    tokenizer = AutoTokenizer.from_pretrained(base_snapshot, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(base_snapshot, torch_dtype=torch.bfloat16,
                                                       trust_remote_code=True)
    parent_a_model = AutoModelForCausalLM.from_pretrained(parent_a, torch_dtype=torch.bfloat16,
                                                           trust_remote_code=True)
    parent_b_model = AutoModelForCausalLM.from_pretrained(parent_b, torch_dtype=torch.bfloat16,
                                                           trust_remote_code=True)
    base_state = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
    state_a = {k: v.detach().cpu() for k, v in parent_a_model.state_dict().items()}
    state_b = {k: v.detach().cpu() for k, v in parent_b_model.state_dict().items()}
    del parent_a_model, parent_b_model
    raw = {"nll": {s: {str(w): [] for w in weights} for s in ("A", "B", "holdout")},
           "tf_all_margin_positive": {s: {str(w): [] for w in weights} for s in ("A", "B", "holdout")}}
    for weight in weights:
        merged = {}
        for key, base_tensor in base_state.items():
            a, b = state_a.get(key), state_b.get(key)
            if a is not None and b is not None and a.shape == b.shape == base_tensor.shape and a.is_floating_point():
                merged[key] = ((1.0 - weight) * a.float() + weight * b.float()).to(torch.bfloat16)
            else:
                merged[key] = base_tensor
        base_model.load_state_dict(merged, strict=True)
        model = base_model.to("cuda").eval()
        one = score_actual(model, tokenizer, records, [weight], args.batch_size)
        for metric in raw:
            for set_name in raw[metric]:
                raw[metric][set_name][str(weight)] = one[metric][set_name][str(weight)]
        base_model = model.cpu(); torch.cuda.empty_cache()
    record_scores = {set_name: {"ids": [row["gid"] for row in records if row["set"] == set_name],
                                "actual_nll": raw["nll"][set_name],
                                "tf_all_margin_positive": raw["tf_all_margin_positive"][set_name]}
                     for set_name in ("A", "B", "holdout")}
    result = {
        "schema_version": 1, "stage": "actual-after-stage-b", "pair_id": pair["pair_id"],
        "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"),
        "stage_b_lock_sha256": sha256_file(root / "stage_b" / "stage_b_lock.json"),
        "manifest_sha256": sha256_file(manifest), "weights_on_b": weights,
        "method": "actual_linear_parameter_merge_after_verified_stage_b_lock",
        "curves": summarize(raw, weights), "record_scores": record_scores,
    }
    write_json_atomic(out, result, mode=0o444)
    print(f"ACTUAL_EVALUATION_DONE {out} sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
