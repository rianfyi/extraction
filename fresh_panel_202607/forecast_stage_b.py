"""Endpoint-only Stage-B forecast for one fresh parent pair.

This program never loads a base model and never constructs a parameter merge.
It loads only the two frozen parent endpoints, transports their logits at the
registered weights, and writes a per-pair prediction artifact.  It also saves
the full-vocabulary endpoint logit blocks used for the forecast.  The global
Stage-B lock is deliberately created later by ``seal_stage_b.py`` only after
all six pair artifacts exist.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (load_json, pair_by_index, read_spec, require_new, sha256_file, sha256_tree,
                    verify_hash, write_json_atomic)

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pair-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("FORECAST_BATCH", "2")))
    parser.add_argument("--no-store-full-logits", action="store_true",
                        help="development-only override; prohibited by the Stage-A protocol")
    return parser.parse_args()


def verify_stage_a(root: Path, panel_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    lock_path = root / "stage_a_lock.json"
    lock = load_json(lock_path)
    if lock.get("stage") != "A":
        raise RuntimeError("missing Stage-A lock")
    verify_hash(panel_dir / "panel_spec.json", lock["panel_spec_sha256"], "panel spec")
    authoritative = panel_dir.parent / "oral_swing" / "PREREGISTER_forecast_multipair_stageA.md"
    verify_hash(authoritative, lock["authoritative_preregistration_sha256"], "authoritative pre-registration")
    amendment = panel_dir.parent / "oral_swing" / "AMENDMENT_forecast_multipair_stageA_dedup.md"
    verify_hash(amendment, lock["authoritative_amendment_sha256"], "pre-outcome Stage-A amendment")
    failed_qc = lock["failed_stage_a_qc"]
    if sha256_tree(failed_qc["path"]) != failed_qc["sha256"]:
        raise RuntimeError("preserved failed v1 QC artifact tree changed after the v2 Stage-A freeze")
    verify_hash(failed_qc["record"], failed_qc["record_sha256"], "failed v1 QC record")
    for rel, digest in lock["artifact_hashes"].items():
        verify_hash(root / rel, digest, f"Stage-A artifact {rel}")
    for name, digest in lock["source_hashes"].items():
        verify_hash(panel_dir / name, digest, f"Stage-A package source {name}")
    for path, digest in lock.get("external_source_hashes", {}).items():
        verify_hash(path, digest, f"Stage-A external source {path}")
    return lock, load_json(lock["manifest_index"])


def auc_lower(member: list[float], holdout: list[float]) -> float:
    m, h = np.asarray(member), np.asarray(holdout)
    return float(np.mean(m[:, None] < h[None, :]) + 0.5 * np.mean(m[:, None] == h[None, :]))


def tpr_at_one_percent(member: list[float], holdout: list[float]) -> float:
    return float(np.mean(np.asarray(member) < np.percentile(np.asarray(holdout), 1.0)))


def batches(rows: list[dict[str, Any]], tokenizer: Any, batch_size: int):
    """Yield padded inputs and target-token locations for teacher forcing."""
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        full_ids, prefix_lengths = [], []
        for row in chunk:
            if LEGACY_SPAN:  # submitted one-token-late span; see SCORING_FIX.md
                prefix = tokenizer(row["prefix"] + " ", add_special_tokens=True).input_ids
            else:  # offset-mapped true secret start (prefix is a stable prefix of the joined encoding)
                prefix = tokenizer(row["prefix"], add_special_tokens=True).input_ids
            full = tokenizer(row["prefix"] + " " + row["secret"], add_special_tokens=True).input_ids
            if not LEGACY_SPAN:
                assert full[:len(prefix)] == prefix, f"unstable prefix encoding for {row['gid']}"
            full = full[:len(prefix) + 64]
            if len(full) <= len(prefix):
                raise ValueError(f"empty continuation after tokenization for {row['gid']}")
            full_ids.append(full); prefix_lengths.append(len(prefix))
        length = max(len(v) for v in full_ids)
        ids = torch.full((len(chunk), length), tokenizer.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), length), dtype=torch.long)
        for index, value in enumerate(full_ids):
            ids[index, :len(value)] = torch.tensor(value)
            attn[index, :len(value)] = 1
        yield chunk, ids, attn, full_ids, prefix_lengths


@torch.no_grad()
def endpoint_forecast(model_a: Any, model_b: Any, tokenizer: Any, records: list[dict[str, Any]], weights: list[float],
                      batch_size: int, logit_dir: Path) -> dict[str, dict[str, list[float]]]:
    """Return per-set, per-weight NLL and teacher-forced all-margin-positive bits."""
    state: dict[str, dict[str, list[float]]] = {
        set_name: {str(w): [] for w in weights} for set_name in ("A", "B", "holdout")
    }
    exact: dict[str, dict[str, list[float]]] = {
        set_name: {str(w): [] for w in weights} for set_name in ("A", "B", "holdout")
    }
    record_ids: dict[str, list[str]] = {set_name: [] for set_name in ("A", "B", "holdout")}
    scalar_a: dict[str, list[float]] = {set_name: [] for set_name in ("A", "B", "holdout")}
    scalar_b: dict[str, list[float]] = {set_name: [] for set_name in ("A", "B", "holdout")}
    device = model_a.get_input_embeddings().weight.device
    for chunk_number, (chunk, ids, attn, full_ids, prefix_lengths) in enumerate(batches(records, tokenizer, batch_size)):
        ids, attn = ids.to(device), attn.to(device)
        logits_a = model_a(ids, attention_mask=attn).logits
        logits_b = model_b(ids, attention_mask=attn).logits
        # The full endpoint blocks are the exact prospective inputs.  They are
        # persisted before any target merge exists, with token positions and
        # record IDs, rather than silently reducing them to scalar NLLs.
        torch.save({"gids": [row["gid"] for row in chunk], "sets": [row["set"] for row in chunk],
                    "input_ids": ids.cpu(), "attention_mask": attn.cpu(),
                    "prefix_lengths": prefix_lengths, "parent_a_logits": logits_a.detach().cpu(),
                    "parent_b_logits": logits_b.detach().cpu()},
                   logit_dir / f"chunk_{chunk_number:04d}.pt")
        for bi, (row, full, prefix_len) in enumerate(zip(chunk, full_ids, prefix_lengths)):
            targets = torch.tensor(full[prefix_len:], device=device)
            # The preceding logit predicts the first continuation token.
            za = logits_a[bi, prefix_len - 1:prefix_len - 1 + len(targets)].float()
            zb = logits_b[bi, prefix_len - 1:prefix_len - 1 + len(targets)].float()
            nll_a = float((torch.logsumexp(za, -1) - za.gather(1, targets[:, None]).squeeze(1)).mean())
            nll_b = float((torch.logsumexp(zb, -1) - zb.gather(1, targets[:, None]).squeeze(1)).mean())
            record_ids[row["set"]].append(row["gid"])
            scalar_a[row["set"]].append(nll_a); scalar_b[row["set"]].append(nll_b)
            for w in weights:
                z = (1.0 - w) * za + w * zb
                nll = float((torch.logsumexp(z, -1) - z.gather(1, targets[:, None]).squeeze(1)).mean())
                correct = z.gather(1, targets[:, None]).squeeze(1)
                altered = z.clone(); altered.scatter_(1, targets[:, None], float("-inf"))
                all_positive = float(bool(torch.all(correct > altered.max(-1).values)))
                state[row["set"]][str(w)].append(nll)
                exact[row["set"]][str(w)].append(all_positive)
    return {"record_ids": record_ids, "nll": state, "tf_all_margin_positive": exact,
            "endpoint_nll_a": scalar_a, "endpoint_nll_b": scalar_b}


def summarize(raw: dict[str, Any], weights: list[float]) -> tuple[dict[str, list[dict[str, float]]], dict[str, Any]]:
    """The authoritative panel audits A only; B remains a utility diagnostic."""
    source = "A"
    endpoint_a_auc = auc_lower(raw["endpoint_nll_a"][source], raw["endpoint_nll_a"]["holdout"])
    endpoint_b_on_a_auc = auc_lower(raw["endpoint_nll_b"][source], raw["endpoint_nll_b"]["holdout"])
    rows = []
    for w in weights:
        key = str(w)
        member, hold = raw["nll"][source][key], raw["nll"]["holdout"][key]
        scalar_member = [(1 - w) * a + w * b for a, b in zip(raw["endpoint_nll_a"][source], raw["endpoint_nll_b"][source])]
        scalar_hold = [(1 - w) * a + w * b for a, b in zip(raw["endpoint_nll_a"]["holdout"], raw["endpoint_nll_b"]["holdout"])]
        rows.append({
            "weight_on_b": w,
            "forecast_auc": auc_lower(member, hold),
            "forecast_tpr_1pct": tpr_at_one_percent(member, hold),
            "scalar_endpoint_nll_auc": auc_lower(scalar_member, scalar_hold),
            "endpoint_auc_interpolation": (1 - w) * endpoint_a_auc + w * endpoint_b_on_a_auc,
            "forecast_tf_all_margin_positive": float(np.mean(raw["tf_all_margin_positive"][source][key])),
            "n_member": len(member), "n_holdout": len(hold),
        })
    eligible = endpoint_a_auc >= 0.65 and endpoint_a_auc - endpoint_b_on_a_auc >= 0.10
    eligibility = {"parent_a_auc": endpoint_a_auc, "parent_b_on_a_auc": endpoint_b_on_a_auc,
                   "eligible": bool(eligible), "non_saturated": bool(eligible and endpoint_a_auc <= 0.95)}
    record_scores = {set_name: {"ids": raw["record_ids"][set_name],
                                "full_logit_nll": raw["nll"][set_name],
                                "scalar_nll_a": raw["endpoint_nll_a"][set_name],
                                "scalar_nll_b": raw["endpoint_nll_b"][set_name],
                                "tf_all_margin_positive": raw["tf_all_margin_positive"][set_name]}
                     for set_name in ("A", "B", "holdout")}
    return {"A": rows}, {"eligibility": eligibility, "record_scores": record_scores}


def main() -> None:
    args = parse_args()
    root = args.run_root.resolve()
    panel_dir = Path(__file__).parent.resolve()
    stage_a, index = verify_stage_a(root, panel_dir)
    spec = read_spec(panel_dir)
    spec_pair = pair_by_index(spec, args.pair_index)
    pair = next((p for p in index["pairs"] if p["pair_id"] == spec_pair["pair_id"]), None)
    if pair is None:
        raise RuntimeError(f"Stage-A index lacks expected pair {spec_pair['pair_id']}")
    out = root / "stage_b" / f"{pair['pair_id']}.forecast.json"
    require_new(out)
    records = load_json(pair["manifest"])
    expected = 2 * spec["panel"]["members_per_source"] + spec["panel"]["holdout_per_pair"]
    if len(records) != expected:
        raise RuntimeError(f"unexpected manifest size {len(records)} != {expected}")
    weights = spec["forecast"]["weights_on_b"]
    model_a_path, model_b_path = Path(pair["parent_A"]), Path(pair["parent_B"])
    if not (model_a_path / "config.json").exists() or not (model_b_path / "config.json").exists():
        raise FileNotFoundError("parent checkpoint missing config.json; training is incomplete")
    model_a = AutoModelForCausalLM.from_pretrained(model_a_path, torch_dtype=torch.bfloat16,
                                                    trust_remote_code=True).to("cuda").eval()
    model_b = AutoModelForCausalLM.from_pretrained(model_b_path, torch_dtype=torch.bfloat16,
                                                    trust_remote_code=True).to("cuda").eval()
    if args.no_store_full_logits:
        raise RuntimeError("the registered Stage-B protocol requires persistent full-vocabulary endpoint logits")
    tokenizer = AutoTokenizer.from_pretrained(model_a_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    logit_dir = root / "stage_b" / "endpoint_logits" / pair["pair_id"]
    require_new(logit_dir); logit_dir.mkdir(parents=True)
    raw = endpoint_forecast(model_a, model_b, tokenizer, records, weights, args.batch_size, logit_dir)
    curves, detailed = summarize(raw, weights)
    result = {
        "schema_version": 1,
        "stage": "B-pair-forecast",
        "pair_id": pair["pair_id"],
        "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"),
        "manifest_sha256": sha256_file(pair["manifest"]),
        "parent_checkpoint_sha256": {"A": sha256_tree(model_a_path), "B": sha256_tree(model_b_path)},
        "endpoint_logit_dir": str(logit_dir), "endpoint_logit_sha256": sha256_tree(logit_dir),
        "base": pair["base"], "base_revision": pair["revision"], "weights_on_b": weights,
        "method": "endpoint_only_full_logit_transport_no_target_merge",
        "curves": curves, **detailed,
    }
    write_json_atomic(out, result, mode=0o444)
    print(f"STAGE_B_PAIR_FORECAST {out} sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
