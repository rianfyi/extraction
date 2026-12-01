"""Shared endpoint-only scoring primitives for Stage S and Stage B."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def auc_lower(member: list[float] | np.ndarray, holdout: list[float] | np.ndarray) -> float:
    m, h = np.asarray(member), np.asarray(holdout)
    return float(np.mean(m[:, None] < h[None, :]) + 0.5 * np.mean(m[:, None] == h[None, :]))


def tpr_at_one_percent(member: list[float], holdout: list[float]) -> float:
    return float(np.mean(np.asarray(member) < np.percentile(np.asarray(holdout), 1.0)))


def batches(rows: list[dict[str, Any]], tokenizer: Any, batch_size: int):
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]; full_ids, prefix_lengths = [], []
        for row in chunk:
            # The audit boundary is after word 10.  Tokenizing ``prefix + " "``
            # separately is wrong for byte-level BPEs: the trailing space can
            # be a standalone token that instead fuses with word 11 in the
            # full string, shifting the target to word 12.  Tokenize the exact
            # prefix without that separator, then require prefix stability in
            # the full prefix-plus-secret encoding.
            prefix = tokenizer(row["prefix"], add_special_tokens=True).input_ids
            full = tokenizer(
                row["prefix"] + " " + row["secret"], add_special_tokens=True
            ).input_ids
            if full[:len(prefix)] != prefix:
                raise ValueError(
                    f"tokenizer does not preserve the registered word-10 boundary: {row['gid']}"
                )
            full = full[:len(prefix) + 64]
            if len(full) <= len(prefix): raise ValueError(f"empty continuation: {row['gid']}")
            full_ids.append(full); prefix_lengths.append(len(prefix))
        length = max(map(len, full_ids)); ids = torch.full((len(chunk), length), tokenizer.pad_token_id, dtype=torch.long); attn = torch.zeros((len(chunk), length), dtype=torch.long)
        for i, value in enumerate(full_ids): ids[i, :len(value)] = torch.tensor(value); attn[i, :len(value)] = 1
        yield chunk, ids, attn, full_ids, prefix_lengths


@torch.no_grad()
def score_endpoints(model_a: Any, model_b: Any, tokenizer: Any, records: list[dict[str, Any]], batch_size: int, logit_dir: Path | None = None, weights: list[float] | None = None) -> dict[str, Any]:
    sets = ("A", "B", "holdout"); values = {parent: {s: [] for s in sets} for parent in ("a", "b")}; ids = {s: [] for s in sets}
    full = {s: {str(w): [] for w in weights or []} for s in sets}; tf = {s: {str(w): [] for w in weights or []} for s in sets}
    device = model_a.get_input_embeddings().weight.device
    for number, (chunk, input_ids, attn, full_ids, prefix_lengths) in enumerate(batches(records, tokenizer, batch_size)):
        input_ids, attn = input_ids.to(device), attn.to(device); logits_a = model_a(input_ids, attention_mask=attn).logits; logits_b = model_b(input_ids, attention_mask=attn).logits
        if logit_dir is not None:
            torch.save({"gids": [r["gid"] for r in chunk], "sets": [r["set"] for r in chunk], "input_ids": input_ids.cpu(), "attention_mask": attn.cpu(), "prefix_lengths": prefix_lengths, "parent_a_logits": logits_a.cpu(), "parent_b_logits": logits_b.cpu()}, logit_dir / f"chunk_{number:04d}.pt")
        for bi, (row, token_ids, prefix_len) in enumerate(zip(chunk, full_ids, prefix_lengths)):
            targets = torch.tensor(token_ids[prefix_len:], device=device); za = logits_a[bi, prefix_len - 1:prefix_len - 1 + len(targets)].float(); zb = logits_b[bi, prefix_len - 1:prefix_len - 1 + len(targets)].float()
            nll = lambda z: float((torch.logsumexp(z, -1) - z.gather(1, targets[:, None]).squeeze(1)).mean())
            values["a"][row["set"]].append(nll(za)); values["b"][row["set"]].append(nll(zb)); ids[row["set"]].append(row["gid"])
            for w in weights or []:
                z = (1.0 - w) * za + w * zb; full[row["set"]][str(w)].append(nll(z)); correct = z.gather(1, targets[:, None]).squeeze(1); altered = z.clone(); altered.scatter_(1, targets[:, None], float("-inf")); tf[row["set"]][str(w)].append(float(bool(torch.all(correct > altered.max(-1).values))))
    a_auc, b_auc = auc_lower(values["a"]["A"], values["a"]["holdout"]), auc_lower(values["b"]["A"], values["b"]["holdout"])
    return {"record_ids": ids, "endpoint_nll_a": values["a"], "endpoint_nll_b": values["b"], "a_auc": a_auc, "b_auc": b_auc, "full_logit_nll": full, "tf_all_margin_positive": tf}
