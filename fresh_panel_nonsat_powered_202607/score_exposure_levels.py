"""Stage S: score every exposure cell on screening records only; no base or merge."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (cell_by_index, load_json, read_spec, require_new, sha256_file,
                    sha256_tree, write_json_atomic)
from scoring import score_endpoints
from verify_stage_a import verify_stage_a


def screening_records(records: list[dict], per_role: int) -> list[dict]:
    """Return only the registered Stage-S A and holdout screening records."""
    selected = [
        row for row in records
        if row.get("partition") == "screen" and row.get("set") in {"A", "holdout"}
    ]
    counts = {
        role: sum(row.get("set") == role for row in selected)
        for role in ("A", "holdout")
    }
    if counts != {"A": per_role, "holdout": per_role} or len(selected) != 2 * per_role:
        raise RuntimeError(
            f"Stage S requires exactly {per_role} screening A and holdout records, got {counts}"
        )
    gids = [row.get("gid") for row in selected]
    if any(not gid for gid in gids) or len(gids) != len(set(gids)):
        raise RuntimeError("Stage-S screening record IDs are missing or duplicated")
    return selected


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--cell-index", type=int, required=True); p.add_argument("--batch-size", type=int, default=int(os.environ.get("SCREEN_BATCH", "2")))
    a = p.parse_args(); root, panel = a.run_root.resolve(), Path(__file__).parent.resolve(); lock, index = verify_stage_a(root, panel); spec = read_spec(panel); cell = cell_by_index(index, a.cell_index)
    out = root / "stage_s" / f"{cell['cell_id']}.screen.json"; require_new(out)
    pa, pb = Path(cell["parent_A"]), Path(cell["parent_B"])
    if not (pa / "config.json").is_file() or not (pb / "config.json").is_file(): raise FileNotFoundError("parent checkpoint incomplete")
    records = screening_records(load_json(cell["manifest"]), spec["panel"]["screening_per_role"])
    model_a = AutoModelForCausalLM.from_pretrained(pa, torch_dtype="auto", trust_remote_code=True).to("cuda").eval(); model_b = AutoModelForCausalLM.from_pretrained(pb, torch_dtype="auto", trust_remote_code=True).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(pa, trust_remote_code=True); tok.pad_token = tok.pad_token or tok.eos_token
    raw = score_endpoints(model_a, model_b, tok, records, a.batch_size)
    result = {"schema_version": 2, "stage": "S-screening-endpoints", "cell_id": cell["cell_id"], "pair_id": cell["pair_id"], "family": cell["family"], "repeat": cell["repeat"], "stage_a_lock_sha256": sha256_file(root / "stage_a_lock.json"), "manifest_sha256": sha256_file(cell["manifest"]), "parent_checkpoint_sha256": {"A": sha256_tree(pa), "B": sha256_tree(pb)}, "a_auc": raw["a_auc"], "b_auc": raw["b_auc"], "a_minus_b": raw["a_auc"] - raw["b_auc"], "record_scores": {"ids": raw["record_ids"], "endpoint_nll_a": raw["endpoint_nll_a"], "endpoint_nll_b": raw["endpoint_nll_b"]}}
    write_json_atomic(out, result, mode=0o444); print(f"STAGE_S_SCREEN_DONE {out} sha256={sha256_file(out)}")


if __name__ == "__main__": main()
