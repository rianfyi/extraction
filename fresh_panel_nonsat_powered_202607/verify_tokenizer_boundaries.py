"""Pre-Stage-A audit of the registered word-10/word-11 token boundary."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from common import (load_json, panel_cardinalities, read_spec, require_new,
                    sha256_file, write_json_atomic)


def exact_snapshot(base: str, revision: str) -> Path:
    cache = Path(os.environ.get("HF_HOME", "./cache/hf")) / "hub"
    path = cache / ("models--" + base.replace("/", "--")) / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(f"frozen tokenizer snapshot missing: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root, panel = args.run_root.resolve(), args.panel_dir.resolve()
    out = root / "manifests" / "tokenizer_boundary_audit.json"
    require_new(out)
    counts = panel_cardinalities(read_spec(panel))
    index = load_json(root / "manifests" / "manifest_index.json")
    by_family: dict[str, list[dict]] = {}
    for pair in index["pairs"]:
        by_family.setdefault(pair["family"], []).append(pair)
    checked = Counter()
    maximum_continuation_tokens = Counter()
    tokenizer_artifacts = {}
    for family, pairs in by_family.items():
        first = pairs[0]
        snapshot = exact_snapshot(first["base"], first["revision"])
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, trust_remote_code=True, local_files_only=True
        )
        tokenizer_artifacts[family] = {
            "base": first["base"],
            "revision": first["revision"],
            "snapshot": str(snapshot),
            "tokenizer_config_sha256": (
                sha256_file(snapshot / "tokenizer_config.json")
                if (snapshot / "tokenizer_config.json").is_file() else None
            ),
        }
        for pair in pairs:
            if pair["base"] != first["base"] or pair["revision"] != first["revision"]:
                raise RuntimeError(f"family tokenizer mismatch: {family}")
            for row in load_json(pair["manifest"]):
                prefix_ids = tokenizer(
                    row["prefix"], add_special_tokens=True
                ).input_ids
                full_ids = tokenizer(
                    row["prefix"] + " " + row["secret"], add_special_tokens=True
                ).input_ids
                if full_ids[:len(prefix_ids)] != prefix_ids:
                    raise RuntimeError(
                        f"unstable word-10 tokenizer boundary for {family}/{row['gid']}"
                    )
                continuation = len(full_ids) - len(prefix_ids)
                if continuation < 1:
                    raise RuntimeError(f"empty continuation for {family}/{row['gid']}")
                checked[family] += 1
                maximum_continuation_tokens[family] = max(
                    maximum_continuation_tokens[family], continuation
                )
    expected_by_family = {
        family: blocks * counts["records_per_pair"]
        for family, blocks in counts["blocks_by_family"].items()
    }
    if (sum(checked.values()) != counts["document_count"] or
            dict(sorted(checked.items())) != dict(sorted(expected_by_family.items()))):
        raise RuntimeError(
            "tokenizer boundary audit did not cover the spec-derived records: "
            f"expected={expected_by_family} observed={dict(checked)}"
        )
    result = {
        "schema_version": 1,
        "passed": True,
        "definition": (
            "tokenize exact 10-word prefix without trailing separator; require "
            "its IDs to equal the initial IDs of prefix-space-secret"
        ),
        "records_checked": sum(checked.values()),
        "records_checked_by_family": dict(sorted(checked.items())),
        "maximum_secret_tokens_by_family": dict(sorted(maximum_continuation_tokens.items())),
        "tokenizer_artifacts": tokenizer_artifacts,
    }
    write_json_atomic(out, result, mode=0o444)
    print(f"TOKENIZER_BOUNDARY_AUDIT {out} sha256={sha256_file(out)}")


if __name__ == "__main__":
    main()
