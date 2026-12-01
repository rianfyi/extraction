"""Build deterministic fresh blocks and all exposure-ladder training texts.

The source stream is globally exact-deduplicated before applying the explicit
specification block starts. Within each role, SHA order—not source order—then
allocates the specification screening and confirmation counts.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from common import (load_json, normalized_text, read_spec, require_finalized_preregistration,
                    require_new, sha256_file, text_digest, write_json_atomic)
from prepare_prior_inventory import read_manifest_records, verify_prior_inventory


AMENDED_STREAM_FILTER = (
    "exclude prior full120/legacy or audited-prefix digest, then exclude later "
    "current audited-prefix duplicates, before qualifying index"
)
HEX_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    prior = p.add_mutually_exclusive_group()
    prior.add_argument("--prior-manifest", type=Path, action="append", default=[])
    prior.add_argument("--prior-inventory", type=Path)
    p.add_argument("--allow-no-prior", action="store_true", help="smoke test only")
    p.add_argument("--input-jsonl", type=Path, help="offline smoke-test source")
    return p.parse_args()


def canonical_words(text: str, limit: int) -> str:
    return " ".join(normalized_text(text).split()[:limit])


def prior_digests(paths: list[Path], document_words: int, audit_words: int) -> tuple[set[str], set[str], set[str], list[dict[str, str]]]:
    full, prefix, legacy, provenance = set(), set(), set(), []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"prior manifest unavailable: {path}")
        records = read_manifest_records(path)
        if not records:
            raise RuntimeError(f"prior manifest parsed no records: {path}")
        before = (len(full), len(prefix), len(legacy))
        for row in records:
            if isinstance(row.get("text"), str) and normalized_text(row["text"]):
                full.add(text_digest(canonical_words(row["text"], document_words)))
            if isinstance(row.get("prefix"), str) and isinstance(row.get("secret"), str):
                prefix.add(text_digest(canonical_words(row["prefix"] + " " + row["secret"], audit_words)))
            elif isinstance(row.get("text"), str) and normalized_text(row["text"]):
                prefix.add(text_digest(canonical_words(row["text"], audit_words)))
            # A stored full-document digest is independent evidence.  Do not
            # discard it merely because the same row also has text/prefixes.
            if isinstance(row.get("doc_sha256"), str) and HEX_SHA256.fullmatch(row["doc_sha256"]):
                legacy.add(row["doc_sha256"].lower())
        provenance.append({"path": str(path), "sha256": sha256_file(path),
                           "new_full120_digests": str(len(full) - before[0]),
                           "new_audit_prefix_digests": str(len(prefix) - before[1]),
                           "new_legacy_digests": str(len(legacy) - before[2])})
    return full, prefix, legacy, provenance


def source_rows(args: argparse.Namespace, spec: dict[str, Any]) -> Iterable[dict[str, Any]]:
    if args.input_jsonl:
        with args.input_jsonl.open(encoding="utf-8") as h:
            yield from (json.loads(line) for line in h if line.strip())
        return
    from datasets import load_dataset
    d = spec["dataset"]
    yield from load_dataset(d["name"], d["config"], split=d["split"], streaming=True, revision=d["revision"])


def role_records(pair: dict[str, Any], source: list[dict[str, str]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    panel = spec["panel"]; n, screen = panel["members_per_source"], panel["screening_per_role"]
    if len(source) != 3 * n:
        raise RuntimeError("internal block allocation length mismatch")
    result: list[dict[str, Any]] = []
    for role, chunk in zip(("A", "B", "holdout"), (source[:n], source[n:2*n], source[2*n:])):
        for number, raw in enumerate(sorted(chunk, key=lambda x: x["doc_sha256"])):
            words = raw["text"].split(); partition = "screen" if number < screen else "confirm"
            result.append({"pair_id": pair["pair_id"], "family": pair["family"], "set": role,
                           "partition": partition, "gid": f"{pair['pair_id']}_{role}_{partition}_{number:03d}",
                           "doc_sha256": raw["doc_sha256"], "source_id": raw["source_id"], "text": raw["text"],
                           "prefix": " ".join(words[:panel["prefix_words"]]),
                           "secret": " ".join(words[panel["prefix_words"]:panel["prefix_words"] + panel["secret_words"]])})
    return result


def main() -> None:
    args = parse_args(); spec = read_spec(args.panel_dir); data, panel = spec["dataset"], spec["panel"]
    # This is the first possible corpus-selection entry point.  Keep the gate
    # before opening a local stream or resolving an online dataset.
    require_finalized_preregistration(args.panel_dir, spec)
    if args.allow_no_prior and (args.prior_manifest or args.prior_inventory):
        raise SystemExit("--allow-no-prior cannot be combined with a prior source")
    if not args.prior_manifest and not args.prior_inventory and not args.allow_no_prior:
        raise SystemExit("production preparation requires --prior-inventory")
    if args.output.exists():
        raise SystemExit(f"refusing to reuse manifest directory: {args.output}")
    prior_inventory_info = None
    prior_paths = list(args.prior_manifest)
    if args.prior_inventory:
        inventory_path = args.prior_inventory.resolve()
        inventory = verify_prior_inventory(inventory_path)
        prior_paths = [Path(entry["path"]) for entry in inventory["entries"]]
        prior_inventory_info = {"path": str(inventory_path), "sha256": sha256_file(inventory_path),
                                "entry_count": len(inventory["entries"])}
    full_prior, prefix_prior, legacy_prior, prior_info = prior_digests(prior_paths, data["document_words"], panel["prefix_words"] + panel["secret_words"])
    full_or_legacy_prior = full_prior | legacy_prior
    starts = data["block_starts"]; pairs = panel["families"]; block_size = data["block_size"]
    if len(starts) != len(pairs) or block_size != 2 * panel["members_per_source"] + panel["holdout_per_pair"]:
        raise RuntimeError("frozen block layout inconsistent with panel")
    selected: dict[int, list[dict[str, str]]] = {start: [] for start in starts}
    maximum = max(starts) + block_size
    seen, seen_current_prefixes, examined, short, duplicate, qualifying = set(), set(), 0, 0, 0, 0
    prior_excluded = prior_full_excluded = prior_prefix_excluded = 0
    current_prefix_duplicate_excluded = 0
    audit_words = panel["prefix_words"] + panel["secret_words"]
    for row in source_rows(args, spec):
        examined += 1; text = normalized_text(row.get(data["source_text_field"], "")); words = text.split()
        if len(words) < data["minimum_words"]:
            short += 1; continue
        text = " ".join(words[:data["document_words"]]); digest = text_digest(text)
        if digest in seen:
            duplicate += 1; continue
        seen.add(digest)
        prefix_digest = text_digest(canonical_words(text, audit_words))
        matches_full = digest in full_or_legacy_prior
        matches_prefix = prefix_digest in prefix_prior
        if matches_full or matches_prefix:
            prior_excluded += 1
            prior_full_excluded += int(matches_full)
            prior_prefix_excluded += int(matches_prefix)
            continue
        if prefix_digest in seen_current_prefixes:
            current_prefix_duplicate_excluded += 1
            continue
        seen_current_prefixes.add(prefix_digest)
        for start in selected:
            if start <= qualifying < start + block_size:
                selected[start].append({"doc_sha256": digest, "text": text, "source_id": str(row.get("id", digest[:16]))})
        qualifying += 1
        if qualifying >= maximum:
            break
    missing = {start: len(rows) for start, rows in selected.items() if len(rows) != block_size}
    if missing:
        raise RuntimeError(f"source ended before fixed blocks completed: {missing}")
    args.output.mkdir(parents=True); train_root = args.output.parent / "parents"; index_pairs, cells = [], []
    for pair, start in zip(pairs, starts):
        records = role_records(pair, selected[start], spec); manifest = args.output / f"{pair['pair_id']}.json"; write_json_atomic(manifest, records)
        levels = []
        for repeat in panel["exposure_repeats"]:
            level = {"repeat": repeat, "cell_id": f"{pair['pair_id']}_r{repeat}"}
            for role in ("A", "B"):
                lines = [r["text"] for r in records if r["set"] == role for _ in range(repeat)]
                random.Random(f"{pair['training_seed']}:{role}").shuffle(lines)
                train = args.output / f"{pair['pair_id']}_r{repeat}_train_{role}.txt"; train.write_text("\n\n".join(lines), encoding="utf-8")
                level[f"train_{role}"] = str(train); level[f"parent_{role}"] = str(train_root / pair["pair_id"] / f"r{repeat}" / f"parent_{role}")
            levels.append(level); cells.append({**pair, "manifest": str(manifest), "manifest_sha256": sha256_file(manifest), **level})
        index_pairs.append({**pair, "block_start": start, "manifest": str(manifest), "manifest_sha256": sha256_file(manifest), "levels": levels})
    all_records = [r for pair in index_pairs for r in load_json(pair["manifest"])]
    all_digests = [r["doc_sha256"] for r in all_records]
    selected_prefix_digests = [text_digest(canonical_words(r["text"], panel["prefix_words"] + panel["secret_words"])) for r in all_records]
    prefix_overlap = set(selected_prefix_digests) & prefix_prior
    full_overlap = set(all_digests) & full_or_legacy_prior
    audit = {"passed": (len(all_digests) == len(set(all_digests)) and
                         len(selected_prefix_digests) == len(set(selected_prefix_digests)) and
                         not (prefix_overlap | full_overlap)),
             "selected_documents": len(all_digests), "unique_selected_documents": len(set(all_digests)),
             "selected_audit_prefixes": len(selected_prefix_digests),
             "unique_selected_audit_prefixes": len(set(selected_prefix_digests)),
             "current_audit_prefix_duplicate_records": len(selected_prefix_digests) - len(set(selected_prefix_digests)),
             "overlap_with_prior": len(prefix_overlap | full_overlap), "overlap_with_prior_full120_or_legacy": len(full_overlap),
             "overlap_with_prior_audit_prefix": len(prefix_overlap), "prior_manifest_count": len(prior_paths),
             "prior_inventory": prior_inventory_info,
             "prior_manifest_provenance": prior_info, "dataset": {k: data[k] for k in ("name", "config", "split", "revision")},
             "amended_stream_filter": AMENDED_STREAM_FILTER,
             "block_starts": {str(start): {"stop_exclusive": start + block_size, "selected": len(rows)} for start, rows in selected.items()},
             "source_scan": {"examined": examined, "short": short, "exact_duplicates_excluded": duplicate,
                             "prior_overlap_documents_excluded_before_index": prior_excluded,
                             "prior_full120_or_legacy_matches_excluded": prior_full_excluded,
                             "prior_audit_prefix_matches_excluded": prior_prefix_excluded,
                             "current_audit_prefix_duplicates_excluded_before_index": current_prefix_duplicate_excluded,
                             "max_qualifying_required": maximum}}
    if not audit["passed"]:
        raise AssertionError(f"freshness audit failed: {audit}")
    audit_path = args.output / "overlap_audit.json"; write_json_atomic(audit_path, audit)
    index = {"study_id": spec["study_id"], "panel_spec_sha256": sha256_file(args.panel_dir / "panel_spec.json"),
             "prior_inventory": prior_inventory_info, "pairs": index_pairs,
             "level_cells": cells, "overlap_audit": str(audit_path), "overlap_audit_sha256": sha256_file(audit_path)}
    index_path = args.output / "manifest_index.json"; write_json_atomic(index_path, index)
    for name, rows in (("parents.tsv", [(c, role) for c in cells for role in ("A", "B")]), ("level_cells.tsv", [(c, None) for c in cells])):
        out = args.output / name; require_new(out)
        with out.open("w", encoding="utf-8") as h:
            for cell, role in rows:
                if role:
                    h.write("\t".join(map(str, [cell["cell_id"], cell["pair_id"], cell["family"], cell["base"], cell["revision"], cell["repeat"], cell["training_seed"], role, cell[f"train_{role}"], cell[f"parent_{role}"]])) + "\n")
                else:
                    h.write("\t".join(map(str, [cell["cell_id"], cell["pair_id"], cell["family"], cell["base"], cell["revision"], cell["repeat"], cell["training_seed"], cell["manifest"], cell["parent_A"], cell["parent_B"]])) + "\n")
    print(json.dumps({"manifest_index": str(index_path), "pairs": len(index_pairs), "cells": len(cells), "parents": 2 * len(cells)}, indent=2))


if __name__ == "__main__":
    main()
