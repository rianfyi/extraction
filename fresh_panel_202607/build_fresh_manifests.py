"""Build deterministic, document-disjoint fresh manifests and a hard overlap audit.

The normal route streams the frozen FineWeb-Edu source.  ``--input-jsonl`` is
only a local smoke-test hook; it must contain one JSON object per line with a
``text`` field and cannot be used together with the remote dataset route.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable

from common import load_json, normalized_text, read_spec, require_new, sha256_file, text_digest, write_json_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new manifest directory")
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--prior-manifest", type=Path, action="append", default=[],
                        help="prior JSON or JSONL manifest; repeat for every previous document corpus")
    parser.add_argument("--allow-no-prior", action="store_true",
                        help="smoke-test only; production preparation must supply prior manifests")
    parser.add_argument("--input-jsonl", type=Path, help="offline smoke-test source with JSON {text: ...} rows")
    return parser.parse_args()


def flatten_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, list):
        for row in value:
            if isinstance(row, dict):
                yield row
    elif isinstance(value, dict):
        for key in ("records", "canaries", "documents", "rows"):
            if isinstance(value.get(key), list):
                yield from flatten_records(value[key])


def canonical_words(text: str, limit: int) -> str:
    return " ".join(normalized_text(text).split()[:limit])


def prior_digests(paths: list[Path], document_words: int,
                  audit_words: int) -> tuple[set[str], set[str], set[str], list[dict[str, str]]]:
    full_digests: set[str] = set()
    audit_prefix_digests: set[str] = set()
    legacy_digests: set[str] = set()
    provenance: list[dict[str, str]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"prior manifest unavailable: {path}")
        records: list[dict[str, Any]] = []
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
        else:
            records = list(flatten_records(load_json(path)))
        full_before = len(full_digests)
        prefix_before = len(audit_prefix_digests)
        legacy_before = len(legacy_digests)
        for row in records:
            if isinstance(row.get("text"), str) and normalized_text(row["text"]):
                full_digests.add(text_digest(canonical_words(row["text"], document_words)))
            if isinstance(row.get("prefix"), str) and isinstance(row.get("secret"), str):
                fragment = canonical_words(row["prefix"] + " " + row["secret"], audit_words)
                if fragment:
                    audit_prefix_digests.add(text_digest(fragment))
            elif isinstance(row.get("text"), str) and normalized_text(row["text"]):
                audit_prefix_digests.add(text_digest(canonical_words(row["text"], audit_words)))
            elif isinstance(row.get("doc_sha256"), str):
                # Preserve compatibility with manifests that retained only a
                # digest. Such legacy hashes are checked directly, while text
                # records above are re-canonicalized identically to v2.
                legacy_digests.add(row["doc_sha256"])
        provenance.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "new_full120_digests": str(len(full_digests) - full_before),
            "new_audit_prefix_digests": str(len(audit_prefix_digests) - prefix_before),
            "new_legacy_digests": str(len(legacy_digests) - legacy_before),
        })
    return full_digests, audit_prefix_digests, legacy_digests, provenance


def source_rows(args: argparse.Namespace, spec: dict[str, Any]) -> Iterable[dict[str, Any]]:
    if args.input_jsonl:
        with args.input_jsonl.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    from datasets import load_dataset

    data = spec["dataset"]
    ds = load_dataset(data["name"], data["config"], split=data["split"], streaming=True,
                      revision=data["revision"])
    yield from ds


def main() -> None:
    args = parse_args()
    spec = read_spec(args.panel_dir)
    if not args.prior_manifest and not args.allow_no_prior:
        raise SystemExit("production preparation requires at least one --prior-manifest; use --allow-no-prior only for a smoke test")
    if args.output.exists():
        raise SystemExit(f"refusing to reuse manifest directory: {args.output}")
    data, panel = spec["dataset"], spec["panel"]
    prior_full, prior_prefix, prior_legacy, prior_info = prior_digests(
        args.prior_manifest, data["document_words"], panel["prefix_words"] + panel["secret_words"])
    slice_size = data["slice_size"]
    if slice_size != 2 * panel["members_per_source"] + panel["holdout_per_pair"]:
        raise RuntimeError("panel slice size does not match 250 A + 250 B + 250 holdout")
    seed_to_pair = {pair["corpus_seed"]: pair for pair in panel["families"]}
    if len(seed_to_pair) != len(panel["families"]):
        raise RuntimeError("corpus seeds must be unique")
    selected: dict[int, list[dict[str, str]]] = {seed: [] for seed in seed_to_pair}
    max_qualifying = (max(seed_to_pair) + 1) * slice_size
    examined = short = duplicate = qualifying = 0
    seen_digests: set[str] = set()
    for row in source_rows(args, spec):
        examined += 1
        raw = row.get(data["source_text_field"], "")
        text = normalized_text(raw)
        words = text.split()
        if len(words) < data["minimum_words"]:
            short += 1
            continue
        text = " ".join(words[:data["document_words"]])
        digest = text_digest(text)
        if digest in seen_digests:
            duplicate += 1
            continue
        seen_digests.add(digest)
        for seed in selected:
            start, stop = seed * slice_size, (seed + 1) * slice_size
            if start <= qualifying < stop:
                selected[seed].append({
            "doc_sha256": digest,
            "text": text,
            "source_id": str(row.get("id", digest[:16])),
                })
        qualifying += 1
        if qualifying >= max_qualifying:
            break
    missing = {seed: len(rows) for seed, rows in selected.items() if len(rows) != slice_size}
    if missing:
        raise RuntimeError(f"source ended before exact deterministic seed slices were complete: {missing}")

    args.output.mkdir(parents=True)
    index_pairs = []
    train_root = args.output.parent / "parents"
    for pair in panel["families"]:
        records: list[dict[str, Any]] = []
        pair_id = pair["pair_id"]
        for set_name, count in (("A", panel["members_per_source"]), ("B", panel["members_per_source"]),
                                ("holdout", panel["holdout_per_pair"])):
            source_slice = selected[pair["corpus_seed"]]
            start = 0 if set_name == "A" else panel["members_per_source"] if set_name == "B" else 2 * panel["members_per_source"]
            for number, raw in enumerate(source_slice[start:start + count]):
                words = raw["text"].split()
                records.append({
                    "pair_id": pair_id,
                    "family": pair["family"],
                    "set": set_name,
                    "gid": f"{pair_id}_{set_name}_{number:03d}",
                    "doc_sha256": raw["doc_sha256"],
                    "source_id": raw["source_id"],
                    "text": raw["text"],
                    "prefix": " ".join(words[:panel["prefix_words"]]),
                    "secret": " ".join(words[panel["prefix_words"]:panel["prefix_words"] + panel["secret_words"]]),
                    "repetition": panel["member_repetitions"] if set_name != "holdout" else 0,
                })
        manifest_path = args.output / f"{pair_id}.json"
        write_json_atomic(manifest_path, records)
        for source in ("A", "B"):
            lines = [r["text"] for r in records if r["set"] == source for _ in range(r["repetition"])]
            random.Random(f"{pair['corpus_seed']}:{pair_id}:{source}").shuffle(lines)
            train_path = args.output / f"{pair_id}_train_{source}.txt"
            train_path.write_text("\n\n".join(lines), encoding="utf-8")
        index_pairs.append({
            **pair,
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "train_A": str(args.output / f"{pair_id}_train_A.txt"),
            "train_B": str(args.output / f"{pair_id}_train_B.txt"),
            "parent_A": str(train_root / pair_id / "parent_A"),
            "parent_B": str(train_root / pair_id / "parent_B"),
        })
    all_records = [r for pair in index_pairs for r in load_json(pair["manifest"])]
    all_digests = [r["doc_sha256"] for r in all_records]
    overlap_full = set(all_digests) & (prior_full | prior_legacy)
    overlap_prefix = {
        text_digest(canonical_words(r["text"], panel["prefix_words"] + panel["secret_words"]))
        for r in all_records
    } & prior_prefix
    prior_overlap = overlap_full | overlap_prefix
    audit = {
        "passed": len(all_digests) == len(set(all_digests)) and not prior_overlap,
        "selected_documents": len(all_digests), "qualifying_documents_seen": qualifying,
        "unique_selected_documents": len(set(all_digests)),
        "overlap_with_prior": len(prior_overlap),
        "overlap_with_prior_full120_or_legacy": len(overlap_full),
        "overlap_with_prior_audit_prefix": len(overlap_prefix),
        "prior_manifest_count": len(args.prior_manifest),
        "prior_manifest_provenance": prior_info,
        "dataset": {key: data[key] for key in ("name", "config", "split", "revision")},
        "seed_semantics": data["seed_semantics"],
        "seed_slices": {str(seed): {"start_qualifying_index": seed * slice_size,
                                     "stop_exclusive": (seed + 1) * slice_size,
                                     "selected": len(rows)} for seed, rows in selected.items()},
        "source_scan": {"examined": examined, "short": short, "exact_duplicates_excluded": duplicate,
                        "max_qualifying_required": max_qualifying},
    }
    if not audit["passed"]:
        raise AssertionError(f"freshness audit failed: {audit}")
    audit_path = args.output / "overlap_audit.json"
    write_json_atomic(audit_path, audit)
    index = {"study_id": spec["study_id"], "panel_spec_sha256": sha256_file(args.panel_dir / "panel_spec.json"),
             "pairs": index_pairs, "overlap_audit": str(audit_path), "overlap_audit_sha256": sha256_file(audit_path)}
    index_path = args.output / "manifest_index.json"
    write_json_atomic(index_path, index)
    parents_tsv = args.output / "parents.tsv"
    require_new(parents_tsv)
    with parents_tsv.open("w", encoding="utf-8") as handle:
        for pair in index_pairs:
            for source in ("A", "B"):
                handle.write("\t".join([pair["pair_id"], pair["family"], pair["base"], pair["revision"], source,
                                          pair[f"train_{source}"], pair[f"parent_{source}"]]) + "\n")
    print(json.dumps({"manifest_index": str(index_path), "overlap_audit": str(audit_path),
                      "pairs": [p["pair_id"] for p in index_pairs], "selected": len(all_digests)}, indent=2))


if __name__ == "__main__":
    main()
