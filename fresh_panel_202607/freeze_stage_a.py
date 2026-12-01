"""Create the immutable Stage-A lock after manifests pass the freshness audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from common import load_json, require_new, sha256_file, sha256_tree, write_json_atomic

AUTHORITATIVE_PREREG = "PREREGISTER_forecast_multipair_stageA.md"
AUTHORITATIVE_SHA256 = "965c73e5b087c64f6459843f3150b423d5cb6e0ea4c8afd8096108480c5143db"
AUTHORITATIVE_AMENDMENT = "AMENDMENT_forecast_multipair_stageA_dedup.md"
AUTHORITATIVE_AMENDMENT_SHA256 = "60cfda4917f54aff9a917e80ddbf23b698d51e60182fcb0ae57f0ab886e5a0ad"
EXPECTED_PAIRS = [
    ("olmo2_1b_s40", "olmo2_1b", "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", 40),
    ("olmo2_1b_s41", "olmo2_1b", "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", 41),
    ("qwen3_17b_s42", "qwen3_17b", "Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", 42),
    ("qwen3_17b_s43", "qwen3_17b", "Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", 43),
    ("llama32_1b_s44", "llama32_1b", "meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08", 44),
    ("llama32_1b_s45", "llama32_1b", "meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08", 45),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--failed-qc-root", type=Path, required=True)
    args = parser.parse_args()
    root, panel = args.run_root, args.panel_dir
    failed_qc = args.failed_qc_root.resolve()
    authoritative = panel.parent / "oral_swing" / AUTHORITATIVE_PREREG
    if sha256_file(authoritative) != AUTHORITATIVE_SHA256:
        raise RuntimeError("authoritative Stage-A pre-registration hash differs from the frozen registration")
    amendment = panel.parent / "oral_swing" / AUTHORITATIVE_AMENDMENT
    if sha256_file(amendment) != AUTHORITATIVE_AMENDMENT_SHA256:
        raise RuntimeError("pre-outcome Stage-A deduplication amendment hash differs from the frozen amendment")
    failed_record = failed_qc / "FAILED_STAGE_A_QC_v1.md"
    if not failed_record.is_file() or not (failed_qc / "manifests").is_dir():
        raise RuntimeError("failed v1 corpus draw and QC record must be preserved before the v2 freeze")
    manifests = root / "manifests"
    index_path, audit_path = manifests / "manifest_index.json", manifests / "overlap_audit.json"
    index, audit = load_json(index_path), load_json(audit_path)
    if not audit.get("passed"):
        raise RuntimeError("refusing Stage-A freeze: overlap audit did not pass")
    if len(index.get("pairs", [])) != 6:
        raise RuntimeError("refusing Stage-A freeze: expected exactly six fixed pairs")
    observed_pairs = [(p["pair_id"], p["family"], p["base"], p.get("revision"), p.get("corpus_seed"))
                      for p in index["pairs"]]
    if observed_pairs != EXPECTED_PAIRS:
        raise RuntimeError("refusing Stage-A freeze: generated pairs differ from the authoritative six-pair panel")
    lock_path = root / "stage_a_lock.json"
    require_new(lock_path)
    source_files = sorted(p for p in panel.iterdir() if p.is_file() and p.suffix in {".py", ".sh", ".md", ".json", ".sh"})
    source_hashes = {p.name: sha256_file(p) for p in source_files}
    external_training = panel.parent / "finetune_lm.py"
    if not external_training.is_file():
        raise FileNotFoundError(f"frozen external training implementation missing: {external_training}")
    artifacts = {"manifests/manifest_index.json": sha256_file(index_path),
                 "manifests/overlap_audit.json": sha256_file(audit_path)}
    for pair in index["pairs"]:
        for key in ("manifest", "train_A", "train_B"):
            artifacts[str(Path(pair[key]).relative_to(root))] = sha256_file(pair[key])
    lock = {
        "schema_version": 1,
        "stage": "A",
        "study_id": index["study_id"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(root),
        "panel_dir": str(panel),
        "panel_spec_sha256": sha256_file(panel / "panel_spec.json"),
        "authoritative_preregistration": str(authoritative),
        "authoritative_preregistration_sha256": sha256_file(authoritative),
        "authoritative_amendment": str(amendment),
        "authoritative_amendment_sha256": sha256_file(amendment),
        "failed_stage_a_qc": {
            "path": str(failed_qc),
            "sha256": sha256_tree(failed_qc),
            "record": str(failed_record),
            "record_sha256": sha256_file(failed_record),
        },
        "manifest_index": str(index_path),
        "pairs": index["pairs"],
        "artifact_hashes": artifacts,
        "source_hashes": source_hashes,
        "external_source_hashes": {str(external_training): sha256_file(external_training)},
        "no_target_merge_before_stage_b": True,
    }
    write_json_atomic(lock_path, lock, mode=0o444)
    print(f"STAGE_A_LOCKED {lock_path} sha256={sha256_file(lock_path)}")


if __name__ == "__main__":
    main()
