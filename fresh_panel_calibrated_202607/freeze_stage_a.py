"""Freeze calibration-visible artifacts and a hash-only confirmation commitment."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
from common import (load_json, panel_cardinalities, read_spec, require_finalized_preregistration, require_new, sha256_file, text_digest, write_json_atomic)
from prepare_prior_inventory import verify_prior_inventory
from training_text import verify_training_bytes

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args()
    root,panel=args.run_root.resolve(),args.panel_dir.resolve(); spec=read_spec(panel); preregistration=require_finalized_preregistration(panel,spec); counts=panel_cardinalities(spec)
    for forbidden in ("parents","calibration","confirmation","actual"):
        if (root/forbidden).exists(): raise RuntimeError(f"refusing Stage-A lock after model-stage path exists: {root/forbidden}")
    manifests=root/"manifests"; cal_path=manifests/"calibration"/"manifest_index.json"; commitment_path=manifests/"confirmation_commitment.json"; audit_path=manifests/"overlap_audit.json"; tokenizer_path=manifests/"tokenizer_boundary_audit.json"
    calibration,commitment,audit,tokenizer_audit=load_json(cal_path),load_json(commitment_path),load_json(audit_path),load_json(tokenizer_path)
    inventory=audit.get("prior_inventory",{}); inventory_path=Path(inventory.get("path",""))
    if (not audit.get("passed") or audit.get("selected_documents")!=counts["document_count"] or audit.get("unique_selected_documents")!=counts["document_count"] or inventory.get("entry_count")!=191 or not inventory_path.is_file() or sha256_file(inventory_path)!=inventory.get("sha256")):
        raise RuntimeError("Stage-A freshness/prior-inventory invariant failed")
    if tokenizer_audit.get("passed") is not True or tokenizer_audit.get("records_checked") != counts["document_count"]:
        raise RuntimeError("Stage-A tokenizer-boundary audit does not cover every fresh record")
    verify_prior_inventory(inventory_path)
    if (calibration.get("cohort")!="calibration" or len(calibration.get("pairs",[]))!=12 or len(calibration.get("dose_cells",[]))!=60 or commitment.get("cohort")!="confirmation" or commitment.get("block_count")!=12 or not isinstance(commitment.get("manifest_index_sha256"),str)):
        raise RuntimeError("Stage-A cohort cardinality/commitment invariant failed")
    records=[]
    artifacts={"prior_inventory.json":sha256_file(inventory_path),"manifests/overlap_audit.json":sha256_file(audit_path),"manifests/tokenizer_boundary_audit.json":sha256_file(tokenizer_path),"manifests/calibration/manifest_index.json":sha256_file(cal_path),"manifests/confirmation_commitment.json":sha256_file(commitment_path)}
    for pair in calibration["pairs"]:
        rows=load_json(pair["manifest"]); records.extend(rows); artifacts[str(Path(pair["manifest"]).resolve().relative_to(root))]=sha256_file(pair["manifest"])
        for cell in pair["dose_cells"]:
            for role in ("A","B"):
                train=Path(cell[f"train_{role}"]); verify_training_bytes(train,rows,pair,cell,role,cell[f"train_{role}_sha256"]); artifacts[str(train.resolve().relative_to(root))]=sha256_file(train)
    if len(records)!=12*counts["records_per_block"] or len({row["doc_sha256"] for row in records})!=len(records): raise RuntimeError("calibration manifests do not contain exact unique documents")
    lock_path=root/"stage_a_lock.json"; require_new(lock_path)
    source={item.name:sha256_file(item) for item in sorted(panel.iterdir()) if item.is_file() and item.suffix in {".py",".sh",".sh",".md",".json"}}
    lock={"schema_version":1,"stage":"A-calibration-visible","created_utc":datetime.now(timezone.utc).isoformat(),"study_id":spec["study_id"],"run_root":str(root),"panel_dir":str(panel),"panel_spec_sha256":sha256_file(panel/"panel_spec.json"),"preregistration":preregistration,"prior_inventory":inventory,"cardinalities":counts,"calibration_manifest_index":str(cal_path),"confirmation_commitment":{"path":str(commitment_path),"sha256":sha256_file(commitment_path),"manifest_index_sha256":commitment["manifest_index_sha256"],"block_count":12},"artifact_hashes":artifacts,"source_hashes":source,"calibration_may_only_use_calibration_manifest_index":True,"confirmation_inaccessible_to_calibration_beyond_hash_commitment":True,"target_merges_forbidden_before_confirmation_forecast_seal":True}
    write_json_atomic(lock_path,lock,mode=0o444); print(f"STAGE_A_LOCKED {lock_path} sha256={sha256_file(lock_path)}")
if __name__=="__main__": main()
