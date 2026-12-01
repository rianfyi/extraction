"""Verify the calibration-visible Stage-A lock without opening confirmation data."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import load_json,panel_cardinalities,require_finalized_preregistration,sha256_file,verify_hash
from training_text import verify_training_bytes

def verify_stage_a(root:Path,panel:Path)->tuple[dict,dict]:
    lock_path=root/"stage_a_lock.json"; lock=load_json(lock_path)
    if lock.get("schema_version")!=1 or lock.get("stage")!="A-calibration-visible" or lock.get("confirmation_inaccessible_to_calibration_beyond_hash_commitment") is not True: raise RuntimeError("missing calibrated Stage-A firewall lock")
    verify_hash(panel/"panel_spec.json",lock["panel_spec_sha256"],"panel specification"); spec=load_json(panel/"panel_spec.json")
    if lock.get("cardinalities")!=panel_cardinalities(spec): raise RuntimeError("Stage-A cardinalities differ from calibrated specification")
    preregistration=lock.get("preregistration",{}); expected_preregistration=require_finalized_preregistration(panel,spec)
    if preregistration != expected_preregistration: raise RuntimeError("Stage-A lock lacks the immutable finalized source/anchor hash bundle")
    verify_hash(preregistration["path"],preregistration["sha256"],"preregistration"); verify_hash(preregistration["checksum_path"],preregistration["checksum_sha256"],"preregistration checksum")
    inventory=lock.get("prior_inventory",{}); verify_hash(inventory["path"],inventory["sha256"],"prior inventory")
    commitment=lock.get("confirmation_commitment",{}); verify_hash(commitment["path"],commitment["sha256"],"confirmation commitment")
    for relative,digest in lock.get("artifact_hashes",{}).items(): verify_hash(root/relative,digest,f"Stage-A artifact {relative}")
    for name,digest in lock.get("source_hashes",{}).items(): verify_hash(panel/name,digest,f"Stage-A source {name}")
    index=load_json(lock["calibration_manifest_index"])
    if index.get("cohort")!="calibration" or len(index.get("pairs",[]))!=12 or len(index.get("dose_cells",[]))!=60: raise RuntimeError("invalid calibration manifest index")
    for pair in index["pairs"]:
        rows=load_json(pair["manifest"])
        for cell in pair.get("dose_cells",[]):
            for role in ("A","B"):
                path=Path(cell[f"train_{role}"])
                verify_training_bytes(path,rows,pair,cell,role,cell[f"train_{role}_sha256"])
    return lock,index
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); verify_stage_a(args.run_root.resolve(),args.panel_dir.resolve()); print(f"STAGE_A_VERIFIED {args.run_root/'stage_a_lock.json'} sha256={sha256_file(args.run_root/'stage_a_lock.json')}")
if __name__=="__main__": main()
