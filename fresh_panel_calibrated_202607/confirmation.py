"""External-vault confirmation release and canonical fixed-dose plan checks."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from common import (canonical_json, load_json, promote_bundle, read_spec, sha256_file, sha256_tree,
                    verify_hash, write_json_atomic, write_json_once_or_identical)
from verify_stage_a import verify_stage_a
from build_fresh_manifests import VAULT_BUNDLE
from training_text import training_bytes,verify_training_bytes
from calibration_validation import verify_calibration_lock

RELEASE_BUNDLE="released_confirmation_plan_v1"

def _vault_index(root:Path,panel:Path,vault:Path)->tuple[Path,dict[str,Any],dict[str,Any]]:
    stage_a,_=verify_stage_a(root,panel); commitment=load_json(stage_a["confirmation_commitment"]["path"]); bundle=vault.resolve()/VAULT_BUNDLE; index_path=bundle/"manifest_index.json"
    if (not bundle.is_dir() or sha256_tree(bundle)!=commitment["vault_bundle_tree_sha256"] or not index_path.is_file() or sha256_file(index_path)!=commitment["manifest_index_sha256"]): raise RuntimeError("CONFIRMATION_BLOCKED: explicit vault does not match the Stage-A commitment")
    index=load_json(index_path); spec=read_spec(panel); expected=[row for row in spec["panel"]["blocks"] if row["cohort"]=="confirmation"]
    pairs=index.get("pairs",[])
    if index.get("schema_version")!=2 or index.get("cohort")!="confirmation" or len(pairs)!=12 or [row.get("pair_id") for row in pairs] != [row["pair_id"] for row in expected]: raise RuntimeError("vault confirmation index is not exact s76--s87 order")
    if [row.get("family") for row in pairs] != [row["family"] for row in expected] or {row["family"] for row in pairs}!={"olmo2_1b","qwen3_17b","llama32_1b"} or any(sum(row["family"]==family for row in pairs)!=4 for family in ("olmo2_1b","qwen3_17b","llama32_1b")): raise RuntimeError("vault confirmation family allocation differs from frozen four-per-family design")
    for supplied,frozen in zip(pairs,expected):
        for key in ("pair_id","family","base","revision","corpus_seed","training_seed","cohort"):
            if supplied.get(key)!=frozen.get(key): raise RuntimeError(f"vault confirmation metadata changed: {frozen['pair_id']}/{key}")
        manifest=bundle/supplied.get("manifest_file","")
        if manifest.parent!=bundle or not manifest.is_file() or sha256_file(manifest)!=supplied.get("manifest_sha256"): raise RuntimeError(f"vault manifest hash/path invalid: {frozen['pair_id']}")
    return bundle,index,commitment

def _canonical_plan(root:Path,panel:Path,bundle:Path,index:dict[str,Any],lock:dict[str,Any],release:Path)->dict[str,Any]:
    cells=[]
    for pair in index["pairs"]:
        choice=lock["selected_by_family"][pair["family"]]; item={key:pair[key] for key in ("pair_id","family","base","revision","corpus_seed","training_seed")}
        item.update({"cell_id":f"{pair['pair_id']}_p{choice['effective_passes']}","effective_passes":choice["effective_passes"],"epochs":choice["epochs"],"repetition":choice["repetition"],"manifest_file":pair["manifest_file"],"manifest_sha256":pair["manifest_sha256"]})
        for role in ("A","B"):
            file=release/"training"/f"{pair['pair_id']}_p{choice['effective_passes']}_train_{role}.txt"
            if not file.is_file(): raise RuntimeError(f"released confirmation training text missing: {file}")
            verify_training_bytes(file,load_json(bundle/pair["manifest_file"]),pair,choice,role,sha256_file(file))
            item[f"train_{role}_file"]=str(file.relative_to(release)); item[f"train_{role}_sha256"]=sha256_file(file); item[f"parent_{role}"]=str(root/"parents"/"confirmation"/pair["pair_id"]/f"p{choice['effective_passes']}"/f"parent_{role}")
        cells.append(item)
    return {"schema_version":2,"stage":"confirmation-fixed-dose-plan","stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"confirmation_manifest_index_sha256":sha256_file(bundle/"manifest_index.json"),"fixed_dose_by_family":lock["selected_by_family"],"cells":cells,"within_block_selector":False,"target_merges_forbidden_until_forecast_seal":True,"confirmation_plaintext_location":"external_vault_only"}

def release_confirmation(root:Path,panel:Path,vault:Path)->Path:
    lock=verify_calibration_lock(root,panel); bundle,index,_=_vault_index(root,panel,vault); release_destination=vault.resolve()/RELEASE_BUNDLE
    def build_release(release:Path)->None:
        for pair in index["pairs"]:
            choice=lock["selected_by_family"][pair["family"]]; rows=load_json(bundle/pair["manifest_file"])
            for role in ("A","B"):
                target=release/"training"/f"{pair['pair_id']}_p{choice['effective_passes']}_train_{role}.txt"; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(training_bytes(rows,pair,choice,role))
        write_json_atomic(release/"confirmation_plan.json",_canonical_plan(root,panel,bundle,index,lock,release),mode=0o444)
    release=promote_bundle(release_destination,build_release); plan_path=release/"confirmation_plan.json"; plan=load_json(plan_path); expected=_canonical_plan(root,panel,bundle,index,lock,release)
    if canonical_json(plan)!=canonical_json(expected): raise RuntimeError("released confirmation plan is not canonical/committed")
    record={"schema_version":2,"stage":"confirmation-release","stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"confirmation_manifest_index_sha256":sha256_file(bundle/"manifest_index.json"),"vault_release_bundle":str(release),"vault_release_bundle_sha256":sha256_tree(release),"plan_sha256":sha256_file(plan_path),"cell_count":12,"plaintext_in_run_root":False}
    root_record=root/"confirmation_release.json"; write_json_once_or_identical(root_record,record,mode=0o444)
    return root_record

def verify_confirmation_plan(root:Path,panel:Path,vault:Path)->dict[str,Any]:
    lock=verify_calibration_lock(root,panel); bundle,index,_=_vault_index(root,panel,vault); record_path=root/"confirmation_release.json"; record=load_json(record_path); release=vault.resolve()/RELEASE_BUNDLE
    required={"schema_version","stage","stage_a_lock_sha256","calibration_lock_sha256","confirmation_manifest_index_sha256","vault_release_bundle","vault_release_bundle_sha256","plan_sha256","cell_count","plaintext_in_run_root"}
    if set(record)!=required or record.get("stage")!="confirmation-release" or record.get("stage_a_lock_sha256")!=sha256_file(root/"stage_a_lock.json") or record.get("calibration_lock_sha256")!=sha256_file(root/"calibration"/"calibration_lock.json") or record.get("confirmation_manifest_index_sha256")!=sha256_file(bundle/"manifest_index.json") or Path(record.get("vault_release_bundle",""))!=release or record.get("vault_release_bundle_sha256")!=sha256_tree(release) or record.get("cell_count")!=12 or record.get("plaintext_in_run_root") is not False: raise RuntimeError("confirmation release record is invalid/tampered")
    plan_path=release/"confirmation_plan.json"; verify_hash(plan_path,record["plan_sha256"],"released confirmation plan"); plan=load_json(plan_path); expected=_canonical_plan(root,panel,bundle,index,lock,release)
    if canonical_json(plan)!=canonical_json(expected): raise RuntimeError("confirmation plan differs from exact committed canonical plan")
    return plan

def confirmation_manifest_path(vault:Path,cell:dict[str,Any])->Path:
    path=vault.resolve()/VAULT_BUNDLE/cell["manifest_file"]
    if path.parent != vault.resolve()/VAULT_BUNDLE or not path.is_file() or sha256_file(path)!=cell["manifest_sha256"]:
        raise RuntimeError("confirmation manifest path/hash differs from canonical plan")
    return path

def confirmation_training_path(vault:Path,cell:dict[str,Any],role:str)->Path:
    path=vault.resolve()/RELEASE_BUNDLE/cell[f"train_{role}_file"]
    if not path.is_file() or sha256_file(path)!=cell[f"train_{role}_sha256"]:
        raise RuntimeError("confirmation training text hash differs from canonical plan")
    return path
