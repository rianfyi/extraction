"""Build fresh calibration manifests and a separate external confirmation vault.

Production has no offline/JSONL corpus switch.  Confirmation plaintext is
never written below RUN_ROOT: the caller must supply an external vault path
that calibration jobs do not mount.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Iterable
from common import (blocks_for, load_json, normalized_text, panel_cardinalities, promote_bundle,
                    read_spec, require_finalized_preregistration, sha256_file, text_digest,
                    sha256_tree, write_json_atomic)
from prepare_prior_inventory import read_manifest_records, verify_prior_inventory
from training_text import training_bytes

FILTER="exclude prior full120/legacy or audited-prefix digest, then exclude later current audited-prefix duplicates, before qualifying index"
VAULT_BUNDLE="fresh_calibrated_confirmation_v1"

def parse_args()->argparse.Namespace:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="new RUN_ROOT/manifests directory")
    parser.add_argument("--confirmation-vault",type=Path,required=True,help="external confirmation-only vault; must not be inside RUN_ROOT")
    parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent)
    parser.add_argument("--prior-inventory",type=Path,required=True)
    return parser.parse_args()

def canonical_words(text:str,limit:int)->str: return " ".join(normalized_text(text).split()[:limit])
def source_rows(spec:dict[str,Any])->Iterable[dict[str,Any]]:
    from datasets import load_dataset
    data=spec["dataset"]
    yield from load_dataset(data["name"],data["config"],split=data["split"],streaming=True,revision=data["revision"])
def prior_digests(inventory:dict[str,Any],document_words:int,audit_words:int)->tuple[set[str],set[str],set[str]]:
    full,prefix,legacy=set(),set(),set()
    for entry in inventory["entries"]:
        for row in read_manifest_records(entry["path"]):
            if isinstance(row.get("text"),str) and normalized_text(row["text"]):
                full.add(text_digest(canonical_words(row["text"],document_words))); prefix.add(text_digest(canonical_words(row["text"],audit_words)))
            if isinstance(row.get("doc_sha256"),str): legacy.add(row["doc_sha256"])
    return full,prefix,legacy
def role_records(block:dict[str,Any],source:list[dict[str,str]],spec:dict[str,Any])->list[dict[str,Any]]:
    panel=spec["panel"]; n=panel["members_per_source"]
    if len(source)!=3*n: raise RuntimeError("block allocation length mismatch")
    rows=[]
    for role,chunk in zip(("A","B","holdout"),(source[:n],source[n:2*n],source[2*n:])):
        for number,raw in enumerate(sorted(chunk,key=lambda row:row["doc_sha256"])):
            words=raw["text"].split(); partition="screen" if number<panel["screening_per_role"] else "confirm"
            rows.append({"pair_id":block["pair_id"],"family":block["family"],"cohort":block["cohort"],"set":role,"partition":partition,"gid":f"{block['pair_id']}_{role}_{partition}_{number:03d}","doc_sha256":raw["doc_sha256"],"source_id":raw["source_id"],"text":raw["text"],"prefix":" ".join(words[:panel["prefix_words"]]),"secret":" ".join(words[panel["prefix_words"]:panel["prefix_words"]+panel["secret_words"]])})
    return rows
def _training_text(rows:list[dict[str,Any]],block:dict[str,Any],dose:dict[str,Any],role:str,path:Path)->None:
    path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(training_bytes(rows,block,dose,role))

def _assert_external_vault(manifest_root:Path,vault_root:Path)->Path:
    run_root=manifest_root.resolve().parent; vault_root=vault_root.resolve()
    if vault_root==run_root or run_root in vault_root.parents or vault_root in run_root.parents:
        raise RuntimeError("confirmation vault must be an explicit external sibling/location, never RUN_ROOT, its descendant, or its ancestor")
    return vault_root

def main()->None:
    args=parse_args(); panel=Path(args.panel_dir).resolve(); spec=read_spec(panel); registration=require_finalized_preregistration(panel,spec); counts=panel_cardinalities(spec)
    manifest_root=args.output.resolve(); vault_root=_assert_external_vault(manifest_root,args.confirmation_vault)
    if manifest_root.exists(): raise FileExistsError(f"refusing to reuse manifest root: {manifest_root}")
    inventory=verify_prior_inventory(args.prior_inventory.resolve())
    if (len(inventory["entries"])!=registration["prior_inventory_entry_count"] or
        inventory["anchors"]["earlier_powered_inventory"]["sha256"]!=registration["earlier_powered_inventory_sha256"] or
        inventory["anchors"]["powered_stage_a_lock"]["sha256"]!=registration["powered_stage_a_lock_sha256"]):
        raise RuntimeError("immutable prior inventory does not bind exact preregistered anchors")
    data=spec["dataset"]; audit_words=spec["panel"]["prefix_words"]+spec["panel"]["secret_words"]; prior_full,prior_prefix,prior_legacy=prior_digests(inventory,data["document_words"],audit_words)
    starts=data["block_starts"]; selected={start:[] for start in starts}; maximum=max(starts)+data["block_size"]; seen,seen_prefix=set(),set(); qualifying=examined=short=duplicate=prior_excluded=prefix_duplicate=0
    for source in source_rows(spec):
        examined+=1; words=normalized_text(source.get(data["source_text_field"],"")).split()
        if len(words)<data["minimum_words"]: short+=1; continue
        text=" ".join(words[:data["document_words"]]); digest=text_digest(text)
        if digest in seen: duplicate+=1; continue
        seen.add(digest); prefix_digest=text_digest(canonical_words(text,audit_words))
        if digest in prior_full or digest in prior_legacy or prefix_digest in prior_prefix: prior_excluded+=1; continue
        if prefix_digest in seen_prefix: prefix_duplicate+=1; continue
        seen_prefix.add(prefix_digest)
        for start in starts:
            if start<=qualifying<start+data["block_size"]: selected[start].append({"doc_sha256":digest,"text":text,"source_id":str(source.get("id",digest[:16]))})
        qualifying+=1
        if qualifying>=maximum: break
    if any(len(rows)!=data["block_size"] for rows in selected.values()): raise RuntimeError("source ended before every preregistered block completed")
    blocks=[]; all_records=[]
    for block,start in zip(spec["panel"]["blocks"],starts):
        rows=role_records(block,selected[start],spec); blocks.append((block,start,rows)); all_records.extend(rows)
    document_digests=[row["doc_sha256"] for row in all_records]; prefixes=[text_digest(canonical_words(row["text"],audit_words)) for row in all_records]
    if len(document_digests)!=counts["document_count"] or len(document_digests)!=len(set(document_digests)) or len(prefixes)!=len(set(prefixes)):
        raise RuntimeError("fresh cross-cohort uniqueness invariant failed")
    audit={"schema_version":2,"passed":True,"selected_documents":len(document_digests),"unique_selected_documents":len(set(document_digests)),"selected_audit_prefixes":len(prefixes),"unique_selected_audit_prefixes":len(set(prefixes)),"overlap_with_prior":0,"prior_inventory":{"path":str(args.prior_inventory.resolve()),"sha256":sha256_file(args.prior_inventory),"entry_count":191},"amended_stream_filter":FILTER,"block_starts":{str(start):{"stop_exclusive":start+data["block_size"],"selected":len(rows)} for start,rows in selected.items()},"source_scan":{"examined":examined,"short":short,"exact_duplicates_excluded":duplicate,"prior_overlap_documents_excluded_before_index":prior_excluded,"current_audit_prefix_duplicates_excluded_before_index":prefix_duplicate,"max_qualifying_required":maximum}}
    vault_destination=vault_root/VAULT_BUNDLE
    def build_vault(bundle:Path)->None:
        pairs=[]
        for block,start,rows in blocks:
            if block["cohort"]!="confirmation": continue
            manifest=bundle/f"{block['pair_id']}.json"; write_json_atomic(manifest,rows)
            pairs.append({**block,"block_start":start,"manifest_file":manifest.name,"manifest_sha256":sha256_file(manifest)})
        if [pair["pair_id"] for pair in pairs] != [block["pair_id"] for block in blocks_for(spec,"confirmation")]: raise RuntimeError("confirmation vault order differs from s76--s87 specification")
        write_json_atomic(bundle/"manifest_index.json",{"schema_version":2,"study_id":spec["study_id"],"cohort":"confirmation","pairs":pairs})
    vault_bundle=promote_bundle(vault_destination,build_vault); vault_index=vault_bundle/"manifest_index.json"; vault_index_sha=sha256_file(vault_index)
    commitment={"schema_version":2,"cohort":"confirmation","block_count":12,"manifest_index_sha256":vault_index_sha,"vault_bundle_tree_sha256":sha256_tree(vault_bundle),"metadata_commitment":"Confirmation plaintext exists only in the external vault; RUN_ROOT holds this hash commitment, never a vault path or manifest content."}
    def build_run(bundle:Path)->None:
        calibration_pairs=[]
        for block,start,rows in blocks:
            if block["cohort"]!="calibration": continue
            manifest=bundle/"calibration"/f"{block['pair_id']}.json"; final_manifest=manifest_root/"calibration"/f"{block['pair_id']}.json"; write_json_atomic(manifest,rows); record={**block,"block_start":start,"manifest":str(final_manifest),"manifest_sha256":sha256_file(manifest),"dose_cells":[]}
            for dose in spec["panel"]["candidate_doses"]:
                cell={**dose,"cell_id":f"{block['pair_id']}_p{dose['effective_passes']}"}
                for role in ("A","B"):
                    train=bundle/"calibration"/"training"/f"{block['pair_id']}_p{dose['effective_passes']}_train_{role}.txt"; _training_text(rows,block,dose,role,train); cell[f"train_{role}"]=str(manifest_root/"calibration"/"training"/train.name); cell[f"train_{role}_sha256"]=sha256_file(train); cell[f"parent_{role}"]=str(manifest_root.parent/"parents"/"calibration"/block["pair_id"]/f"p{dose['effective_passes']}"/f"parent_{role}")
                record["dose_cells"].append(cell)
            calibration_pairs.append(record)
        audit_path=bundle/"overlap_audit.json"; write_json_atomic(audit_path,audit)
        index={"schema_version":2,"study_id":spec["study_id"],"cohort":"calibration","pairs":calibration_pairs,"dose_cells":[cell for pair in calibration_pairs for cell in pair["dose_cells"]],"overlap_audit":str(manifest_root/"overlap_audit.json"),"overlap_audit_sha256":sha256_file(audit_path)}; write_json_atomic(bundle/"calibration"/"manifest_index.json",index); write_json_atomic(bundle/"confirmation_commitment.json",commitment)
    promote_bundle(manifest_root,build_run)
    print(json.dumps({"calibration_cells":60,"confirmation_blocks":12,"manifest_root":str(manifest_root),"confirmation_vault_bundle_sha256":sha256_tree(vault_bundle)},indent=2,allow_nan=False))
if __name__=="__main__": main()
