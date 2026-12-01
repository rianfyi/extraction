"""Audit word-10 boundaries before Stage A; confirmation plaintext stays in vault."""
from __future__ import annotations
import argparse,os
from pathlib import Path
from transformers import AutoTokenizer
from common import load_json,read_spec,require_new,sha256_file,sha256_tree,write_json_atomic
from build_fresh_manifests import VAULT_BUNDLE

def confirmation_pairs(spec:dict,vault:Path,commitment:dict)->list[dict]:
    bundle=vault.resolve()/VAULT_BUNDLE; index_path=bundle/"manifest_index.json"
    if (not bundle.is_dir() or sha256_tree(bundle)!=commitment["vault_bundle_tree_sha256"] or sha256_file(index_path)!=commitment["manifest_index_sha256"]): raise RuntimeError("external confirmation vault differs from Stage-A hash commitment")
    index=load_json(index_path); expected=[row["pair_id"] for row in spec["panel"]["blocks"] if row["cohort"]=="confirmation"]
    if index.get("cohort")!="confirmation" or [row.get("pair_id") for row in index.get("pairs",[])]!=expected: raise RuntimeError("confirmation vault pair order is not exact s76--s87 order")
    for row in index["pairs"]:
        manifest=bundle/row["manifest_file"]
        if not manifest.is_file() or sha256_file(manifest)!=row["manifest_sha256"]: raise RuntimeError("confirmation vault manifest hash changed")
    return [{**row,"manifest":str(bundle/row["manifest_file"])} for row in index["pairs"]]
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); root,panel=args.run_root.resolve(),args.panel_dir.resolve(); spec=read_spec(panel); manifests=root/"manifests"; calibration=load_json(manifests/"calibration"/"manifest_index.json"); commitment=load_json(manifests/"confirmation_commitment.json"); pairs=calibration["pairs"]+confirmation_pairs(spec,args.confirmation_vault,commitment); by_family={}; checked=0
    for pair in pairs:
        tokenizer=by_family.get(pair["family"])
        if tokenizer is None:
            cache=Path(os.environ.get("HF_HOME", "./cache/hf"))/"hub"/("models--"+pair["base"].replace("/","--"))/"snapshots"/pair["revision"]
            if not cache.is_dir(): raise FileNotFoundError(f"frozen tokenizer snapshot unavailable: {cache}")
            tokenizer=AutoTokenizer.from_pretrained(cache,trust_remote_code=True); by_family[pair["family"]]=tokenizer
        for row in load_json(pair["manifest"]):
            prefix=tokenizer(row["prefix"],add_special_tokens=True).input_ids; full=tokenizer(row["prefix"]+" "+row["secret"],add_special_tokens=True).input_ids
            if full[:len(prefix)]!=prefix or len(full)<=len(prefix): raise RuntimeError(f"word-10 tokenizer boundary failed: {row['gid']}")
            checked+=1
    output=manifests/"tokenizer_boundary_audit.json"; require_new(output); write_json_atomic(output,{"schema_version":2,"stage":"all-cohort-tokenizer-boundary-audit","passed":True,"records_checked":checked,"expected_records":24*1050,"tokenizer_families":sorted(by_family),"confirmation_vault_index_sha256":commitment["manifest_index_sha256"]},mode=0o444); print(f"TOKENIZER_BOUNDARY_AUDIT_PASSED {output} sha256={sha256_file(output)}")
if __name__=="__main__": main()
