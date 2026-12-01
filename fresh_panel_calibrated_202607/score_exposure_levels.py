"""Score one calibration dose cell on endpoint NLLs only.

This module intentionally imports neither confirmation release/forecast code
nor any merge utility.  It reads only the Stage-A calibration manifest index.
"""
from __future__ import annotations
import argparse, os
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import load_json,sha256_file,write_json_atomic
from scoring import score_endpoints
from verify_stage_a import verify_stage_a
from parent_artifacts import parent_checkpoint_hash,verify_parent_completion
from calibration_validation import validate_calibration_cell

def _records(rows:list[dict], per_role:int)->list[dict]:
    selected=[row for row in rows if row.get("partition")=="screen" and row.get("set") in {"A","holdout"}]
    counts={role:sum(row["set"]==role for row in selected) for role in ("A","holdout")}
    if counts!={"A":per_role,"holdout":per_role} or len({row["gid"] for row in selected})!=len(selected): raise RuntimeError("calibration requires exact unique A/holdout screening records")
    return selected
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--cell-index",type=int,required=True); parser.add_argument("--batch-size",type=int,default=int(os.environ.get("CALIBRATION_BATCH","2"))); args=parser.parse_args()
    root=args.run_root.resolve(); panel=Path(__file__).parent.resolve(); _,index=verify_stage_a(root,panel)
    if not 0<=args.cell_index<len(index["dose_cells"]): raise IndexError("calibration dose-cell index outside frozen range")
    cell=index["dose_cells"][args.cell_index]; pair=next(item for item in index["pairs"] if item["pair_id"]==cell["cell_id"].rsplit("_p",1)[0]); out=root/"calibration"/f"{cell['cell_id']}.endpoint.json"
    parent_a,parent_b=Path(cell["parent_A"]),Path(cell["parent_B"])
    for role,parent in (("A",parent_a),("B",parent_b)):
        verify_parent_completion(parent,{"cohort":"calibration","cell_id":cell["cell_id"],"pair_id":pair["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":None})
    if out.exists():
        validate_calibration_cell(root,panel,cell["cell_id"])
        print(f"CALIBRATION_ENDPOINT_ALREADY_COMPLETE {out}"); return
    rows=_records(load_json(pair["manifest"]),100)
    model_a=AutoModelForCausalLM.from_pretrained(parent_a,torch_dtype="auto",trust_remote_code=True).to("cuda").eval(); model_b=AutoModelForCausalLM.from_pretrained(parent_b,torch_dtype="auto",trust_remote_code=True).to("cuda").eval(); tokenizer=AutoTokenizer.from_pretrained(parent_a,trust_remote_code=True); tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    raw=score_endpoints(model_a,model_b,tokenizer,rows,args.batch_size)
    result={"schema_version":1,"stage":"calibration-endpoint-only","cell_id":cell["cell_id"],"pair_id":pair["pair_id"],"family":pair["family"],"effective_passes":cell["effective_passes"],"epochs":cell["epochs"],"repetition":cell["repetition"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"manifest_sha256":sha256_file(pair["manifest"]),"parent_checkpoint_sha256":{"A":parent_checkpoint_hash(parent_a),"B":parent_checkpoint_hash(parent_b)},"a_auc":raw["a_auc"],"b_on_a_auc":raw["b_auc"],"record_scores":{"ids":raw["record_ids"],"endpoint_nll_a":raw["endpoint_nll_a"],"endpoint_nll_b":raw["endpoint_nll_b"]},"target_merges_loaded":False,"full_vocabulary_logits_deposited":False}
    write_json_atomic(out,result,mode=0o444); print(f"CALIBRATION_ENDPOINT_DONE {out} sha256={sha256_file(out)}")
if __name__=="__main__": main()
