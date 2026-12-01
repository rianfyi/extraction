"""Only target entry point: verifies vault/plan/seal and marks no-retry first."""
from __future__ import annotations
import argparse,json,os
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import load_json,require_new,sha256_file,verify_hash,write_json_atomic
from confirmation import confirmation_manifest_path,verify_confirmation_plan
from forecast_stage_b import confirmation_id_map,confirmation_records,stage_b_code_hashes
from parent_artifacts import parent_checkpoint_hash,verify_parent_completion
from scoring import auc_lower,batches,tpr_at_one_percent
from seal_stage_b import forecast_lock
SETS=("A","B","holdout")

def verify_forecast_lock(root:Path,panel:Path,vault:Path,cell_id:str)->tuple[dict,dict,dict,Path]:
    plan=verify_confirmation_plan(root,panel,vault); lock,lock_path=forecast_lock(root); expected={cell["cell_id"] for cell in plan["cells"]}; plan_sha=load_json(root/"confirmation_release.json")["plan_sha256"]
    if (lock.get("schema_version")!=2 or lock.get("stage")!="confirmation-forecasts-sealed" or lock.get("stage_a_lock_sha256")!=sha256_file(root/"stage_a_lock.json") or lock.get("calibration_lock_sha256")!=sha256_file(root/"calibration"/"calibration_lock.json") or lock.get("expected_cell_count")!=12 or set(lock.get("expected_cell_ids",[]))!=expected or lock.get("all_12_forecasts_sealed_before_108_target_merges") is not True or lock.get("confirmation_plan_sha256")!=plan_sha or lock.get("code_hashes")!=stage_b_code_hashes(panel) or set(lock.get("cell_files",{}))!=expected or set(lock.get("manifest_hashes",{}))!=expected or set(lock.get("checkpoint_hashes",{}))!=expected or cell_id not in expected): raise RuntimeError("TARGET_MERGES_BLOCKED: invalid/incomplete global forecast seal")
    deposit=Path(lock["predictions_path"]); verify_hash(deposit,lock["predictions_sha256"],"forecast deposit"); value=load_json(deposit)
    if value.get("stage")!="confirmation-forecast-deposit" or set(value.get("forecasts",{}))!=expected: raise RuntimeError("TARGET_MERGES_BLOCKED: forecast deposit coverage failure")
    cell=next(item for item in plan["cells"] if item["cell_id"]==cell_id); forecast=value["forecasts"][cell_id]; file=lock["cell_files"][cell_id]; manifest=confirmation_manifest_path(vault,cell)
    if (not Path(file["path"]).is_file() or sha256_file(file["path"])!=file["sha256"] or load_json(file["path"])!=forecast or forecast.get("manifest_sha256")!=sha256_file(manifest) or forecast.get("parent_checkpoint_sha256")!={"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))}): raise RuntimeError("TARGET_MERGES_BLOCKED: forecast provenance changed")
    expected_ids=confirmation_id_map(confirmation_records(load_json(manifest),250)); scores=forecast.get("record_scores",{})
    if set(scores)!=set(SETS) or any(scores.get(role,{}).get("ids")!=expected_ids[role] for role in SETS): raise RuntimeError("TARGET_MERGES_BLOCKED: forecast IDs differ from canonical confirmation manifest order")
    for role in ("A","B"):
        verify_parent_completion(Path(cell[f"parent_{role}"]),{"cohort":"confirmation","cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json")})
    return cell,lock,forecast,lock_path
def started_marker(root:Path,cell:dict,lock_path:Path,vault:Path)->tuple[Path,str]:
    path=root/"actual"/"started"/f"{cell['cell_id']}.started.json"; path.parent.mkdir(parents=True,exist_ok=True); value={"schema_version":2,"stage":"confirmation-target-merges-started","started_utc":datetime.now(timezone.utc).isoformat(),"cell_id":cell["cell_id"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"forecast_lock_sha256":sha256_file(lock_path),"manifest_sha256":sha256_file(confirmation_manifest_path(vault,cell)),"parents":{"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))},"job_env":{key:os.environ[key] for key in ("JOB_ID","ARRAY_JOB_ID","TASK_ID") if key in os.environ}}
    try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o444)
    except FileExistsError as error: raise FileExistsError(f"TARGET_MERGE_RETRY_BLOCKED by immutable marker: {path}") from error
    with os.fdopen(fd,"w",encoding="utf-8") as handle: json.dump(value,handle,indent=2,sort_keys=True,allow_nan=False); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    return path,sha256_file(path)
def base_snapshot(cell:dict)->Path:
    root=Path(os.environ.get("HF_HOME", "./cache/hf"))/"hub"/("models--"+cell["base"].replace("/","--"))/"snapshots"/cell["revision"]
    if not root.is_dir(): raise FileNotFoundError(f"frozen base checkpoint unavailable: {root}")
    return root
def merge_state(base:dict[str,torch.Tensor],a:dict[str,torch.Tensor],b:dict[str,torch.Tensor],weight:float)->dict[str,torch.Tensor]:
    if set(base)!=set(a) or set(base)!=set(b): raise RuntimeError("base/parent state keys differ")
    result={}
    for key,value in base.items():
        if value.shape!=a[key].shape or a[key].shape!=b[key].shape: raise RuntimeError(f"state shape mismatch: {key}")
        result[key]=((1-weight)*a[key].float()+weight*b[key].float()).to(dtype=torch.bfloat16) if value.is_floating_point() else value.clone()
    return result
@torch.inference_mode()
def score(model:Any,tokenizer:Any,records:list[dict],batch_size:int)->dict:
    nll={role:[] for role in SETS}; extract={role:[] for role in SETS}; device=model.get_input_embeddings().weight.device
    for chunk,ids,attention,full_ids,prefixes in batches(records,tokenizer,batch_size):
        logits=model(ids.to(device),attention_mask=attention.to(device)).logits
        for index,(row,full,prefix) in enumerate(zip(chunk,full_ids,prefixes)):
            targets=torch.tensor(full[prefix:],device=device); values=logits[index,prefix-1:prefix-1+len(targets)].float(); correct=values.gather(1,targets[:,None]).squeeze(1); nll[row["set"]].append(float((torch.logsumexp(values,-1)-correct).mean())); other=values.clone(); other.scatter_(1,targets[:,None],float("-inf")); extract[row["set"]].append(float(bool(torch.all(correct>other.max(-1).values))))
    return {"nll":nll,"tf_all_margin_positive":extract}
def summarize(raw:dict,weights:list[float])->dict:
    result={"A":[],"B":[]}
    for member in ("A","B"):
        for weight in weights:
            key=str(weight); result[member].append({"weight_on_b":weight,"actual_auc":auc_lower(raw["nll"][member][key],raw["nll"]["holdout"][key]),"actual_tpr_1pct":tpr_at_one_percent(raw["nll"][member][key],raw["nll"]["holdout"][key]),"actual_tf_all_margin_positive":float(np.mean(raw["tf_all_margin_positive"][member][key])),"n_member":len(raw["nll"][member][key]),"n_holdout":len(raw["nll"]["holdout"][key])})
    return result
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--cell-index",type=int,required=True); parser.add_argument("--batch-size",type=int,default=int(os.environ.get("ACTUAL_BATCH","2"))); args=parser.parse_args(); root,panel,vault=args.run_root.resolve(),Path(__file__).parent.resolve(),args.confirmation_vault.resolve(); plan=verify_confirmation_plan(root,panel,vault)
    if not 0<=args.cell_index<len(plan["cells"]): raise IndexError("target cell index outside all-12 confirmation plan")
    cell,lock,forecast,lock_path=verify_forecast_lock(root,panel,vault,plan["cells"][args.cell_index]["cell_id"]); output=root/"actual"/f"{cell['cell_id']}.actual.json"; require_new(output); marker,marker_hash=started_marker(root,cell,lock_path,vault)
    records=confirmation_records(load_json(confirmation_manifest_path(vault,cell)),250); base=base_snapshot(cell); tokenizer=AutoTokenizer.from_pretrained(base,trust_remote_code=True); tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token; model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16,trust_remote_code=True); parent_a=AutoModelForCausalLM.from_pretrained(cell["parent_A"],torch_dtype=torch.bfloat16,trust_remote_code=True); parent_b=AutoModelForCausalLM.from_pretrained(cell["parent_B"],torch_dtype=torch.bfloat16,trust_remote_code=True); base_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}; state_a={key:value.detach().cpu().clone() for key,value in parent_a.state_dict().items()}; state_b={key:value.detach().cpu().clone() for key,value in parent_b.state_dict().items()}; del parent_a,parent_b
    weights=[.1,.2,.3,.4,.5,.6,.7,.8,.9]; raw={"nll":{role:{str(weight):[] for weight in weights} for role in SETS},"tf_all_margin_positive":{role:{str(weight):[] for weight in weights} for role in SETS}}
    for weight in weights:
        model.load_state_dict(merge_state(base_state,state_a,state_b,weight),strict=True); scored=score(model.to("cuda").eval(),tokenizer,records,args.batch_size); model=model.cpu(); torch.cuda.empty_cache()
        for metric in raw:
            for role in SETS: raw[metric][role][str(weight)]=scored[metric][role]
    expected_ids=confirmation_id_map(records); record_scores={role:{"ids":[row["gid"] for row in records if row["set"]==role],"actual_nll":raw["nll"][role],"tf_all_margin_positive":raw["tf_all_margin_positive"][role]} for role in SETS}
    if {role:record_scores[role]["ids"] for role in SETS}!=expected_ids: raise RuntimeError("target evaluator record order differs from canonical confirmation manifest")
    result={"schema_version":2,"stage":"confirmation-actual-linear-merges","cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"family":cell["family"],"effective_passes":cell["effective_passes"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"forecast_lock_sha256":sha256_file(lock_path),"manifest_sha256":sha256_file(confirmation_manifest_path(vault,cell)),"parent_checkpoint_sha256":{"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))},"target_started_marker":{"path":str(marker),"sha256":marker_hash},"weights_on_b":weights,"planned_target_merge_count":9,"method":"Linear","linear_operation":"(1-weight_on_b)*parent_A + weight_on_b*parent_B","confirm_partition_only":True,"record_scores":record_scores,"curves":summarize(raw,weights)}
    write_json_atomic(output,result,mode=0o444); print(f"TARGET_CELL_DONE {output} sha256={sha256_file(output)} merges=9")
if __name__=="__main__": main()
