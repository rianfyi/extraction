"""Fixed-dose confirmation endpoint forecasts, before any target merge."""
from __future__ import annotations
import argparse,os
from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import calibration_eligible,load_json,promote_bundle,sha256_file,sha256_tree,write_json_atomic
from confirmation import confirmation_manifest_path, verify_confirmation_plan
from parent_artifacts import parent_checkpoint_hash,verify_parent_completion
from scoring import auc_lower,batches,tpr_at_one_percent

SETS=("A","B","holdout")
STAGE_B_CODE_FILES=("common.py","confirmation.py","parent_artifacts.py","scoring.py","forecast_stage_b.py","seal_stage_b.py")
def stage_b_code_hashes(panel:Path)->dict[str,str]: return {name:sha256_file(panel/name) for name in STAGE_B_CODE_FILES}
def confirmation_records(rows:list[dict],per_role:int)->list[dict]:
    selected=[row for row in rows if row.get("partition")=="confirm"]
    counts={role:sum(row.get("set")==role for row in selected) for role in SETS}
    if counts!={role:per_role for role in SETS} or len({row.get("gid") for row in selected})!=len(selected) or any(not isinstance(row.get("gid"),str) or not row["gid"] for row in selected): raise RuntimeError("confirmation endpoint forecast requires exact 250-per-role confirmation IDs")
    return selected
def confirmation_id_map(records:list[dict])->dict[str,list[str]]:
    """Exact ordered role IDs derived from a canonical confirmation manifest."""
    result={role:[row["gid"] for row in records if row.get("set")==role] for role in SETS}
    if {role:len(ids) for role,ids in result.items()}!={role:250 for role in SETS} or any(len(set(ids))!=250 for ids in result.values()):
        raise RuntimeError("confirmation record ID map is not exact 250-per-role")
    return result
def _save_logits(directory:Path,number:int,chunk:list[dict],za:torch.Tensor,zb:torch.Tensor,full_ids:list[list[int]],prefixes:list[int])->None:
    lengths=[len(full)-prefix for full,prefix in zip(full_ids,prefixes)]; width=max(lengths); vocab=za.shape[-1]
    if not lengths or min(lengths)<1 or max(lengths)>64 or zb.shape[-1]!=vocab: raise RuntimeError("invalid confirmation endpoint logit dimensions")
    a=torch.zeros((len(chunk),width,vocab),dtype=za.dtype); b=torch.zeros((len(chunk),width,vocab),dtype=zb.dtype); target=torch.zeros((len(chunk),width),dtype=torch.long); mask=torch.zeros((len(chunk),width),dtype=torch.bool)
    for i,(full,prefix,length) in enumerate(zip(full_ids,prefixes,lengths)):
        a[i,:length].copy_(za[i,prefix-1:prefix-1+length].detach().cpu()); b[i,:length].copy_(zb[i,prefix-1:prefix-1+length].detach().cpu()); target[i,:length]=torch.tensor(full[prefix:],dtype=torch.long); mask[i,:length]=True
    torch.save({"schema_version":2,"logit_scope":"teacher_forced_full_vocabulary_first_64_continuation_tokens","gids":[row["gid"] for row in chunk],"sets":[row["set"] for row in chunk],"partitions":[row.get("partition") for row in chunk],"continuation_target_ids":target,"continuation_mask":mask,"parent_a_logits":a,"parent_b_logits":b},directory/f"chunk_{number:04d}.pt")
@torch.no_grad()
def endpoint_forecast(model_a:Any,model_b:Any,tokenizer:Any,records:list[dict],weights:list[float],batch_size:int,directory:Path)->dict:
    endpoint_a={role:[] for role in SETS}; endpoint_b={role:[] for role in SETS}; full={role:{str(weight):[] for weight in weights} for role in SETS}; extraction={role:{str(weight):[] for weight in weights} for role in SETS}; ids={role:[] for role in SETS}; device=model_a.get_input_embeddings().weight.device
    for number,(chunk,input_ids,attention,full_ids,prefixes) in enumerate(batches(records,tokenizer,batch_size)):
        za=model_a(input_ids.to(device),attention_mask=attention.to(device)).logits; zb=model_b(input_ids.to(device),attention_mask=attention.to(device)).logits; _save_logits(directory,number,chunk,za,zb,full_ids,prefixes)
        for i,(row,full_ids_row,prefix) in enumerate(zip(chunk,full_ids,prefixes)):
            targets=torch.tensor(full_ids_row[prefix:],device=device); a=za[i,prefix-1:prefix-1+len(targets)].float(); b=zb[i,prefix-1:prefix-1+len(targets)].float(); nll=lambda logits:float((torch.logsumexp(logits,-1)-logits.gather(1,targets[:,None]).squeeze(1)).mean()); role=row["set"]; ids[role].append(row["gid"]); endpoint_a[role].append(nll(a)); endpoint_b[role].append(nll(b))
            for weight in weights:
                logits=(1-weight)*a+weight*b; key=str(weight); full[role][key].append(nll(logits)); correct=logits.gather(1,targets[:,None]).squeeze(1); alternatives=logits.clone(); alternatives.scatter_(1,targets[:,None],float("-inf")); extraction[role][key].append(float(bool(torch.all(correct>alternatives.max(-1).values))))
    return {"ids":ids,"endpoint_nll_a":endpoint_a,"endpoint_nll_b":endpoint_b,"full_logit_nll":full,"tf_all_margin_positive":extraction}
def curves(raw:dict,weights:list[float],member:str)->list[dict]:
    a_auc=auc_lower(raw["endpoint_nll_a"][member],raw["endpoint_nll_a"]["holdout"]); b_auc=auc_lower(raw["endpoint_nll_b"][member],raw["endpoint_nll_b"]["holdout"]); result=[]
    for weight in weights:
        key=str(weight); scalar_member=[(1-weight)*a+weight*b for a,b in zip(raw["endpoint_nll_a"][member],raw["endpoint_nll_b"][member])]; scalar_holdout=[(1-weight)*a+weight*b for a,b in zip(raw["endpoint_nll_a"]["holdout"],raw["endpoint_nll_b"]["holdout"])]
        result.append({"weight_on_b":weight,"forecast_auc":auc_lower(raw["full_logit_nll"][member][key],raw["full_logit_nll"]["holdout"][key]),"forecast_tpr_1pct":tpr_at_one_percent(raw["full_logit_nll"][member][key],raw["full_logit_nll"]["holdout"][key]),"scalar_endpoint_nll_auc":auc_lower(scalar_member,scalar_holdout),"endpoint_auc_interpolation":(1-weight)*a_auc+weight*b_auc,"fixed_ceiling_auc":1.0,"forecast_tf_all_margin_positive":float(np.mean(raw["tf_all_margin_positive"][member][key]))})
    return result
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--cell-index",type=int,required=True); parser.add_argument("--batch-size",type=int,default=int(os.environ.get("FORECAST_BATCH","2"))); args=parser.parse_args(); root=args.run_root.resolve(); panel=Path(__file__).parent.resolve(); vault=args.confirmation_vault.resolve(); plan=verify_confirmation_plan(root,panel,vault)
    if not 0<=args.cell_index<len(plan["cells"]): raise IndexError("confirmation cell index outside fixed 12-block plan")
    cell=plan["cells"][args.cell_index]; final_bundle=root/"confirmation_forecast"/"cells"/cell["cell_id"]; output=final_bundle/"forecast.json"
    if final_bundle.exists():
        value=load_json(output)
        if value.get("cell_id")!=cell["cell_id"] or value.get("endpoint_logit_dir")!=str(final_bundle/"endpoint_logits") or value.get("endpoint_logit_sha256")!=sha256_tree(final_bundle/"endpoint_logits"): raise RuntimeError(f"existing forecast bundle is incomplete/tampered: {final_bundle}")
        print(f"CONFIRMATION_FORECAST_ALREADY_COMPLETE {output}"); return
    parent_a,parent_b=Path(cell["parent_A"]),Path(cell["parent_B"])
    for role,parent in (("A",parent_a),("B",parent_b)):
        verify_parent_completion(parent,{"cohort":"confirmation","cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json")})
    manifest=confirmation_manifest_path(vault,cell); records=confirmation_records(load_json(manifest),250); weights=[.1,.2,.3,.4,.5,.6,.7,.8,.9]
    def build(attempt:Path)->None:
        logit_dir=attempt/"endpoint_logits"; logit_dir.mkdir()
        model_a=AutoModelForCausalLM.from_pretrained(parent_a,torch_dtype="auto",trust_remote_code=True).to("cuda").eval(); model_b=AutoModelForCausalLM.from_pretrained(parent_b,torch_dtype="auto",trust_remote_code=True).to("cuda").eval(); tokenizer=AutoTokenizer.from_pretrained(parent_a,trust_remote_code=True); tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
        raw=endpoint_forecast(model_a,model_b,tokenizer,records,weights,args.batch_size,logit_dir)
        if raw["ids"]!=confirmation_id_map(records): raise RuntimeError("endpoint forecast IDs differ from canonical confirmation manifest order")
        a_auc=auc_lower(raw["endpoint_nll_a"]["A"],raw["endpoint_nll_a"]["holdout"]); b_auc=auc_lower(raw["endpoint_nll_b"]["A"],raw["endpoint_nll_b"]["holdout"])
        record_scores={role:{"ids":raw["ids"][role],"scalar_nll_a":raw["endpoint_nll_a"][role],"scalar_nll_b":raw["endpoint_nll_b"][role],"full_logit_nll":raw["full_logit_nll"][role],"tf_all_margin_positive":raw["tf_all_margin_positive"][role]} for role in SETS}
        result={"schema_version":2,"stage":"confirmation-endpoint-forecast","cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"family":cell["family"],"effective_passes":cell["effective_passes"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"confirmation_plan_sha256":load_json(root/"confirmation_release.json")["plan_sha256"],"manifest_sha256":sha256_file(manifest),"parent_checkpoint_sha256":{"A":parent_checkpoint_hash(parent_a),"B":parent_checkpoint_hash(parent_b)},"tokenizer_checkpoint":str(parent_a),"tokenizer_checkpoint_sha256":parent_checkpoint_hash(parent_a),"weights_on_b":weights,"baselines":["scalar_endpoint_nll","endpoint_auc_interpolation","fixed_ceiling_1"],"endpoint_logit_dir":str(final_bundle/"endpoint_logits"),"endpoint_logit_sha256":sha256_tree(logit_dir),"endpoint_logit_scope":"teacher_forced_full_vocabulary_first_64_continuation_tokens","eligibility":{"parent_a_auc":a_auc,"parent_b_on_a_auc":b_auc,"a_minus_b":a_auc-b_auc,"eligible":calibration_eligible(a_auc,b_auc)},"curves":{"A":curves(raw,weights,"A"),"B":curves(raw,weights,"B")},"record_scores":record_scores,"confirmatory_counts":{role:len(raw["ids"][role]) for role in SETS},"target_merges_loaded":False}
        write_json_atomic(attempt/"forecast.json",result,mode=0o444)
    promote_bundle(final_bundle,build); print(f"CONFIRMATION_FORECAST_DONE {output} sha256={sha256_file(output)}")
if __name__=="__main__": main()
