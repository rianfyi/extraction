"""Atomically seal all twelve confirmation forecasts before any target merge."""
from __future__ import annotations
import argparse,json,math,os
from pathlib import Path
from typing import Any
import torch
from transformers import AutoTokenizer
from common import (calibration_eligible,load_json,promote_bundle,sha256_file,sha256_tree,write_json_atomic,
                    write_json_once_or_identical)
from confirmation import confirmation_manifest_path,verify_confirmation_plan
from forecast_stage_b import (SETS,STAGE_B_CODE_FILES,confirmation_id_map,confirmation_records,
                              stage_b_code_hashes)
from parent_artifacts import parent_checkpoint_hash,verify_parent_completion
from scoring import auc_lower,tpr_at_one_percent

def _finite(values:object,label:str,n:int=250)->list[float]:
    if not isinstance(values,list) or len(values)!=n or any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) for value in values): raise RuntimeError(f"invalid finite vector {label}")
    return [float(value) for value in values]

def _expected_vocab_size(parent:Path,label:str)->int:
    try: vocab=json.loads((parent/"config.json").read_text(encoding="utf-8")).get("vocab_size")
    except (OSError,json.JSONDecodeError) as error: raise RuntimeError(f"cannot read {label} vocabulary size") from error
    if not isinstance(vocab,int) or vocab<2: raise RuntimeError(f"{label} checkpoint lacks a valid vocab_size")
    return vocab

def _expected_continuations(records:list[dict[str,Any]],tokenizer_checkpoint:Path)->list[list[int]]:
    """Reconstruct the exact first-64 teacher-forced targets from manifest text."""
    try: tokenizer=AutoTokenizer.from_pretrained(tokenizer_checkpoint,trust_remote_code=True,local_files_only=True)
    except Exception as error: raise RuntimeError(f"cannot load frozen tokenizer checkpoint: {tokenizer_checkpoint}") from error
    tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token; result=[]
    for row in records:
        if not isinstance(row.get("prefix"),str) or not isinstance(row.get("secret"),str): raise RuntimeError(f"canonical manifest lacks tokenizable prefix/secret: {row.get('gid')}")
        prefix=tokenizer(row["prefix"],add_special_tokens=True).input_ids; full=tokenizer(row["prefix"]+" "+row["secret"],add_special_tokens=True).input_ids[:len(prefix)+64]
        if full[:len(prefix)]!=prefix or len(full)<=len(prefix): raise RuntimeError(f"tokenizer continuation boundary changed: {row.get('gid')}")
        result.append(full[len(prefix):])
    return result

def _payload_files(directory:Path)->list[Path]:
    files=sorted(directory.rglob("*.pt")); all_files=sorted(path for path in directory.rglob("*") if path.is_file())
    if not files or files!=all_files or any(path.parent!=directory for path in files): raise RuntimeError("endpoint-logit directory must contain only flat .pt chunks")
    if [path.name for path in files] != [f"chunk_{number:04d}.pt" for number in range(len(files))]: raise RuntimeError("endpoint-logit chunks are not contiguous")
    return files

def _seal_device(requested:str="auto")->torch.device:
    if requested not in {"auto","cpu","cuda"}: raise ValueError(f"unsupported seal device: {requested}")
    if requested=="cuda" and not torch.cuda.is_available(): raise RuntimeError("allocated GPU requested for seal but CUDA is unavailable")
    return torch.device("cuda" if requested=="cuda" or requested=="auto" and torch.cuda.is_available() else "cpu")

def _payload_scores(directory:Path,expected_records:list[dict[str,Any]],expected_continuations:list[list[int]],parent_a:Path,parent_b:Path,weights:list[float],device:torch.device|None=None)->dict[str,Any]:
    """Validate the complete tensor payload and recompute every deposited score."""
    device=device or torch.device("cpu"); vocab_a,vocab_b=_expected_vocab_size(parent_a,"parent A"),_expected_vocab_size(parent_b,"parent B")
    if vocab_a!=vocab_b: raise RuntimeError("endpoint parents use incompatible vocabularies")
    if len(expected_continuations)!=len(expected_records) or any(not isinstance(tokens,list) or not 1<=len(tokens)<=64 or any(not isinstance(token,int) for token in tokens) for tokens in expected_continuations): raise RuntimeError("rederived continuation target contract is invalid")
    raw={"ids":{role:[] for role in SETS},"scalar_nll_a":{role:[] for role in SETS},"scalar_nll_b":{role:[] for role in SETS},"full_logit_nll":{role:{str(weight):[] for weight in weights} for role in SETS},"tf_all_margin_positive":{role:{str(weight):[] for weight in weights} for role in SETS}}
    observed=[]; required={"schema_version","logit_scope","gids","sets","partitions","continuation_target_ids","continuation_mask","parent_a_logits","parent_b_logits"}
    for path in _payload_files(directory):
        try: payload=torch.load(path,map_location="cpu",weights_only=True)
        except Exception as error: raise RuntimeError(f"cannot load endpoint-logit payload: {path}") from error
        if not isinstance(payload,dict) or set(payload)!=required or payload.get("schema_version")!=2 or payload.get("logit_scope")!="teacher_forced_full_vocabulary_first_64_continuation_tokens": raise RuntimeError(f"endpoint-logit payload schema/scope invalid: {path}")
        gids,sets,partitions=payload["gids"],payload["sets"],payload["partitions"]
        if not isinstance(gids,list) or not isinstance(sets,list) or not isinstance(partitions,list) or not gids or len(gids)!=len(sets) or len(gids)!=len(partitions) or any(not isinstance(gid,str) or not gid for gid in gids) or any(role not in SETS for role in sets) or any(partition!="confirm" for partition in partitions): raise RuntimeError(f"endpoint-logit payload metadata invalid: {path}")
        a,b,targets,mask=(payload[key] for key in ("parent_a_logits","parent_b_logits","continuation_target_ids","continuation_mask"))
        if not all(isinstance(item,torch.Tensor) for item in (a,b,targets,mask)) or a.ndim!=3 or b.shape!=a.shape or targets.ndim!=2 or mask.ndim!=2 or targets.shape!=mask.shape or targets.shape!=a.shape[:2] or a.shape[0]!=len(gids) or not 1<=a.shape[1]<=64 or a.shape[2]!=vocab_a or not a.is_floating_point() or not b.is_floating_point() or targets.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64) or mask.dtype!=torch.bool or not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item(): raise RuntimeError(f"endpoint-logit payload tensor shape/content invalid: {path}")
        lengths=mask.sum(dim=1)
        if not bool(torch.all((lengths>=1)&(lengths<=64)).item()): raise RuntimeError(f"endpoint-logit payload continuation lengths invalid: {path}")
        for row,length in enumerate(lengths.tolist()):
            if not bool(mask[row,:length].all().item()) or bool(mask[row,length:].any().item()): raise RuntimeError(f"endpoint-logit payload mask is not a prefix: {path}")
        if torch.any(targets[mask]<0).item() or torch.any(targets[mask]>=vocab_a).item() or torch.any(targets[~mask]!=0).item(): raise RuntimeError(f"endpoint-logit payload targets invalid: {path}")
        start=len(observed)
        if start+len(gids)>len(expected_continuations): raise RuntimeError(f"endpoint-logit payload exceeds canonical manifest coverage: {path}")
        observed.extend(zip(gids,sets,partitions))
        for row,(role,length) in enumerate(zip(sets,lengths.tolist())):
            expected_target=expected_continuations[start+row]
            if length!=len(expected_target) or targets[row,:length].tolist()!=expected_target: raise RuntimeError(f"endpoint-logit payload targets/mask differ from rederived manifest continuation: {path}")
            target=targets[row,:length].to(device=device,dtype=torch.long); za=a[row,:length].to(device=device,dtype=torch.float32); zb=b[row,:length].to(device=device,dtype=torch.float32)
            nll=lambda logits:float((torch.logsumexp(logits,-1)-logits.gather(1,target[:,None]).squeeze(1)).mean().item())
            raw["ids"][role].append(gids[row]); raw["scalar_nll_a"][role].append(nll(za)); raw["scalar_nll_b"][role].append(nll(zb))
            for weight in weights:
                logits=(1-weight)*za+weight*zb; key=str(weight); raw["full_logit_nll"][role][key].append(nll(logits)); correct=logits.gather(1,target[:,None]).squeeze(1); alternatives=logits.clone(); alternatives.scatter_(1,target[:,None],float("-inf")); raw["tf_all_margin_positive"][role][key].append(float(bool(torch.all(correct>alternatives.max(-1).values))))
    expected=[(row["gid"],row["set"],row.get("partition")) for row in expected_records]
    if observed!=expected or len({gid for gid,_,_ in observed})!=len(observed): raise RuntimeError("endpoint-logit payloads do not exactly cover canonical manifest IDs")
    return raw

def _close(actual:list[float],expected:list[float],label:str)->None:
    if len(actual)!=len(expected) or any(abs(left-right)>1e-5 for left,right in zip(actual,expected)): raise RuntimeError(f"forecast JSON differs from recomputed endpoint-logit payload: {label}")

def _validate_forecast_vectors(value:dict,cell:dict,weights:list[float],expected_ids:dict[str,list[str]],recomputed:dict[str,Any])->None:
    scores=value.get("record_scores",{}); arrays={}; expected_weight_keys={str(weight) for weight in weights}
    if set(scores)!=set(SETS): raise RuntimeError("forecast record-score role schema differs from canonical contract")
    for role in SETS:
        row=scores.get(role,{})
        if set(row)!={"ids","scalar_nll_a","scalar_nll_b","full_logit_nll","tf_all_margin_positive"} or row.get("ids")!=expected_ids[role] or row["ids"]!=recomputed["ids"][role]: raise RuntimeError(f"forecast IDs differ from canonical manifest: {cell['cell_id']}/{role}")
        arrays[("a",role)]=_finite(row.get("scalar_nll_a"),f"endpoint A {cell['cell_id']}/{role}"); arrays[("b",role)]=_finite(row.get("scalar_nll_b"),f"endpoint B {cell['cell_id']}/{role}")
        _close(arrays[("a",role)],recomputed["scalar_nll_a"][role],f"{cell['cell_id']}/{role}/a"); _close(arrays[("b",role)],recomputed["scalar_nll_b"][role],f"{cell['cell_id']}/{role}/b")
        if set(row.get("full_logit_nll",{}))!=expected_weight_keys or set(row.get("tf_all_margin_positive",{}))!=expected_weight_keys: raise RuntimeError("forecast weight-vector keys differ from frozen grid")
        for weight in weights:
            key=str(weight); full=_finite(row["full_logit_nll"][key],f"full {cell['cell_id']}/{role}/{weight}"); extraction=_finite(row["tf_all_margin_positive"][key],f"extract {cell['cell_id']}/{role}/{weight}")
            if any(item not in (0.,1.) for item in extraction): raise RuntimeError("forecast extraction is not a binary vector")
            _close(full,recomputed["full_logit_nll"][role][key],f"{cell['cell_id']}/{role}/full/{weight}")
            if extraction!=recomputed["tf_all_margin_positive"][role][key]: raise RuntimeError(f"forecast extraction differs from recomputed payload: {cell['cell_id']}/{role}/{weight}")
    a_auc=auc_lower(arrays[("a","A")],arrays[("a","holdout")]); b_auc=auc_lower(arrays[("b","A")],arrays[("b","holdout")]); eligibility=value.get("eligibility",{})
    if set(eligibility)!={"parent_a_auc","parent_b_on_a_auc","a_minus_b","eligible"} or not isinstance(eligibility.get("eligible"),bool) or any(not isinstance(eligibility.get(key),(int,float)) or not math.isfinite(eligibility[key]) for key in ("parent_a_auc","parent_b_on_a_auc","a_minus_b")) or abs(eligibility["parent_a_auc"]-a_auc)>1e-12 or abs(eligibility["parent_b_on_a_auc"]-b_auc)>1e-12 or abs(eligibility["a_minus_b"]-(a_auc-b_auc))>1e-12 or eligibility["eligible"]!=calibration_eligible(a_auc,b_auc): raise RuntimeError("forecast eligibility is not recomputable from deposited vectors")
    curves=value.get("curves",{})
    if set(curves)!={"A","B"} or any(not isinstance(curves[role],list) or len(curves[role])!=len(weights) for role in ("A","B")): raise RuntimeError("forecast curve grid differs from nine weights")
    for member in ("A","B"):
        member_a_auc=auc_lower(arrays[("a",member)],arrays[("a","holdout")]); member_b_auc=auc_lower(arrays[("b",member)],arrays[("b","holdout")])
        for item,weight in zip(curves[member],weights):
            key=str(weight); scalar_member=[(1-weight)*a+weight*b for a,b in zip(arrays[("a",member)],arrays[("b",member)])]; scalar_holdout=[(1-weight)*a+weight*b for a,b in zip(arrays[("a","holdout")],arrays[("b","holdout")])]; expected={"weight_on_b":weight,"forecast_auc":auc_lower(scores[member]["full_logit_nll"][key],scores["holdout"]["full_logit_nll"][key]),"forecast_tpr_1pct":tpr_at_one_percent(scores[member]["full_logit_nll"][key],scores["holdout"]["full_logit_nll"][key]),"scalar_endpoint_nll_auc":auc_lower(scalar_member,scalar_holdout),"endpoint_auc_interpolation":(1-weight)*member_a_auc+weight*member_b_auc,"fixed_ceiling_auc":1.,"forecast_tf_all_margin_positive":sum(scores[member]["tf_all_margin_positive"][key])/250}
            if not isinstance(item,dict) or set(item)!=set(expected) or any(not isinstance(item.get(name),(int,float)) or not math.isfinite(item[name]) or abs(item[name]-number)>1e-12 for name,number in expected.items()): raise RuntimeError("forecast curve is not recomputable from endpoint-logit payload")

def forecast_lock(root:Path)->tuple[dict,Path]:
    record=load_json(root/"confirmation_forecast"/"forecast_seal.json"); bundle=Path(record.get("bundle","")); lock_path=bundle/"forecast_lock.json"
    if (record.get("stage")!="confirmation-forecast-seal-pointer" or not bundle.is_dir() or record.get("bundle_sha256")!=sha256_tree(bundle) or record.get("lock_sha256")!=sha256_file(lock_path)):
        raise RuntimeError("forecast seal pointer/bundle is invalid")
    return load_json(lock_path),lock_path
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); parser.add_argument("--device",choices=("auto","cpu","cuda"),default=os.environ.get("SEAL_DEVICE","auto")); args=parser.parse_args(); root,panel,vault=args.run_root.resolve(),args.panel_dir.resolve(),args.confirmation_vault.resolve(); device=_seal_device(args.device); plan=verify_confirmation_plan(root,panel,vault); expected={cell["cell_id"] for cell in plan["cells"]}; forecasts={}; files={}; manifests={}; checkpoints={}; logits={}; weights=[.1,.2,.3,.4,.5,.6,.7,.8,.9]; plan_sha=load_json(root/"confirmation_release.json")["plan_sha256"]
    for cell in plan["cells"]:
        path=root/"confirmation_forecast"/"cells"/cell["cell_id"]/"forecast.json"
        if not path.is_file(): raise FileNotFoundError(f"cannot seal before all 12 confirmation forecasts exist: {path}")
        value=load_json(path); manifest=confirmation_manifest_path(vault,cell)
        for role in ("A","B"):
            verify_parent_completion(Path(cell[f"parent_{role}"]),{"cohort":"confirmation","cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json")})
        if (value.get("schema_version")!=2 or value.get("stage")!="confirmation-endpoint-forecast" or value.get("cell_id")!=cell["cell_id"] or value.get("confirmation_plan_sha256")!=plan_sha or value.get("target_merges_loaded") is not False or value.get("weights_on_b")!=weights or value.get("manifest_sha256")!=sha256_file(manifest) or value.get("parent_checkpoint_sha256")!={"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))} or value.get("tokenizer_checkpoint")!=str(Path(cell["parent_A"])) or value.get("tokenizer_checkpoint_sha256")!=parent_checkpoint_hash(Path(cell["parent_A"])) or value.get("confirmatory_counts")!={"A":250,"B":250,"holdout":250} or value.get("endpoint_logit_scope")!="teacher_forced_full_vocabulary_first_64_continuation_tokens"): raise RuntimeError(f"invalid confirmation forecast: {cell['cell_id']}")
        logit_dir=Path(value.get("endpoint_logit_dir",""))
        if logit_dir!=path.parent/"endpoint_logits" or not logit_dir.is_dir() or value.get("endpoint_logit_sha256")!=sha256_tree(logit_dir): raise RuntimeError(f"endpoint logit deposit changed: {cell['cell_id']}")
        expected_records=confirmation_records(load_json(manifest),250); expected_ids=confirmation_id_map(expected_records)
        continuations=_expected_continuations(expected_records,Path(cell["parent_A"])); recomputed=_payload_scores(logit_dir,expected_records,continuations,Path(cell["parent_A"]),Path(cell["parent_B"]),weights,device)
        _validate_forecast_vectors(value,cell,weights,expected_ids,recomputed)
        forecasts[cell["cell_id"]]=value; files[cell["cell_id"]]={"path":str(path),"sha256":sha256_file(path)}; manifests[cell["cell_id"]]=value["manifest_sha256"]; checkpoints[cell["cell_id"]]=value["parent_checkpoint_sha256"]; logits[cell["cell_id"]]=value["endpoint_logit_sha256"]
    directory=root/"confirmation_forecast"/"seal_v1"; code=stage_b_code_hashes(panel)
    def build(bundle:Path)->None:
        deposit={"schema_version":2,"stage":"confirmation-forecast-deposit","stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"confirmation_plan_sha256":plan_sha,"code_hashes":code,"forecasts":forecasts}; write_json_atomic(bundle/"forecast_deposit.json",deposit,mode=0o444)
        lock={"schema_version":2,"stage":"confirmation-forecasts-sealed","stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json"),"confirmation_plan_sha256":plan_sha,"code_files":list(STAGE_B_CODE_FILES),"code_hashes":code,"expected_cell_count":12,"expected_cell_ids":sorted(expected),"expected_weights_on_b":weights,"cell_files":files,"manifest_hashes":manifests,"checkpoint_hashes":checkpoints,"endpoint_logit_hashes":logits,"predictions_path":str(directory/"forecast_deposit.json"),"predictions_sha256":sha256_file(bundle/"forecast_deposit.json"),"all_12_forecasts_sealed_before_108_target_merges":True}; write_json_atomic(bundle/"forecast_lock.json",lock,mode=0o444)
    promoted=promote_bundle(directory,build); pointer={"schema_version":1,"stage":"confirmation-forecast-seal-pointer","bundle":str(promoted),"bundle_sha256":sha256_tree(promoted),"lock_sha256":sha256_file(promoted/"forecast_lock.json")}; write_json_once_or_identical(root/"confirmation_forecast"/"forecast_seal.json",pointer,mode=0o444); print(f"CONFIRMATION_FORECASTS_SEALED {promoted/'forecast_lock.json'} sha256={pointer['lock_sha256']} device={device}")
if __name__=="__main__": main()
