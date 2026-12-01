"""Single recomputing validator for all sixty calibration endpoint deposits.

Both freezing and confirmation release call this module, so a forged lock can
never be more authoritative than the endpoint vectors from which it was made.
"""
from __future__ import annotations
import math
from collections import defaultdict
from pathlib import Path
from typing import Any
from common import calibration_margin,canonical_json,load_json,read_spec,sha256_file,verify_hash
from parent_artifacts import parent_checkpoint_hash,verify_parent_completion
from scoring import auc_lower
from verify_stage_a import verify_stage_a

DOSES={1,2,3,6,12}

def _finite_vector(value:Any,label:str)->list[float]:
    if not isinstance(value,list) or len(value)!=100 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in value):
        raise RuntimeError(f"calibration endpoint vector has invalid type/shape/finiteness: {label}")
    return [float(x) for x in value]

def _expected_ids(pair:dict[str,Any])->dict[str,list[str]]:
    rows=load_json(pair["manifest"])
    selected=[row for row in rows if row.get("partition")=="screen" and row.get("set") in {"A","holdout"}]
    ids={role:[row["gid"] for row in selected if row["set"]==role] for role in ("A","holdout")}
    if {key:len(value) for key,value in ids.items()}!={"A":100,"holdout":100} or len(set(ids["A"]+ids["holdout"]))!=200:
        raise RuntimeError(f"calibration manifest lacks exact screening population: {pair['pair_id']}")
    return ids

def _validate_result(root:Path, stage_sha:str, pair:dict[str,Any], cell:dict[str,Any], result:dict[str,Any])->dict[str,Any]:
    required={"schema_version","stage","cell_id","pair_id","family","effective_passes","epochs","repetition","stage_a_lock_sha256","manifest_sha256","parent_checkpoint_sha256","a_auc","b_on_a_auc","record_scores","target_merges_loaded","full_vocabulary_logits_deposited"}
    if set(result)!=required or result.get("schema_version")!=1 or result.get("stage")!="calibration-endpoint-only": raise RuntimeError(f"invalid calibration result schema: {cell['cell_id']}")
    for key in ("cell_id","effective_passes","epochs","repetition"):
        if result.get(key)!=cell.get(key): raise RuntimeError(f"calibration provenance mismatch: {cell['cell_id']}/{key}")
    if result.get("pair_id")!=pair["pair_id"] or result.get("family")!=pair["family"] or result.get("stage_a_lock_sha256")!=stage_sha or result.get("manifest_sha256")!=sha256_file(pair["manifest"]): raise RuntimeError("calibration result is not from frozen visible cohort")
    if result.get("target_merges_loaded") is not False or result.get("full_vocabulary_logits_deposited") is not False: raise RuntimeError("calibration firewall violated")
    expected_hashes={}
    for role in ("A","B"):
        parent=Path(cell[f"parent_{role}"])
        verify_parent_completion(parent,{"cohort":"calibration","cell_id":cell["cell_id"],"pair_id":pair["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":stage_sha,"calibration_lock_sha256":None})
        expected_hashes[role]=parent_checkpoint_hash(parent)
    if result.get("parent_checkpoint_sha256")!=expected_hashes: raise RuntimeError("calibration parent changed")
    scores=result.get("record_scores")
    if not isinstance(scores,dict) or set(scores)!={"ids","endpoint_nll_a","endpoint_nll_b"}: raise RuntimeError("invalid calibration endpoint deposit shape")
    expected_ids=_expected_ids(pair)
    if scores["ids"]!=expected_ids: raise RuntimeError("calibration result IDs are not exact screen A/holdout IDs")
    arrays={}
    for endpoint in ("endpoint_nll_a","endpoint_nll_b"):
        values=scores.get(endpoint)
        if not isinstance(values,dict) or set(values)!={"A","holdout"}: raise RuntimeError("calibration endpoint deposit includes forbidden roles")
        for role in ("A","holdout"): arrays[(endpoint,role)]=_finite_vector(values[role],f"{cell['cell_id']}/{endpoint}/{role}")
    a_auc=auc_lower(arrays[("endpoint_nll_a","A")],arrays[("endpoint_nll_a","holdout")]); b_auc=auc_lower(arrays[("endpoint_nll_b","A")],arrays[("endpoint_nll_b","holdout")])
    for key,expected in (("a_auc",a_auc),("b_on_a_auc",b_auc)):
        value=result.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or abs(float(value)-expected)>1e-12: raise RuntimeError(f"calibration {key} not recomputable from endpoint vectors")
    return result

def validate_calibration_cell(root:Path,panel:Path,cell_id:str)->dict[str,Any]:
    """Validate one complete existing endpoint result for a safe score retry."""
    _,index=verify_stage_a(root,panel); stage_sha=sha256_file(root/"stage_a_lock.json")
    cell=next((item for item in index["dose_cells"] if item.get("cell_id")==cell_id),None)
    if cell is None: raise RuntimeError(f"unknown calibration cell: {cell_id}")
    pair=next((item for item in index["pairs"] if item.get("pair_id")==cell_id.rsplit("_p",1)[0]),None)
    if pair is None: raise RuntimeError(f"missing calibration pair: {cell_id}")
    return _validate_result(root,stage_sha,pair,cell,load_json(root/"calibration"/f"{cell_id}.endpoint.json"))

def dose_summary(rows:list[dict[str,Any]])->dict[str,Any]:
    if len(rows)!=4: raise RuntimeError("each family/dose needs exactly four endpoint results")
    margins=[calibration_margin(row["a_auc"],row["b_on_a_auc"]) for row in rows]
    return {"eligible_block_count":sum(margin>=0 for margin in margins),"minimum_signed_margin":min(margins),"mean_abs_a_minus_point80":sum(abs(row["a_auc"]-.80) for row in rows)/4,"block_margins":{row["pair_id"]:margin for row,margin in zip(rows,margins)}}

def recompute_calibration(root:Path,panel:Path)->tuple[dict[str,Any],dict[str,Any]]:
    _,index=verify_stage_a(root,panel); stage_sha=sha256_file(root/"stage_a_lock.json"); pairs=index.get("pairs",[]); cells=index.get("dose_cells",[])
    if len(pairs)!=12 or len(cells)!=60 or len({cell.get("cell_id") for cell in cells})!=60: raise RuntimeError("calibration index is not exact 12x5 grid")
    by_pair={pair.get("pair_id"):pair for pair in pairs}
    if len(by_pair)!=12: raise RuntimeError("duplicate calibration pair identifiers")
    results={}; grouped:dict[str,dict[int,list[dict[str,Any]]]]=defaultdict(lambda:defaultdict(list))
    for cell in cells:
        pair_id=cell.get("cell_id","").rsplit("_p",1)[0]; pair=by_pair.get(pair_id)
        if pair is None or cell.get("effective_passes") not in DOSES: raise RuntimeError("calibration cell lacks canonical pair/dose")
        path=root/"calibration"/f"{cell['cell_id']}.endpoint.json"
        if not path.is_file(): raise FileNotFoundError(f"missing calibration endpoint result: {path}")
        result=_validate_result(root,stage_sha,pair,cell,load_json(path)); results[cell["cell_id"]]=result; grouped[pair["family"]][cell["effective_passes"]].append(result)
    spec=read_spec(panel); selected={}; family_summaries={}
    for family in spec["panel"]["family_order"]:
        per_dose=grouped.get(family,{})
        if set(per_dose)!=DOSES: raise RuntimeError(f"incomplete common dose grid for {family}")
        summaries={passes:dose_summary(per_dose[passes]) for passes in sorted(DOSES)}
        chosen=min(DOSES,key=lambda passes:(-summaries[passes]["eligible_block_count"],-summaries[passes]["minimum_signed_margin"],summaries[passes]["mean_abs_a_minus_point80"],passes))
        first=per_dose[chosen][0]
        selected[family]={"effective_passes":chosen,"epochs":first["epochs"],"repetition":first["repetition"],**summaries[chosen]}
        family_summaries[family]={str(passes):summaries[passes] for passes in sorted(DOSES)}
    failed=[family for family in spec["panel"]["family_order"] if selected[family]["eligible_block_count"]<3]
    deposit={"schema_version":2,"stage":"calibration-endpoint-deposit","stage_a_lock_sha256":stage_sha,"results":results,"family_dose_summaries":family_summaries,"selected_by_family":selected}
    lock={"schema_version":2,"stage":"calibration-locked","stage_a_lock_sha256":stage_sha,"scores_path":str(root/"calibration"/"calibration_scores.json"),"scores_sha256":None,"selected_by_family":selected,"status":"calibration_failed" if failed else "calibration_passed","calibration_failed_families":failed,"global_lock_required_before_confirmation":True,"confirmation_forbidden_when_calibration_failed":True,"no_confirmation_manifest_or_result_was_read":True,"resume_policy":"byte-identical calibration score and lock artifacts only"}
    return deposit,lock

def verify_calibration_lock(root:Path,panel:Path)->dict[str,Any]:
    deposit,expected_lock=recompute_calibration(root,panel); path=root/"calibration"/"calibration_scores.json"; lock_path=root/"calibration"/"calibration_lock.json"
    verify_hash(path,sha256_file(path),"calibration score deposit")
    if canonical_json(load_json(path))!=canonical_json(deposit): raise RuntimeError("calibration score deposit differs from recomputed sixty-cell result")
    expected_lock["scores_sha256"]=sha256_file(path); actual=load_json(lock_path)
    if canonical_json(actual)!=canonical_json(expected_lock): raise RuntimeError("calibration lock differs from recomputed lexicographic selection")
    if actual["status"]!="calibration_passed": raise RuntimeError("CONFIRMATION_BLOCKED: calibration_failed; confirmation must not begin")
    return actual
