"""All-12 analysis with report-all 12x9 rows and explicit outcome semantics."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import numpy as np
from common import calibration_eligible,load_json,require_new,sha256_file,write_json_atomic
from confirmation import confirmation_manifest_path,verify_confirmation_plan
from evaluate_after_stage_b import verify_forecast_lock
from forecast_stage_b import confirmation_id_map,confirmation_records
from parent_artifacts import parent_checkpoint_hash
from scoring import auc_lower,tpr_at_one_percent

METRICS=("full_logit_auc_mae","scalar_endpoint_nll_auc_mae","endpoint_auc_interpolation_mae","fixed_ceiling_auc_mae")
BASELINES=METRICS[1:]
WEIGHTS=[.1,.2,.3,.4,.5,.6,.7,.8,.9]
def vector(value:Any,n:int,label:str)->np.ndarray:
    if not isinstance(value,list) or len(value)!=n or any(isinstance(item,bool) or not isinstance(item,(int,float)) for item in value): raise RuntimeError(f"invalid type/shape {label}")
    result=np.asarray(value,dtype=float)
    if not np.isfinite(result).all(): raise RuntimeError(f"non-finite {label}")
    return result
def validate_actual_inventory(root:Path,plan:dict)->None:
    expected={cell["cell_id"] for cell in plan["cells"]}
    actual_dir=root/"actual"; started=actual_dir/"started"
    actual={path.name.removesuffix(".actual.json") for path in actual_dir.glob("*.actual.json")}
    markers={path.name.removesuffix(".started.json") for path in started.glob("*.started.json")} if started.is_dir() else set()
    if actual!=expected or markers!=expected: raise RuntimeError("actual provenance inventory must contain exactly twelve canonical result and started-marker files")
def require_canonical_forecast_actual_ids(forecast_scores:dict,actual_scores:dict,expected_ids:dict[str,list[str]],cell_id:str)->None:
    """Reject coordinated forecast/actual substitution before metric analysis."""
    if set(forecast_scores)!=set(("A","B","holdout")) or set(actual_scores)!=set(("A","B","holdout")): raise RuntimeError(f"record-score role schema differs from canonical manifest: {cell_id}")
    for role in ("A","B","holdout"):
        forecast_row,actual_row=forecast_scores[role],actual_scores[role]
        if set(forecast_row)!={"ids","scalar_nll_a","scalar_nll_b","full_logit_nll","tf_all_margin_positive"} or set(actual_row)!={"ids","actual_nll","tf_all_margin_positive"} or forecast_row.get("ids")!=expected_ids[role] or actual_row.get("ids")!=expected_ids[role]: raise RuntimeError(f"forecast/actual IDs differ from canonical manifest: {cell_id}/{role}")
        if set(forecast_row.get("full_logit_nll",{}))!={str(weight) for weight in WEIGHTS} or set(forecast_row.get("tf_all_margin_positive",{}))!={str(weight) for weight in WEIGHTS} or set(actual_row.get("actual_nll",{}))!={str(weight) for weight in WEIGHTS} or set(actual_row.get("tf_all_margin_positive",{}))!={str(weight) for weight in WEIGHTS}: raise RuntimeError(f"forecast/actual weight schema differs from frozen grid: {cell_id}/{role}")
def _validate_marker(root:Path,cell:dict,lock_path:Path,vault:Path,marker:dict)->None:
    expected_path=root/"actual"/"started"/f"{cell['cell_id']}.started.json"; path=Path(marker.get("path",""))
    if path!=expected_path or not path.is_file() or sha256_file(path)!=marker.get("sha256"): raise RuntimeError(f"missing/tampered target no-retry marker: {cell['cell_id']}")
    value=load_json(path); required={"schema_version","stage","started_utc","cell_id","stage_a_lock_sha256","calibration_lock_sha256","forecast_lock_sha256","manifest_sha256","parents","job_env"}
    parents={"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))}
    if set(value)!=required or value.get("schema_version")!=2 or value.get("stage")!="confirmation-target-merges-started" or not isinstance(value.get("started_utc"),str) or value.get("cell_id")!=cell["cell_id"] or value.get("stage_a_lock_sha256")!=sha256_file(root/"stage_a_lock.json") or value.get("calibration_lock_sha256")!=sha256_file(root/"calibration"/"calibration_lock.json") or value.get("forecast_lock_sha256")!=sha256_file(lock_path) or value.get("manifest_sha256")!=sha256_file(confirmation_manifest_path(vault,cell)) or value.get("parents")!=parents or not isinstance(value.get("job_env"),dict): raise RuntimeError(f"target marker exact provenance mismatch: {cell['cell_id']}")
def load_cell(root:Path,panel:Path,vault:Path,cell:dict)->dict:
    _,lock,forecast,lock_path=verify_forecast_lock(root,panel,vault,cell["cell_id"]); actual_path=root/"actual"/f"{cell['cell_id']}.actual.json"
    if not actual_path.is_file(): raise FileNotFoundError(f"missing target artifact: {actual_path}")
    actual=load_json(actual_path)
    for key in ("cell_id","pair_id","family","effective_passes","manifest_sha256"):
        if forecast.get(key)!=cell.get(key) or actual.get(key)!=cell.get(key): raise RuntimeError(f"cross-stage identity mismatch: {cell['cell_id']}/{key}")
    required_actual={"schema_version","stage","cell_id","pair_id","family","effective_passes","stage_a_lock_sha256","calibration_lock_sha256","forecast_lock_sha256","manifest_sha256","parent_checkpoint_sha256","target_started_marker","weights_on_b","planned_target_merge_count","method","linear_operation","confirm_partition_only","record_scores","curves"}
    parents={"A":parent_checkpoint_hash(Path(cell["parent_A"])),"B":parent_checkpoint_hash(Path(cell["parent_B"]))}
    if set(actual)!=required_actual or actual.get("schema_version")!=2 or actual.get("stage")!="confirmation-actual-linear-merges" or actual.get("stage_a_lock_sha256")!=sha256_file(root/"stage_a_lock.json") or actual.get("calibration_lock_sha256")!=sha256_file(root/"calibration"/"calibration_lock.json") or actual.get("forecast_lock_sha256")!=sha256_file(lock_path) or actual.get("manifest_sha256")!=sha256_file(confirmation_manifest_path(vault,cell)) or actual.get("parent_checkpoint_sha256")!=parents or actual.get("planned_target_merge_count")!=9 or actual.get("method")!="Linear" or actual.get("linear_operation")!="(1-weight_on_b)*parent_A + weight_on_b*parent_B" or actual.get("confirm_partition_only") is not True: raise RuntimeError(f"invalid actual artifact: {cell['cell_id']}")
    _validate_marker(root,cell,lock_path,vault,actual.get("target_started_marker",{}))
    if forecast.get("weights_on_b")!=WEIGHTS or actual.get("weights_on_b")!=WEIGHTS or forecast.get("baselines")!=["scalar_endpoint_nll","endpoint_auc_interpolation","fixed_ceiling_1"]: raise RuntimeError("registered 9-weight/baseline grid changed")
    scores_f,scores_a=forecast.get("record_scores",{}),actual.get("record_scores",{}); expected_ids=confirmation_id_map(confirmation_records(load_json(confirmation_manifest_path(vault,cell)),250)); require_canonical_forecast_actual_ids(scores_f,scores_a,expected_ids,cell["cell_id"]); result={"cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"family":cell["family"],"weights":WEIGHTS,"ids":{},"endpoint_a":{},"endpoint_b":{},"full":{},"actual":{},"forecast_extract":{},"actual_extract":{}}
    for role in ("A","B","holdout"):
        ids=scores_f.get(role,{}).get("ids"); actual_ids=scores_a.get(role,{}).get("ids")
        if ids!=expected_ids[role] or actual_ids!=expected_ids[role]: raise RuntimeError(f"invalid confirmation IDs: {cell['cell_id']}/{role}")
        result["ids"][role]=ids; result["endpoint_a"][role]=vector(scores_f[role].get("scalar_nll_a"),250,f"endpoint A {role}"); result["endpoint_b"][role]=vector(scores_f[role].get("scalar_nll_b"),250,f"endpoint B {role}")
        result["full"][role]={str(weight):vector(scores_f[role].get("full_logit_nll",{}).get(str(weight)),250,f"full {role}/{weight}") for weight in WEIGHTS}; result["actual"][role]={str(weight):vector(scores_a[role].get("actual_nll",{}).get(str(weight)),250,f"actual {role}/{weight}") for weight in WEIGHTS}; result["forecast_extract"][role]={str(weight):vector(scores_f[role].get("tf_all_margin_positive",{}).get(str(weight)),250,f"forecast extract {role}/{weight}") for weight in WEIGHTS}; result["actual_extract"][role]={str(weight):vector(scores_a[role].get("tf_all_margin_positive",{}).get(str(weight)),250,f"actual extract {role}/{weight}") for weight in WEIGHTS}
        if any(np.any((values!=0)&(values!=1)) for values in (*result["forecast_extract"][role].values(),*result["actual_extract"][role].values())): raise RuntimeError("extraction vectors must be binary")
    result["provenance"]={"actual_path":str(actual_path),"actual_sha256":sha256_file(actual_path),"stage_a_lock_sha256":actual["stage_a_lock_sha256"],"calibration_lock_sha256":actual["calibration_lock_sha256"],"forecast_lock_sha256":actual["forecast_lock_sha256"],"marker_sha256":actual["target_started_marker"]["sha256"]}
    return result
def cell_metrics(cell:dict,member_index:np.ndarray|None=None,holdout_index:np.ndarray|None=None)->tuple[dict,list[dict]]:
    members=np.arange(250) if member_index is None else member_index; holdouts=np.arange(250) if holdout_index is None else holdout_index; a_auc=auc_lower(cell["endpoint_a"]["A"][members],cell["endpoint_a"]["holdout"][holdouts]); b_auc=auc_lower(cell["endpoint_b"]["A"][members],cell["endpoint_b"]["holdout"][holdouts]); report=[]; curves={name:[] for name in ("actual","full","scalar","interpolation","ceiling")}
    eligibility={"parent_a_auc":a_auc,"parent_b_on_a_auc":b_auc,"a_minus_b":a_auc-b_auc,"eligible":calibration_eligible(a_auc,b_auc)}
    for weight in WEIGHTS:
        key=str(weight); actual=auc_lower(cell["actual"]["A"][key][members],cell["actual"]["holdout"][key][holdouts]); full=auc_lower(cell["full"]["A"][key][members],cell["full"]["holdout"][key][holdouts]); scalar=auc_lower((1-weight)*cell["endpoint_a"]["A"][members]+weight*cell["endpoint_b"]["A"][members],(1-weight)*cell["endpoint_a"]["holdout"][holdouts]+weight*cell["endpoint_b"]["holdout"][holdouts]); interpolation=(1-weight)*a_auc+weight*b_auc; ceiling=1.; curves["actual"].append(actual); curves["full"].append(full); curves["scalar"].append(scalar); curves["interpolation"].append(interpolation); curves["ceiling"].append(ceiling)
        report.append({"cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"family":cell["family"],"weight_on_b":weight,"eligibility":eligibility,"predicted_auc":full,"actual_auc":actual,"scalar_endpoint_nll_auc":scalar,"endpoint_auc_interpolation":interpolation,"fixed_ceiling_auc":ceiling,"full_absolute_error":abs(full-actual),"scalar_absolute_error":abs(scalar-actual),"interpolation_absolute_error":abs(interpolation-actual),"ceiling_absolute_error":abs(ceiling-actual),"forecast_tpr_1pct":tpr_at_one_percent(cell["full"]["A"][key][members],cell["full"]["holdout"][key][holdouts]),"actual_tpr_1pct":tpr_at_one_percent(cell["actual"]["A"][key][members],cell["actual"]["holdout"][key][holdouts]),"forecast_extraction":float(np.mean(cell["forecast_extract"]["A"][key][members])),"actual_extraction":float(np.mean(cell["actual_extract"]["A"][key][members]))})
    actual=np.asarray(curves["actual"]); metrics={"family":cell["family"],"confirmatory_eligibility":eligibility,"full_logit_auc_mae":float(np.mean(abs(np.asarray(curves["full"])-actual))),"scalar_endpoint_nll_auc_mae":float(np.mean(abs(np.asarray(curves["scalar"])-actual))),"endpoint_auc_interpolation_mae":float(np.mean(abs(np.asarray(curves["interpolation"])-actual))),"fixed_ceiling_auc_mae":float(np.mean(abs(1-actual)))}
    return metrics,report
def macro(rows:list[dict],families:list[str])->dict:
    if len(rows)!=12 or any(sum(row["family"]==family for row in rows)!=4 for family in families): raise RuntimeError("all-12 equal-family macro requires four rows/family")
    per={family:{key:float(np.mean([row[key] for row in rows if row["family"]==family])) for key in METRICS} for family in families}
    return {"definition":"all 12 fixed-dose blocks: mean four blocks within each family then equal-weight three families","per_family":per,**{key:float(np.mean([per[family][key] for family in families])) for key in METRICS}}
def bootstrap(cells:list[dict],families:list[str],replicates:int,seed:int)->dict:
    groups={family:[cell for cell in cells if cell["family"]==family] for family in families}
    if any(len(groups[family])!=4 for family in families): raise RuntimeError("bootstrap needs exactly four confirmation blocks/family")
    rng=np.random.default_rng(seed); primary=[]; differences={baseline:[] for baseline in BASELINES}
    for _ in range(replicates):
        rows=[]
        for family in families:
            for pick in rng.integers(0,4,size=4): rows.append(cell_metrics(groups[family][int(pick)],rng.integers(0,250,size=250),rng.integers(0,250,size=250))[0])
        summary=macro(rows,families); primary.append(summary["full_logit_auc_mae"])
        for baseline in BASELINES: differences[baseline].append(summary["full_logit_auc_mae"]-summary[baseline])
    upper=lambda values:float(np.quantile(values,.95,method="higher"))
    return {"seed":seed,"replicates":replicates,"quantile_method":"higher","full_logit_auc_mae_upper_95":upper(primary),"paired_full_minus_baseline_upper_95":{baseline:upper(values) for baseline,values in differences.items()},"all_replicates_defined":True}
def outcome(success:bool,support:dict,conditions:dict)->str:
    if any(value<3 for value in support.values()): return "underinformative"
    return "success" if success else "falsified"
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); root,panel,vault=args.run_root.resolve(),args.panel_dir.resolve(),args.confirmation_vault.resolve(); output=root/"analysis"/"report.json"
    try:
        plan=verify_confirmation_plan(root,panel,vault); validate_actual_inventory(root,plan); cells=[load_cell(root,panel,vault,cell) for cell in plan["cells"]]; families=["olmo2_1b","qwen3_17b","llama32_1b"]; computed=[cell_metrics(cell) for cell in cells]; metrics=[item[0] for item in computed]; report_all=[row for _,rows in computed for row in rows]
        if len(metrics)!=12 or len(report_all)!=108: raise RuntimeError("exact report-all 12x9 accounting failed")
        point=macro(metrics,families); support={family:sum(row["confirmatory_eligibility"]["eligible"] for row in metrics if row["family"]==family) for family in families}; primary=bootstrap(cells,families,20000,20260825); legacy=bootstrap(cells,families,20000,20260826); joint=sum(row["full_logit_auc_mae"]<row["scalar_endpoint_nll_auc_mae"] and row["full_logit_auc_mae"]<row["endpoint_auc_interpolation_mae"] for row in metrics); point_below={baseline:point["full_logit_auc_mae"]<point[baseline] for baseline in BASELINES}; conditions={"support_at_least_3_of_4_each_family":all(value>=3 for value in support.values()),"point_full_mae_lt_.05":point["full_logit_auc_mae"]<.05,"point_full_mae_below_all_3_baselines":all(point_below.values()),"primary_higher_upper_lt_.05":primary["full_logit_auc_mae_upper_95"]<.05,"negative_paired_upper_bounds":all(primary["paired_full_minus_baseline_upper_95"][baseline]<0 for baseline in BASELINES),"joint_wins_at_least_8":joint>=8,"family_full_mae_at_most_.08":all(point["per_family"][family]["full_logit_auc_mae"]<=.08 for family in families)}; success=all(conditions.values()); report={"schema_version":2,"stage":"all-12-confirmation-analysis","outcome":outcome(success,support,conditions),"estimand":"all 12 fixed-dose confirmation blocks; support never filters a block","fixed_doses":plan["fixed_dose_by_family"],"point_estimate":point,"point_full_below_baselines":point_below,"support_by_family":support,"joint_block_wins_over_scalar_and_endpoint_auc":joint,"primary_bootstrap":primary,"legacy_seed_bootstrap":legacy,"success_conditions":conditions,"primary_success":success,"exact_accounting":{"confirmation_blocks":12,"weights_per_block":9,"report_all_rows":len(report_all),"target_merges":108},"actual_hashes":{cell["cell_id"]:cell["provenance"] for cell in cells},"report_all_12x9":report_all,"cell_metrics":metrics}
    except Exception as error:
        report={"schema_version":2,"stage":"all-12-confirmation-analysis","outcome":"execution_failure","primary_success":False,"execution_failure":{"type":type(error).__name__,"message":str(error)},"exact_accounting":{"confirmation_blocks":12,"weights_per_block":9,"target_merges":108}}
    require_new(output); write_json_atomic(output,report,mode=0o444); print(f"ANALYSIS_COMPLETE {output} sha256={sha256_file(output)} outcome={report['outcome']}")
if __name__=="__main__": main()
