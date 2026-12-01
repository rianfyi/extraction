"""Derive one parent task from immutable locks; no TSV is an authority."""
from __future__ import annotations
import argparse,os,subprocess,sys,tempfile,shutil
from pathlib import Path
from common import load_json,sha256_file
from confirmation import confirmation_training_path,verify_confirmation_plan
from parent_artifacts import complete_parent,verify_parent_completion
from verify_stage_a import verify_stage_a

def calibration_task(root:Path,panel:Path,index:int)->tuple[dict,str,Path]:
    _,manifest=verify_stage_a(root,panel); cells=manifest["dose_cells"]
    if not 0<=index<120: raise IndexError("calibration parent task index outside 0..119")
    cell=cells[index//2]; role=("A","B")[index%2]; train=Path(cell[f"train_{role}"])
    if sha256_file(train)!=cell[f"train_{role}_sha256"]: raise RuntimeError("calibration training text hash differs from Stage-A lock")
    pair=next(item for item in manifest["pairs"] if item["pair_id"]==cell["cell_id"].rsplit("_p",1)[0]); return {**pair,**cell},role,train
def confirmation_task(root:Path,panel:Path,vault:Path,index:int)->tuple[dict,str,Path]:
    plan=verify_confirmation_plan(root,panel,vault)
    if not 0<=index<24: raise IndexError("confirmation parent task index outside 0..23")
    cell=plan["cells"][index//2]; role=("A","B")[index%2]; return cell,role,confirmation_training_path(vault,cell,role)
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); parser.add_argument("--cohort",choices=("calibration","confirmation"),required=True); parser.add_argument("--task-index",type=int,required=True); parser.add_argument("--confirmation-vault",type=Path); args=parser.parse_args(); root,panel=args.run_root.resolve(),args.panel_dir.resolve()
    if args.cohort=="calibration": cell,role,train=calibration_task(root,panel,args.task_index)
    else:
        if args.confirmation_vault is None: raise RuntimeError("confirmation parent training requires explicit external vault")
        cell,role,train=confirmation_task(root,panel,args.confirmation_vault.resolve(),args.task_index)
    parent=Path(cell[f"parent_{role}"])
    provenance={"cohort":args.cohort,"cell_id":cell["cell_id"],"pair_id":cell["pair_id"],"role":role,"training_text_sha256":sha256_file(train),"stage_a_lock_sha256":sha256_file(root/"stage_a_lock.json"),"calibration_lock_sha256":sha256_file(root/"calibration"/"calibration_lock.json") if args.cohort=="confirmation" else None}
    if parent.exists():
        verify_parent_completion(parent,provenance); print(f"PARENT_ALREADY_COMPLETE {parent}"); return
    cache=Path(os.environ.get("HF_HOME", "./cache/hf"))/"hub"/("models--"+cell["base"].replace("/","--"))/"snapshots"/cell["revision"]
    if not cache.is_dir(): raise FileNotFoundError(f"frozen base snapshot unavailable: {cache}")
    parent.parent.mkdir(parents=True,exist_ok=True); attempt=Path(tempfile.mkdtemp(prefix=f".{parent.name}.attempt-",dir=parent.parent))
    try:
        subprocess.run([sys.executable,str(panel/"finetune_lm.py"),str(cache),str(train),str(attempt),str(cell["epochs"]),"512","--seed",str(cell["training_seed"])],check=True)
        complete_parent(attempt,provenance)
        if parent.exists():
            verify_parent_completion(parent,provenance)
        else: os.replace(attempt,parent)
    finally:
        if attempt.exists(): shutil.rmtree(attempt)
    print(f"PARENT_COMPLETE {parent}")
if __name__=="__main__": main()
