"""Globally lock calibration results and one fixed dose per family."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import sha256_file,write_json_once_or_identical
from calibration_validation import recompute_calibration
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); root,panel=args.run_root.resolve(),args.panel_dir.resolve()
    deposit,lock=recompute_calibration(root,panel); deposit_path=root/"calibration"/"calibration_scores.json"; lock_path=root/"calibration"/"calibration_lock.json"
    write_json_once_or_identical(deposit_path,deposit,mode=0o444); lock["scores_sha256"]=sha256_file(deposit_path)
    write_json_once_or_identical(lock_path,lock,mode=0o444); print(f"CALIBRATION_LOCKED status={lock['status']} path={lock_path} sha256={sha256_file(lock_path)}")
if __name__=="__main__": main()
