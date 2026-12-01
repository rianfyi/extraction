"""Verify a released fixed-dose confirmation plan without loading a model."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import sha256_file
from confirmation import verify_confirmation_plan
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); plan=verify_confirmation_plan(args.run_root.resolve(),args.panel_dir.resolve(),args.confirmation_vault.resolve()); path=args.confirmation_vault.resolve()/"released_confirmation_plan_v1"/"confirmation_plan.json"; print(f"CONFIRMATION_PLAN_VERIFIED {path} sha256={sha256_file(path)} cells={len(plan['cells'])}")
if __name__=="__main__": main()
