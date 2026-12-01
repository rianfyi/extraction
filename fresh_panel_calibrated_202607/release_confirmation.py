"""Create the once-only 12-cell fixed-dose confirmation plan."""
from __future__ import annotations
import argparse
from pathlib import Path
from confirmation import release_confirmation
from common import sha256_file
def main()->None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--run-root",type=Path,required=True); parser.add_argument("--confirmation-vault",type=Path,required=True); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); args=parser.parse_args(); path=release_confirmation(args.run_root.resolve(),args.panel_dir.resolve(),args.confirmation_vault.resolve()); print(f"CONFIRMATION_PLAN_RELEASED {path} sha256={sha256_file(path)}")
if __name__=="__main__": main()
