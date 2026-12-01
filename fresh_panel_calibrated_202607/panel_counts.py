"""Print calibrated-spec cardinalities used by workflow preflight checks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from common import panel_cardinalities,read_spec
def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent); parser.add_argument("--field",choices=("calibration_dose_cell_count","calibration_parent_count","confirmation_parent_count","confirmation_target_merge_count")); args=parser.parse_args(); counts=panel_cardinalities(read_spec(args.panel_dir)); print(counts[args.field] if args.field else json.dumps(counts,indent=2,sort_keys=True,allow_nan=False))
if __name__=="__main__": main()
