"""Print spec-derived cardinalities for scheduler and preflight tooling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import panel_cardinalities, read_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--field", choices=(
        "pair_count", "cell_count", "parent_count", "actual_merge_count",
    ))
    args = parser.parse_args()
    counts = panel_cardinalities(read_spec(args.panel_dir))
    if args.field:
        print(counts[args.field])
    else:
        print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
