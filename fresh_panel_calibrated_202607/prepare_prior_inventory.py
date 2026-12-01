"""Build the calibrated panel's exact 179 + 12 immutable freshness inventory.

The current powered-panel Stage-A lock is deliberately a required *future*
CLI argument.  This package never guesses an input path and never reads an
outcome, target merge, or result while preparing its inventory.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Iterable
from common import load_json, read_spec, require_finalized_preregistration, require_new, sha256_file, write_json_atomic

POWERED_PAIR_IDS = tuple(f"{family}_s{seed}" for family, seed in (
    ("olmo2_1b", 52),("olmo2_1b",53),("olmo2_1b",54),("olmo2_1b",55),
    ("qwen3_17b",56),("qwen3_17b",57),("qwen3_17b",58),("qwen3_17b",59),
    ("llama32_1b",60),("llama32_1b",61),("llama32_1b",62),("llama32_1b",63),
))
POWERED_RECORDS_PER_MANIFEST = 1050

def flatten_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, list):
        yield from (row for row in value if isinstance(row, dict))
    elif isinstance(value, dict):
        for key in ("records", "canaries", "documents", "rows"):
            if isinstance(value.get(key), list): yield from flatten_records(value[key])

def read_manifest_records(path: str | Path) -> list[dict[str, Any]]:
    path=Path(path)
    if path.suffix==".jsonl":
        def reject(value:str)->None: raise ValueError(f"non-finite JSON constant in prior manifest: {value}")
        with path.open(encoding="utf-8") as handle: return [json.loads(line,parse_constant=reject) for line in handle if line.strip()]
    return list(flatten_records(load_json(path)))

def _check_entry(entry: dict[str, Any], ordinal: int) -> None:
    path=Path(entry.get("path", "")); expected=entry.get("sha256")
    if entry.get("ordinal") != ordinal or not path.is_file() or not isinstance(expected,str) or sha256_file(path)!=expected:
        raise RuntimeError(f"immutable prior entry {ordinal} is unavailable or changed")
    records=read_manifest_records(path)
    if not records or entry.get("record_count") != len(records):
        raise RuntimeError(f"immutable prior entry {ordinal} record count changed")

def verify_prior_inventory(path: str | Path) -> dict[str, Any]:
    inventory=load_json(path)
    if (inventory.get("schema_version") != 3 or inventory.get("stage") != "frozen-calibrated-prior-inventory" or
        inventory.get("prior_manifest_count") != 191):
        raise RuntimeError("calibrated prior inventory schema/count is wrong")
    anchors=inventory.get("anchors", {})
    if set(anchors) != {"earlier_powered_inventory", "powered_stage_a_lock"}:
        raise RuntimeError("calibrated prior inventory anchors are incomplete")
    earlier=Path(anchors["earlier_powered_inventory"].get("path", "")); lock=Path(anchors["powered_stage_a_lock"].get("path", ""))
    if (not earlier.is_file() or sha256_file(earlier)!=anchors["earlier_powered_inventory"].get("sha256") or
        not lock.is_file() or sha256_file(lock)!=anchors["powered_stage_a_lock"].get("sha256")):
        raise RuntimeError("calibrated prior inventory anchor changed")
    entries=inventory.get("entries", [])
    if len(entries)!=191 or len({entry.get("path") for entry in entries})!=191:
        raise RuntimeError("calibrated prior inventory entries are not exactly distinct 191")
    groups=[entry.get("group") for entry in entries]
    if groups.count("earlier-powered-inventory")!=179 or groups.count("powered-stage-a-manifest")!=12:
        raise RuntimeError("calibrated prior inventory must preserve 179 + 12 entries")
    for ordinal,entry in enumerate(entries): _check_entry(entry,ordinal)
    if tuple(entry.get("pair_id") for entry in entries[179:]) != POWERED_PAIR_IDS:
        raise RuntimeError("powered Stage-A entries are not the exact s52--s63 prior blocks")
    return inventory

def _powered_stage_a_entries(lock_path: Path) -> list[dict[str, Any]]:
    lock=load_json(lock_path)
    pairs=lock.get("pairs", [])
    if lock.get("stage") != "A" or tuple(pair.get("pair_id") for pair in pairs)!=POWERED_PAIR_IDS:
        raise RuntimeError("future powered Stage-A lock does not bind exact s52--s63 blocks")
    entries=[]
    for pair in pairs:
        manifest=Path(pair.get("manifest", "")); digest=pair.get("manifest_sha256")
        if not manifest.is_file() or not isinstance(digest,str) or sha256_file(manifest)!=digest:
            raise RuntimeError(f"powered Stage-A manifest unavailable or changed: {pair.get('pair_id')}")
        records=read_manifest_records(manifest)
        if len(records)!=POWERED_RECORDS_PER_MANIFEST or {row.get("pair_id") for row in records}!={pair["pair_id"]}:
            raise RuntimeError(f"powered Stage-A manifest has wrong cohort content: {manifest}")
        entries.append({"group":"powered-stage-a-manifest","pair_id":pair["pair_id"],"path":str(manifest.resolve()),"sha256":digest,"record_count":len(records)})
    return entries

def prepare_calibrated_inventory(earlier_inventory: Path, powered_stage_a_lock: Path, output: Path,
                                 expected_earlier: str, expected_lock: str) -> dict[str, Any]:
    earlier_inventory=earlier_inventory.resolve(); powered_stage_a_lock=powered_stage_a_lock.resolve()
    if sha256_file(earlier_inventory)!=expected_earlier or sha256_file(powered_stage_a_lock)!=expected_lock:
        raise RuntimeError("future anchors do not match the exact preregistered earlier179/Stage-A hashes")
    prior=load_json(earlier_inventory)
    if prior.get("prior_manifest_count") != 179 or len(prior.get("entries", [])) != 179:
        raise RuntimeError("the required earlier powered inventory is not exactly 179 entries")
    prior_entries=prior["entries"]
    for ordinal,entry in enumerate(prior_entries): _check_entry(entry,ordinal)
    powered_entries=_powered_stage_a_entries(powered_stage_a_lock)
    entries=[]
    for source,group in ((prior_entries,"earlier-powered-inventory"),(powered_entries,"powered-stage-a-manifest")):
        for entry in source:
            entries.append({"ordinal":len(entries),"group":group,**{key:entry[key] for key in ("path","sha256","record_count")},**({"pair_id":entry["pair_id"]} if "pair_id" in entry else {})})
    if len(entries)!=191: raise AssertionError("internal calibrated inventory cardinality failure")
    require_new(output)
    inventory={"schema_version":3,"stage":"frozen-calibrated-prior-inventory","prior_manifest_count":191,
               "anchors":{"earlier_powered_inventory":{"path":str(earlier_inventory),"sha256":expected_earlier},"powered_stage_a_lock":{"path":str(powered_stage_a_lock),"sha256":expected_lock}},"entries":entries}
    write_json_atomic(output,inventory,mode=0o444); return inventory

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier-powered-inventory",type=Path,required=True)
    parser.add_argument("--powered-stage-a-lock",type=Path,required=True,help="future current-powered Stage-A lock; no default input path exists")
    parser.add_argument("--panel-dir",type=Path,default=Path(__file__).parent)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); registration=require_finalized_preregistration(args.panel_dir.resolve(),read_spec(args.panel_dir.resolve())); prepare_calibrated_inventory(args.earlier_powered_inventory,args.powered_stage_a_lock,args.output,registration["earlier_powered_inventory_sha256"],registration["powered_stage_a_lock_sha256"])
    print(f"CALIBRATED_PRIOR_INVENTORY_FROZEN {args.output} sha256={sha256_file(args.output)}")
if __name__ == "__main__": main()
