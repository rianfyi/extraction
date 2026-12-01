"""Shared immutable-artifact and calibrated-panel invariant helpers."""
from __future__ import annotations
import copy, hashlib, json, math, os, re, shutil, tempfile
from pathlib import Path
from typing import Any

# These source-controlled locations are a second trust anchor.  They prevent a
# modified panel_spec.json from selecting a replacement preregistration and a
# matching forged finalization record before the original anchor is consulted.
TRUSTED_PREREGISTRATION_PATHS={
    "path":"../oral_swing/PREREGISTER_forecast_calibrated.md",
    "checksum_path":"../oral_swing/PREREGISTER_forecast_calibrated.sha256",
    "finalization_record_path":"../oral_swing/FINALIZATION_forecast_calibrated.json",
}

def _reject_nonfinite(value: Any, path: str = "$") -> None:
    """Reject NaN/Infinity and unsupported values before any protocol write."""
    if isinstance(value, float):
        if not math.isfinite(value): raise ValueError(f"non-finite JSON number at {path}")
    elif isinstance(value, (str, int, bool)) or value is None:
        return
    elif isinstance(value, list):
        for index, item in enumerate(value): _reject_nonfinite(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        if any(not isinstance(key, str) for key in value): raise TypeError(f"non-string JSON key at {path}")
        for key, item in value.items(): _reject_nonfinite(item, f"{path}.{key}")
    else: raise TypeError(f"non-JSON value at {path}: {type(value).__name__}")

def canonical_json(value: Any) -> bytes:
    _reject_nonfinite(value); return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
def sha256_bytes(value: bytes) -> str: return hashlib.sha256(value).hexdigest()
def sha256_file(path: str | Path) -> str:
    digest=hashlib.sha256()
    with open(path,"rb") as handle:
        for block in iter(lambda: handle.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()
def sha256_tree(path: str | Path) -> str:
    path=Path(path)
    if path.is_file(): return sha256_file(path)
    if not path.is_dir(): raise FileNotFoundError(path)
    files=sorted(item for item in path.rglob("*") if item.is_file())
    if not files: raise RuntimeError(f"refusing to hash empty directory: {path}")
    digest=hashlib.sha256()
    for item in files:
        relative=item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8,"big")); digest.update(relative); digest.update(sha256_file(item).encode("ascii"))
    return digest.hexdigest()
def write_json_atomic(path: str | Path, value: Any, mode: int | None=None) -> None:
    _reject_nonfinite(value); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fd,temporary=tempfile.mkstemp(prefix=f".{path.name}.",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:
            json.dump(value,handle,indent=2,sort_keys=True,allow_nan=False); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary,path)
        if mode is not None: os.chmod(path,mode)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
def write_json_once_or_identical(path: str | Path, value: Any, mode: int | None = None) -> None:
    """O_EXCL immutable JSON creation; a restart may only observe identical bytes."""
    _reject_nonfinite(value); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode("utf-8")+b"\n"
    try: descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,mode or 0o644)
    except FileExistsError:
        if canonical_json(load_json(path)) != canonical_json(value): raise FileExistsError(f"immutable JSON exists with different content: {path}")
        return
    with os.fdopen(descriptor,"wb") as handle:
        handle.write(payload); handle.flush(); os.fsync(handle.fileno())
    if mode is not None: os.chmod(path,mode)
def load_json(path: str | Path) -> Any:
    def reject_constant(value: str) -> None: raise ValueError(f"non-finite JSON constant in {path}: {value}")
    with open(path,encoding="utf-8") as handle: value=json.load(handle,parse_constant=reject_constant)
    _reject_nonfinite(value); return value
def require_new(path: str | Path) -> None:
    if Path(path).exists(): raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
def verify_hash(path: str | Path, expected: str, label: str) -> None:
    observed=sha256_file(path)
    if observed != expected: raise RuntimeError(f"{label} hash mismatch: expected {expected}, got {observed}")
def read_spec(panel_dir: str | Path) -> dict[str, Any]: return load_json(Path(panel_dir)/"panel_spec.json")

def _fsync_directory(path: Path) -> None:
    descriptor=os.open(path,os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)

def _fsync_tree(path: Path) -> None:
    for item in sorted(path.rglob("*")):
        if item.is_file():
            with item.open("rb") as handle: os.fsync(handle.fileno())
    for item in sorted((entry for entry in path.rglob("*") if entry.is_dir()),reverse=True): _fsync_directory(item)
    _fsync_directory(path)

def promote_bundle(destination: str | Path, build: Any) -> Path:
    """Build a complete temporary directory, fsync it, then atomically promote.

    Re-entry accepts only a byte-identical previously promoted bundle.  This is
    used for releases/seals that have several mutually dependent artifacts.
    """
    destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=f".{destination.name}.",dir=destination.parent))
    try:
        build(temporary); _fsync_tree(temporary)
        if destination.exists():
            if not destination.is_dir() or sha256_tree(destination)!=sha256_tree(temporary):
                raise FileExistsError(f"immutable bundle already exists with different bytes: {destination}")
            return destination
        os.replace(temporary,destination); _fsync_directory(destination.parent)
        return destination
    finally:
        if temporary.exists(): shutil.rmtree(temporary)

def source_bundle_hash(panel_dir: str | Path) -> str:
    """Hash executable package bytes plus the non-finalization core specification.

    The finalization pointers/checksum are intentionally not source bytes: they
    are authenticated separately by the preregistration and finalization
    record, avoiding a checksum/source-hash circular dependency.
    """
    panel=Path(panel_dir); files=sorted(item for item in panel.iterdir() if item.is_file() and item.suffix in {".py",".sh",".sh",".md",".json"})
    if not files: raise RuntimeError("empty source bundle")
    digest=hashlib.sha256()
    for item in files:
        digest.update(item.name.encode("utf-8")); digest.update((core_spec_hash(load_json(item)) if item.name=="panel_spec.json" else sha256_file(item)).encode("ascii"))
    return digest.hexdigest()

def core_spec_hash(spec: dict[str, Any]) -> str:
    """Hash design plus immutable preregistration locations/launch contract.

    Only the runtime transition fields (``status`` and the final preregistration
    file digest) are omitted.  In particular, moving the preregistration,
    checksum, or finalization-record path cannot redirect trust to a matching
    forged bundle after the core hash has been anchored externally.
    """
    core=copy.deepcopy(spec)
    registration=core.get("preregistration")
    if not isinstance(registration,dict): raise RuntimeError("panel specification lacks preregistration contract")
    for dynamic in ("status","sha256"):
        registration.pop(dynamic,None)
    return sha256_bytes(canonical_json(core))
def preregistration_body_hash(text:str)->str:
    """Hash finalized protocol text while excluding its self-referential record line."""
    lines=text.splitlines(keepends=True)
    marker=re.compile(r"^FINALIZATION_RECORD_SHA256:\s*[0-9a-f]{64}\s*(?:\r?\n)?$")
    matches=[number for number,line in enumerate(lines) if marker.fullmatch(line)]
    if len(matches)!=1: raise RuntimeError("finalized preregistration must contain exactly one finalization-record hash line")
    return sha256_bytes("".join(line for number,line in enumerate(lines) if number!=matches[0]).encode("utf-8"))
def normalized_text(text: str) -> str: return " ".join(text.split()).strip()
def text_digest(text: str) -> str: return sha256_bytes(normalized_text(text).encode("utf-8"))
def blocks_for(spec: dict[str,Any], cohort: str) -> list[dict[str,Any]]:
    blocks=[block for block in spec["panel"]["blocks"] if block["cohort"]==cohort]
    if not blocks: raise RuntimeError(f"panel specification has no {cohort} blocks")
    return blocks
def dose_by_passes(spec: dict[str,Any], effective_passes:int) -> dict[str,Any]:
    candidates=[dose for dose in spec["panel"]["candidate_doses"] if dose["effective_passes"]==effective_passes]
    if len(candidates)!=1: raise RuntimeError(f"no unique registered dose for effective passes={effective_passes}")
    return candidates[0]
def panel_cardinalities(spec: dict[str,Any]) -> dict[str,Any]:
    panel=spec["panel"]; calibration,confirmation=blocks_for(spec,"calibration"),blocks_for(spec,"confirmation"); families=panel["family_order"]; doses=panel["candidate_doses"]; records=2*panel["members_per_source"]+panel["holdout_per_pair"]; expected=len(families)*panel["calibration_blocks_per_family"]
    if (len(calibration)!=expected or len(confirmation)!=expected or len(panel["blocks"])!=2*expected or len(doses)!=5 or {dose["effective_passes"] for dose in doses}!={1,2,3,6,12} or len({block["pair_id"] for block in panel["blocks"]})!=len(panel["blocks"])): raise RuntimeError("calibrated panel cardinalities or candidate-dose grid are not frozen")
    for cohort_blocks,lower,upper in ((calibration,20260801,20260812),(confirmation,20260813,20260824)):
        if [block["training_seed"] for block in cohort_blocks] != list(range(lower,upper+1)): raise RuntimeError(f"{cohort_blocks[0]['cohort']} training seeds are not the registered contiguous range")
    counts={family:sum(block["family"]==family for block in calibration) for family in families}; confirmation_counts={family:sum(block["family"]==family for block in confirmation) for family in families}
    if counts!={family:4 for family in families} or confirmation_counts!=counts: raise RuntimeError("each family must have exactly four calibration and four confirmation blocks")
    if spec["dataset"]["block_starts"] != [54600+1050*i for i in range(24)]: raise RuntimeError("FineWeb starts are not the registered 54600+1050*i sequence")
    return {"family_count":3,"calibration_block_count":12,"confirmation_block_count":12,"total_block_count":24,"records_per_block":records,"document_count":24*records,"calibration_dose_cell_count":60,"calibration_parent_count":120,"confirmation_parent_count":24,"confirmation_target_merge_count":108,"weight_count":len(spec["forecast"]["weights_on_b"]),"blocks_per_family":4}
def require_finalized_preregistration(panel_dir: str|Path,spec:dict[str,Any])->dict[str,Any]:
    panel=Path(panel_dir).resolve(); registration=spec.get("preregistration",{})
    if registration.get("status")!="finalized": raise RuntimeError("CORPUS_SELECTION_BLOCKED: calibrated preregistration is still a draft")
    if any(registration.get(key)!=value for key,value in TRUSTED_PREREGISTRATION_PATHS.items()) or registration.get("prior_inventory_entry_count")!=191:
        raise RuntimeError("finalization trust-anchor path or launch cardinality was redirected")
    preregistration=(panel/registration.get("path","")).resolve(); checksum=(panel/registration.get("checksum_path","")).resolve(); finalization=(panel/registration.get("finalization_record_path","")).resolve()
    if not preregistration.is_file() or not checksum.is_file(): raise FileNotFoundError("final preregistration/checksum unavailable")
    declared=checksum.read_text(encoding="utf-8").split(); expected=registration.get("sha256")
    if not isinstance(expected,str) or not declared or declared[0]!=expected or sha256_file(preregistration)!=expected: raise RuntimeError("final preregistration checksum mismatch")
    if not finalization.is_file(): raise FileNotFoundError("immutable finalization record unavailable")
    preregistration_text=preregistration.read_text(encoding="utf-8"); match=re.search(r"^FINALIZATION_RECORD_SHA256:\s*([0-9a-f]{64})\s*$",preregistration_text,re.MULTILINE)
    if not match or sha256_file(finalization)!=match.group(1): raise RuntimeError("preregistration does not immutably anchor the finalization record")
    record=load_json(finalization); required={"schema_version","stage","core_spec_sha256","source_bundle_sha256","preregistration_body_sha256","prior_inventory_entry_count","earlier_powered_inventory_sha256","powered_stage_a_lock_sha256"}
    hash_fields={"core_spec_sha256","source_bundle_sha256","preregistration_body_sha256","earlier_powered_inventory_sha256","powered_stage_a_lock_sha256"}
    if set(record)!=required or record.get("schema_version")!=1 or record.get("stage")!="finalization-anchors" or any(not isinstance(record.get(key),str) or len(record[key])!=64 for key in hash_fields): raise RuntimeError("finalization record lacks literal immutable anchor hashes")
    if record["core_spec_sha256"]!=core_spec_hash(spec) or record["source_bundle_sha256"]!=source_bundle_hash(panel) or record["preregistration_body_sha256"]!=preregistration_body_hash(preregistration_text): raise RuntimeError("finalization core-spec/source-bundle/preregistration-body hash mismatch")
    if record.get("prior_inventory_entry_count")!=191: raise RuntimeError("finalization record prior-inventory cardinality is not the frozen 191")
    return {"path":str(preregistration),"sha256":expected,"checksum_path":str(checksum),"checksum_sha256":sha256_file(checksum),"prior_inventory_entry_count":record["prior_inventory_entry_count"],"finalization_record_path":str(finalization),"finalization_record_sha256":match.group(1),**{key:record[key] for key in ("core_spec_sha256","source_bundle_sha256","preregistration_body_sha256","earlier_powered_inventory_sha256","powered_stage_a_lock_sha256")}}
def calibration_margin(a_auc:float,b_auc:float)->float:
    values=(a_auc-.70,.90-a_auc,b_auc-.40,.60-b_auc,a_auc-b_auc-.10)
    if not all(math.isfinite(value) for value in values): raise RuntimeError("non-finite calibration AUC")
    return min(values)
def calibration_eligible(a_auc:float,b_auc:float)->bool: return calibration_margin(a_auc,b_auc)>=0.0
