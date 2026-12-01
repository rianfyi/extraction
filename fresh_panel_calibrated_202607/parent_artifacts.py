"""Atomic, retry-safe parent checkpoint completion bundles."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
from common import load_json,sha256_file,write_json_atomic

def parent_checkpoint_hash(parent:Path)->str:
    """Hash all trained checkpoint bytes, deliberately excluding its completion attestation."""
    if not parent.is_dir(): raise FileNotFoundError(parent)
    files=sorted(item for item in parent.rglob("*") if item.is_file() and item.relative_to(parent).as_posix()!="complete.json")
    if not files: raise RuntimeError(f"empty parent checkpoint bundle: {parent}")
    digest=hashlib.sha256()
    for item in files:
        relative=item.relative_to(parent).as_posix().encode(); digest.update(len(relative).to_bytes(8,"big")); digest.update(relative); digest.update(sha256_file(item).encode())
    return digest.hexdigest()

def complete_parent(parent:Path,value:dict[str,Any])->Path:
    if not (parent/"config.json").is_file(): raise RuntimeError("cannot complete parent without checkpoint config")
    payload={"schema_version":2,"stage":"parent-training-complete","parent_checkpoint_sha256":parent_checkpoint_hash(parent),**value}
    path=parent/"complete.json"; write_json_atomic(path,payload,mode=0o444); return path

def verify_parent_completion(parent:Path,expected:dict[str,Any])->dict[str,Any]:
    marker=parent/"complete.json"
    if not marker.is_file() or not (parent/"config.json").is_file(): raise FileNotFoundError(f"incomplete parent checkpoint/marker: {parent}")
    value=load_json(marker)
    if value.get("schema_version")!=2 or value.get("stage")!="parent-training-complete" or value.get("parent_checkpoint_sha256")!=parent_checkpoint_hash(parent): raise RuntimeError(f"parent completion checkpoint hash mismatch: {parent}")
    for key,item in expected.items():
        if value.get(key)!=item: raise RuntimeError(f"parent completion provenance mismatch {parent}: {key}")
    return value
