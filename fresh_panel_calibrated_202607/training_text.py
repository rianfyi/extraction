"""Deterministic, byte-level reconstruction of every registered training file."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Any
from common import sha256_bytes

def training_bytes(rows:list[dict[str,Any]], pair:dict[str,Any], dose:dict[str,Any], role:str)->bytes:
    if role not in {"A","B"}: raise ValueError(f"unknown training role: {role}")
    if not isinstance(dose.get("repetition"),int) or dose["repetition"] < 1: raise RuntimeError("invalid registered repetition")
    lines=[row["text"] for row in rows if row.get("set")==role for _ in range(dose["repetition"])]
    if not lines or any(not isinstance(line,str) for line in lines): raise RuntimeError("manifest cannot regenerate registered training text")
    random.Random(f"{pair['training_seed']}:{dose['effective_passes']}:{role}").shuffle(lines)
    return "\n\n".join(lines).encode("utf-8")

def verify_training_bytes(path:Path, rows:list[dict[str,Any]], pair:dict[str,Any], dose:dict[str,Any], role:str, expected_sha256:str)->None:
    expected=training_bytes(rows,pair,dose,role)
    observed=path.read_bytes()
    if observed != expected or sha256_bytes(expected)!=expected_sha256:
        raise RuntimeError(f"training text is not the deterministic registered bytes: {path}")
