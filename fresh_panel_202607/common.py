"""Shared immutable-artifact and manifest helpers for the fresh panel."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                return h.hexdigest()
            h.update(block)


def sha256_tree(path: str | Path) -> str:
    """Hash a file or every regular file in a directory with relative paths."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"refusing to hash empty directory: {path}")
    for item in files:
        rel = item.relative_to(path).as_posix().encode("utf-8")
        h.update(len(rel).to_bytes(8, "big")); h.update(rel)
        digest = sha256_file(item).encode("ascii")
        h.update(digest)
    return h.hexdigest()


def write_json_atomic(path: str | Path, value: Any, mode: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp, path)
        if mode is not None:
            os.chmod(path, mode)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def require_new(path: str | Path) -> None:
    if Path(path).exists():
        raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")


def read_spec(panel_dir: str | Path) -> dict[str, Any]:
    return load_json(Path(panel_dir) / "panel_spec.json")


def artifact_sha(path: str | Path) -> str:
    return sha256_file(path)


def verify_hash(path: str | Path, expected: str, label: str) -> None:
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"{label} hash mismatch: expected {expected}, got {got}")


def pair_by_index(spec: dict[str, Any], pair_index: int) -> dict[str, Any]:
    pairs = spec["panel"]["families"]
    if not 0 <= pair_index < len(pairs):
        raise IndexError(f"pair index {pair_index} outside 0..{len(pairs) - 1}")
    return pairs[pair_index]


def normalized_text(text: str) -> str:
    return " ".join(text.split()).strip()


def text_digest(text: str) -> str:
    return sha256_bytes(normalized_text(text).encode("utf-8"))
