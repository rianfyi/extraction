"""Immutable-artifact, manifest, and frozen selection helpers."""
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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_tree(path: str | Path) -> str:
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"refusing to hash empty directory: {path}")
    h = hashlib.sha256()
    for item in files:
        rel = item.relative_to(path).as_posix().encode("utf-8")
        h.update(len(rel).to_bytes(8, "big")); h.update(rel)
        h.update(sha256_file(item).encode("ascii"))
    return h.hexdigest()


def write_json_atomic(path: str | Path, value: Any, mode: int | None = None) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True); handle.write("\n")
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


def verify_hash(path: str | Path, expected: str, label: str) -> None:
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"{label} hash mismatch: expected {expected}, got {got}")


def read_spec(panel_dir: str | Path) -> dict[str, Any]:
    return load_json(Path(panel_dir) / "panel_spec.json")


def resolve_panel_artifact(panel_dir: str | Path, relative_path: str) -> Path:
    """Resolve a bundled path or a portable non-redistributed reference path."""
    panel = Path(panel_dir).resolve()
    relative = Path(relative_path)
    if relative.is_absolute():
        raise RuntimeError("panel artifact paths must be relative")
    reference_root = Path(os.environ.get("PANEL_REFERENCE_ROOT", panel / "reference")).resolve()
    if relative.parts and relative.parts[0] == "reference":
        return (reference_root / relative.relative_to("reference")).resolve()
    return (panel / relative).resolve()


def panel_cardinalities(spec: dict[str, Any]) -> dict[str, Any]:
    """Derive all planned cardinalities from one validated panel specification."""
    panel = spec["panel"]
    pairs = panel["families"]
    repeats = panel["exposure_repeats"]
    weights = spec["forecast"]["weights_on_b"]
    pair_ids = [pair.get("pair_id") for pair in pairs]
    family_ids = [pair.get("family") for pair in pairs]
    if (not pairs or not repeats or not weights or any(not value for value in pair_ids) or
            any(not value for value in family_ids) or len(pair_ids) != len(set(pair_ids)) or
            len(repeats) != len(set(repeats)) or len(weights) != len(set(weights))):
        raise RuntimeError("panel specification has invalid pair, repeat, or weight identifiers")
    blocks_by_family: dict[str, int] = {}
    for family in family_ids:
        blocks_by_family[family] = blocks_by_family.get(family, 0) + 1
    records_per_pair = 2 * int(panel["members_per_source"]) + int(panel["holdout_per_pair"])
    cells = len(pairs) * len(repeats)
    return {
        "pair_count": len(pairs),
        "family_count": len(blocks_by_family),
        "blocks_by_family": blocks_by_family,
        "records_per_pair": records_per_pair,
        "document_count": len(pairs) * records_per_pair,
        "cell_count": cells,
        "parent_count": 2 * cells,
        "weight_count": len(weights),
        "actual_merge_count": cells * len(weights),
    }


def require_finalized_preregistration(panel_dir: str | Path, spec: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Refuse corpus selection until its local preregistration is finalized and hashed."""
    panel = Path(panel_dir).resolve()
    registration = spec.get("preregistration", {})
    if registration.get("status") != "finalized":
        raise RuntimeError(
            "CORPUS_SELECTION_BLOCKED: finalize and checksum the new preregistration before selecting documents"
        )
    relative_path = registration.get("path")
    relative_checksum = registration.get("checksum_path")
    if not isinstance(relative_path, str) or not isinstance(relative_checksum, str):
        raise RuntimeError("finalized preregistration is missing its path or checksum path")
    reference_root = Path(os.environ.get("PANEL_REFERENCE_ROOT", panel / "reference")).resolve()
    preregistration = resolve_panel_artifact(panel, relative_path)
    checksum_path = resolve_panel_artifact(panel, relative_checksum)
    allowed_roots = (panel, reference_root)
    if not any(root == preregistration or root in preregistration.parents for root in allowed_roots):
        raise RuntimeError("preregistration must be local to this panel or PANEL_REFERENCE_ROOT")
    if not any(root == checksum_path or root in checksum_path.parents for root in allowed_roots):
        raise RuntimeError("preregistration checksum must be local to this panel or PANEL_REFERENCE_ROOT")
    if not preregistration.is_file() or not checksum_path.is_file():
        raise FileNotFoundError("finalized preregistration or checksum is unavailable")
    declared = checksum_path.read_text(encoding="utf-8").split()
    expected_sha256 = registration.get("sha256")
    if (not isinstance(expected_sha256, str) or len(declared) < 1 or
            declared[0] != expected_sha256 or sha256_file(preregistration) != expected_sha256):
        raise RuntimeError("finalized preregistration checksum mismatch")
    starts = spec["dataset"].get("block_starts")
    counts = panel_cardinalities(spec)
    if (not isinstance(starts, list) or len(starts) != counts["pair_count"] or
            any(not isinstance(start, int) or start < 0 for start in starts) or
            len(starts) != len(set(starts))):
        raise RuntimeError("finalized preregistration must freeze one unique non-negative block start per pair")
    expected_prior_entries = registration.get("prior_inventory_entry_count")
    if not isinstance(expected_prior_entries, int) or expected_prior_entries < 1:
        raise RuntimeError("finalized preregistration must freeze a positive prior-inventory entry count")
    return preregistration, {
        "path": str(preregistration),
        "sha256": sha256_file(preregistration),
        "checksum_path": str(checksum_path),
        "checksum_sha256": sha256_file(checksum_path),
        "prior_inventory_entry_count": expected_prior_entries,
    }


def normalized_text(text: str) -> str:
    return " ".join(text.split()).strip()


def text_digest(text: str) -> str:
    return sha256_bytes(normalized_text(text).encode("utf-8"))


def pair_by_index(spec: dict[str, Any], pair_index: int) -> dict[str, Any]:
    pairs = spec["panel"]["families"]
    if not 0 <= pair_index < len(pairs):
        raise IndexError(f"pair index {pair_index} outside 0..{len(pairs) - 1}")
    return pairs[pair_index]


def cell_by_index(index: dict[str, Any], cell_index: int) -> dict[str, Any]:
    cells = index["level_cells"]
    if not 0 <= cell_index < len(cells):
        raise IndexError(f"cell index {cell_index} outside 0..{len(cells) - 1}")
    return cells[cell_index]


def selection_rule(scores: dict[int, dict[str, float]], repeats: list[int]) -> tuple[int, bool]:
    """Frozen Stage-S rule. Return repeat and whether it was screen-admissible."""
    admissible = [r for r in repeats if 0.40 <= scores[r]["b_auc"] <= 0.60 and scores[r]["a_auc"] - scores[r]["b_auc"] >= 0.10]
    pool = admissible or repeats
    # Stable tuple ordering implements closest-to-.80, then smaller repeat.
    chosen = min(pool, key=lambda r: (abs(scores[r]["a_auc"] - 0.80), r))
    return chosen, bool(admissible)


def confirm_eligible(a_auc: float, b_auc: float) -> bool:
    return bool(0.70 <= a_auc <= 0.90 and 0.40 <= b_auc <= 0.60 and a_auc - b_auc >= 0.10)
