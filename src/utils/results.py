"""Run fingerprints, result merging, and atomic CSV writes (pure stdlib).

A result row may only be reused when its fingerprint matches the fingerprint
of the run that would be executed now. The fingerprint covers the relevant
config, seed, category, result-affecting source files, and a dataset
manifest summary (relative paths + file sizes, never file contents).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Source files whose contents can change numerical results.
_CODE_GLOBS = ("src/**/*.py",)
_CODE_FILES = ("scripts/run_baseline.py", "scripts/run_experiments.py")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_fingerprint(project_root: Union[str, Path] = PROJECT_ROOT) -> str:
    """Hash result-affecting source files (relative path + content)."""
    root = Path(project_root)
    files = set()
    for pattern in _CODE_GLOBS:
        files.update(p for p in root.glob(pattern) if p.is_file())
    for rel in _CODE_FILES:
        path = root / rel
        if path.is_file():
            files.add(path)
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dataset_manifest_fingerprint(category_dir: Union[str, Path]) -> str:
    """Hash a category manifest: sorted relative paths + file sizes only."""
    root = Path(category_dir)
    digest = hashlib.sha256()
    if not root.is_dir():
        digest.update(b"<missing>")
        return digest.hexdigest()
    entries = sorted(
        (p.relative_to(root).as_posix(), p.stat().st_size)
        for p in root.rglob("*") if p.is_file()
    )
    for rel, size in entries:
        digest.update(f"{rel}\0{size}\n".encode("utf-8"))
    return digest.hexdigest()


def relevant_run_spec(
    cfg: Mapping[str, Any],
    *,
    variant_name: str,
    variant_cfg: Mapping[str, Any],
    category: str,
    seed: int,
) -> Dict[str, Any]:
    """Extract only config values that can affect a variant's metrics."""
    use_enhancement = bool(variant_cfg.get("use_clahe")) or bool(
        variant_cfg.get("use_unsharp"))
    return {
        "variant": variant_name,
        "category": category,
        "seed": int(seed),
        "resize_size": variant_cfg.get("resize_size"),
        "crop_size": variant_cfg.get("crop_size"),
        "use_clahe": bool(variant_cfg.get("use_clahe", False)),
        "use_unsharp": bool(variant_cfg.get("use_unsharp", False)),
        # Enhancement parameters only matter when enhancement is enabled.
        "preprocessing": dict(cfg.get("preprocessing", {})) if use_enhancement else {},
        "model": dict(cfg.get("model", {})),
        "evaluation": dict(cfg.get("evaluation", {})),
    }


def run_fingerprint(
    cfg: Mapping[str, Any],
    *,
    variant_name: str,
    variant_cfg: Mapping[str, Any],
    category: str,
    seed: int,
    data_dir: Union[str, Path],
    project_root: Union[str, Path] = PROJECT_ROOT,
) -> str:
    """Compute the reuse fingerprint for one (variant, category, seed) run."""
    payload = {
        "spec": relevant_run_spec(
            cfg, variant_name=variant_name, variant_cfg=variant_cfg,
            category=category, seed=seed,
        ),
        "code": code_fingerprint(project_root),
        "dataset_manifest": dataset_manifest_fingerprint(Path(data_dir) / category),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return _sha256_bytes(canonical.encode("utf-8"))


def fingerprint_matches(
    stored: Optional[Any],
    expected: str,
    *,
    allow_legacy: bool = False,
) -> bool:
    """True only on exact match; legacy rows need explicit opt-in."""
    if stored is None:
        return bool(allow_legacy)
    text = str(stored).strip()
    if not text or text.lower() == "nan":
        return bool(allow_legacy)
    return text == expected


def read_csv_rows(path: Union[str, Path]) -> List[Dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def merge_result_rows(
    existing: Sequence[Mapping[str, Any]],
    new: Sequence[Mapping[str, Any]],
    key_fields: Sequence[str],
) -> List[Dict[str, Any]]:
    """Upsert ``new`` rows into ``existing`` by key, preserving other rows."""
    def key(row: Mapping[str, Any]) -> tuple:
        return tuple(str(row.get(field, "")) for field in key_fields)

    merged: List[Dict[str, Any]] = [dict(row) for row in existing]
    positions = {key(row): idx for idx, row in enumerate(merged)}
    for row in new:
        row_key = key(row)
        if row_key in positions:
            merged[positions[row_key]] = dict(row)
        else:
            positions[row_key] = len(merged)
            merged.append(dict(row))
    return merged


def write_csv_atomic(path: Union[str, Path], rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write rows to CSV via a temp file in the same directory + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for field in row.keys():
            if field not in fieldnames:
                fieldnames.append(str(field))
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if fieldnames:
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def merge_and_write_csv(
    path: Union[str, Path],
    new_rows: Sequence[Mapping[str, Any]],
    key_fields: Sequence[str],
) -> List[Dict[str, Any]]:
    """Merge new rows into the CSV at ``path`` atomically; return merged rows."""
    merged = merge_result_rows(read_csv_rows(path), new_rows, key_fields)
    write_csv_atomic(path, merged)
    return merged
