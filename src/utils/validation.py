"""Pure-Python validation helpers for config and MVTec AD layout.

This module deliberately avoids importing torch/torchvision so validation can
run (and be unit-tested) in a lightweight environment before any expensive
model work starts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

MVTEC_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _require_mapping(cfg: Dict[str, Any], key: str, errors: List[str]) -> Dict[str, Any]:
    value = cfg.get(key)
    if not isinstance(value, dict):
        errors.append(f"{key} must be a mapping")
        return {}
    return value


def _check_positive_int(section: Dict[str, Any], section_name: str, key: str,
                        errors: List[str], *, required: bool = True) -> Optional[int]:
    if key not in section:
        if required:
            errors.append(f"{section_name}.{key} is required")
        return None
    value = section[key]
    if not _is_int(value) or value <= 0:
        errors.append(f"{section_name}.{key} must be a positive integer, got {value!r}")
        return None
    return int(value)


def _check_crop(resize_size: Optional[int], crop_size: Any, label: str,
                errors: List[str]) -> None:
    if crop_size is None:
        return
    if not _is_int(crop_size) or crop_size <= 0:
        errors.append(f"{label} must be null or a positive integer, got {crop_size!r}")
        return
    if resize_size is not None and crop_size > resize_size:
        errors.append(
            f"{label} ({crop_size}) must not exceed resize size ({resize_size})"
        )


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a parsed config dict, raising ValueError listing all problems."""
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping, got {type(cfg).__name__}")

    errors: List[str] = []

    seed = cfg.get("seed", 42)
    if not _is_int(seed) or seed < 0:
        errors.append(f"seed must be a non-negative integer, got {seed!r}")

    paths = _require_mapping(cfg, "paths", errors)
    for key in ("data_dir", "results_dir"):
        if not isinstance(paths.get(key), str) or not paths.get(key):
            errors.append(f"paths.{key} must be a non-empty string")

    data = _require_mapping(cfg, "data", errors)
    image_size = _check_positive_int(data, "data", "image_size", errors)
    if "crop_size" in data:
        _check_crop(image_size, data.get("crop_size"), "data.crop_size", errors)
    _check_positive_int(data, "data", "batch_size", errors, required=False)
    if "num_workers" in data and (not _is_int(data["num_workers"]) or data["num_workers"] < 0):
        errors.append(f"data.num_workers must be a non-negative integer, got {data['num_workers']!r}")

    preprocessing = cfg.get("preprocessing", {})
    if not isinstance(preprocessing, dict):
        errors.append("preprocessing must be a mapping")
        preprocessing = {}
    if "clip_limit" in preprocessing and (
            not _is_number(preprocessing["clip_limit"]) or preprocessing["clip_limit"] <= 0):
        errors.append("preprocessing.clip_limit must be a positive number")
    if "tile_grid_size" in preprocessing:
        tile = preprocessing["tile_grid_size"]
        if (not isinstance(tile, (list, tuple)) or len(tile) != 2
                or any(not _is_int(v) or v <= 0 for v in tile)):
            errors.append("preprocessing.tile_grid_size must be two positive integers")
    for key in ("unsharp_sigma", "unsharp_amount"):
        if key in preprocessing and (not _is_number(preprocessing[key]) or preprocessing[key] < 0):
            errors.append(f"preprocessing.{key} must be a non-negative number")

    model = _require_mapping(cfg, "model", errors)
    if "pretrained" in model and not _is_bool(model["pretrained"]):
        errors.append("model.pretrained must be a boolean")
    layers = model.get("layers")
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(not isinstance(v, str) or not v for v in layers)):
        errors.append("model.layers must be a non-empty list of layer names")
    for key in ("neighborhood_kernel", "target_embed_dim", "proj_dim", "chunk_size"):
        _check_positive_int(model, "model", key, errors)
    coreset = model.get("coreset_ratio")
    if not _is_number(coreset) or not (0.0 < float(coreset) <= 1.0):
        errors.append(f"model.coreset_ratio must be in (0, 1], got {coreset!r}")
    sigma = model.get("gaussian_sigma")
    if not _is_number(sigma) or float(sigma) < 0:
        errors.append(f"model.gaussian_sigma must be a non-negative number, got {sigma!r}")

    evaluation = cfg.get("evaluation", {})
    if not isinstance(evaluation, dict):
        errors.append("evaluation must be a mapping")
        evaluation = {}
    fpr = evaluation.get("fpr_limit", 0.3)
    if not _is_number(fpr) or not (0.0 < float(fpr) <= 1.0):
        errors.append(f"evaluation.fpr_limit must be in (0, 1], got {fpr!r}")

    experiments = cfg.get("experiments", {})
    if not isinstance(experiments, dict):
        errors.append("experiments must be a mapping")
        experiments = {}
    for name, variant in experiments.items():
        label = f"experiments.{name}"
        if not isinstance(variant, dict):
            errors.append(f"{label} must be a mapping")
            continue
        for key in ("use_clahe", "use_unsharp"):
            if key not in variant:
                errors.append(f"{label}.{key} is required")
            elif not _is_bool(variant[key]):
                errors.append(f"{label}.{key} must be a boolean")
        resize = _check_positive_int(variant, label, "resize_size", errors)
        if "crop_size" not in variant:
            errors.append(f"{label}.crop_size is required (use null to disable)")
        else:
            _check_crop(resize, variant.get("crop_size"), f"{label}.crop_size", errors)

    if errors:
        raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))
    return cfg


def _image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_dataset(
    data_dir: Union[str, Path],
    categories: Optional[Sequence[str]] = None,
    *,
    require_all: bool = False,
) -> List[str]:
    """Validate MVTec AD layout before expensive runs; return category list.

    With ``require_all=True`` all 15 official categories must be present and
    no extra category directories may exist. Otherwise only ``categories``
    (default: all 15) are validated. Every selected category must have
    train/good images, test/good images, at least one defect type with
    images, and a matching ground-truth mask for every defective image.
    """
    root = Path(data_dir)
    errors: List[str] = []
    if not root.is_dir():
        raise ValueError(f"MVTec AD data directory not found: {root}")

    selected = list(categories) if categories is not None else list(MVTEC_CATEGORIES)
    if not selected:
        raise ValueError("No categories selected for validation")
    duplicates = sorted({c for c in selected if selected.count(c) > 1})
    if duplicates:
        errors.append(f"duplicate categories selected: {', '.join(duplicates)}")
    unknown = [c for c in selected if c not in MVTEC_CATEGORIES]
    if unknown:
        errors.append(
            "unknown MVTec AD categories: " + ", ".join(unknown)
            + f" (official: {', '.join(MVTEC_CATEGORIES)})"
        )

    if require_all:
        present = {p.name for p in root.iterdir() if p.is_dir()}
        missing = [c for c in MVTEC_CATEGORIES if c not in present]
        extra = sorted(present - set(MVTEC_CATEGORIES))
        if missing:
            errors.append("missing categories: " + ", ".join(missing))
        if extra:
            errors.append("unexpected extra category directories: " + ", ".join(extra))
        selected = list(MVTEC_CATEGORIES)

    for category in selected:
        if category in unknown:
            continue
        cat_dir = root / category
        if not cat_dir.is_dir():
            errors.append(f"{category}: category directory missing ({cat_dir})")
            continue
        if not _image_files(cat_dir / "train" / "good"):
            errors.append(f"{category}: no training images in train/good")
        if not _image_files(cat_dir / "test" / "good"):
            errors.append(f"{category}: no test images in test/good")

        test_dir = cat_dir / "test"
        defect_dirs = []
        if test_dir.is_dir():
            defect_dirs = sorted(
                d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
            )
        if not defect_dirs:
            errors.append(f"{category}: no defect types under test/")
            continue
        for defect_dir in defect_dirs:
            images = _image_files(defect_dir)
            if not images:
                errors.append(f"{category}/{defect_dir.name}: no defective test images")
                continue
            gt_dir = cat_dir / "ground_truth" / defect_dir.name
            missing_masks = [
                img.name for img in images
                if not (gt_dir / f"{img.stem}_mask.png").is_file()
            ]
            if missing_masks:
                shown = ", ".join(missing_masks[:5])
                suffix = f" (+{len(missing_masks) - 5} more)" if len(missing_masks) > 5 else ""
                errors.append(
                    f"{category}/{defect_dir.name}: missing ground-truth masks for "
                    f"{shown}{suffix}"
                )

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))
    return selected
