"""Pickle-free PatchCore checkpoint save/load.

A checkpoint is a directory containing exactly two files:

- ``memory_bank.npy`` — the coreset memory bank as a plain NumPy array
  (written with :func:`numpy.save`, loaded with ``allow_pickle=False``).
- ``metadata.json`` — category, variant, model/preprocessing settings,
  optional calibrated threshold and calibration details, the run
  fingerprint the bank was created from, and the format version.

Only NumPy + stdlib are needed to read/write a checkpoint; reconstructing
the :class:`~src.models.patchcore.PatchCore` model imports torch lazily.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

CHECKPOINT_FORMAT_VERSION = 1
BANK_FILENAME = "memory_bank.npy"
METADATA_FILENAME = "metadata.json"

_REQUIRED_METADATA_KEYS = ("category", "variant", "model", "preprocessing")
_REQUIRED_MODEL_KEYS = (
    "backbone",
    "pretrained",
    "layers",
    "neighborhood_kernel",
    "target_embed_dim",
    "coreset_ratio",
    "proj_dim",
    "chunk_size",
    "gaussian_sigma",
)
_VALID_LAYERS = ("layer1", "layer2", "layer3", "layer4")


def _validate_metadata(metadata: Any) -> Dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a JSON object.")
    version = metadata.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version {version!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}."
        )
    for key in _REQUIRED_METADATA_KEYS:
        if key not in metadata:
            raise ValueError(f"Checkpoint metadata is missing {key!r}.")
    if not isinstance(metadata["category"], str) or not metadata["category"]:
        raise ValueError("Checkpoint metadata 'category' must be a non-empty string.")
    if not isinstance(metadata["variant"], str) or not metadata["variant"]:
        raise ValueError("Checkpoint metadata 'variant' must be a non-empty string.")

    model = metadata["model"]
    if not isinstance(model, dict):
        raise ValueError("Checkpoint metadata 'model' must be an object.")
    for key in _REQUIRED_MODEL_KEYS:
        if key not in model:
            raise ValueError(f"Checkpoint metadata 'model' is missing {key!r}.")
    layers = model["layers"]
    if (
        not isinstance(layers, list)
        or not layers
        or any(layer not in _VALID_LAYERS for layer in layers)
    ):
        raise ValueError(
            f"Checkpoint model layers must be a non-empty list drawn from "
            f"{list(_VALID_LAYERS)}, got {layers!r}."
        )
    for key in ("neighborhood_kernel", "target_embed_dim", "proj_dim", "chunk_size"):
        value = model[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Checkpoint model {key!r} must be a positive integer.")
    if not (0.0 < float(model["coreset_ratio"]) <= 1.0):
        raise ValueError("Checkpoint model 'coreset_ratio' must be in (0, 1].")
    if float(model["gaussian_sigma"]) < 0:
        raise ValueError("Checkpoint model 'gaussian_sigma' must be non-negative.")

    preprocessing = metadata["preprocessing"]
    if not isinstance(preprocessing, dict):
        raise ValueError("Checkpoint metadata 'preprocessing' must be an object.")
    for key in ("resize_size", "crop_size"):
        value = preprocessing.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ValueError(
                f"Checkpoint preprocessing {key!r} must be a positive integer or null."
            )
    resize_size = preprocessing.get("resize_size")
    crop_size = preprocessing.get("crop_size")
    if resize_size is not None and crop_size is not None and crop_size > resize_size:
        raise ValueError("Checkpoint preprocessing crop_size must not exceed resize_size.")

    threshold = metadata.get("threshold")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("Checkpoint 'threshold' must be a number or null.")
        if not math.isfinite(float(threshold)):
            raise ValueError("Checkpoint 'threshold' must be finite.")
    return metadata


def _validate_bank(bank: Any, metadata: Dict[str, Any]) -> np.ndarray:
    bank = np.asarray(bank)
    if bank.ndim != 2:
        raise ValueError(
            f"Memory bank must be a 2-D array (n_patches, embed_dim), got shape {bank.shape}."
        )
    if bank.shape[0] == 0 or bank.shape[1] == 0:
        raise ValueError(f"Memory bank must not be empty, got shape {bank.shape}.")
    if not np.issubdtype(bank.dtype, np.floating):
        raise ValueError(f"Memory bank must have a floating dtype, got {bank.dtype}.")
    if not np.all(np.isfinite(bank)):
        raise ValueError("Memory bank must contain only finite values.")
    expected_dim = int(metadata["model"]["target_embed_dim"])
    if bank.shape[1] != expected_dim:
        raise ValueError(
            f"Memory bank embedding dim {bank.shape[1]} does not match "
            f"metadata target_embed_dim {expected_dim}."
        )
    recorded = metadata.get("memory_bank") or {}
    recorded_shape = recorded.get("shape")
    if recorded_shape is not None and list(bank.shape) != list(recorded_shape):
        raise ValueError(
            f"Memory bank shape {list(bank.shape)} does not match "
            f"metadata shape {list(recorded_shape)}."
        )
    return bank


def save_checkpoint(
    directory: Union[str, Path],
    memory_bank: np.ndarray,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Write ``memory_bank.npy`` + ``metadata.json`` into ``directory``.

    ``metadata`` is completed with ``format_version``, ``created_at`` (UTC)
    and the bank's shape/dtype, validated, and returned as written.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    bank = np.ascontiguousarray(memory_bank, dtype=np.float32)
    complete = dict(metadata)
    complete["format_version"] = CHECKPOINT_FORMAT_VERSION
    complete.setdefault(
        "created_at", datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    complete["memory_bank"] = {
        "file": BANK_FILENAME,
        "shape": [int(bank.shape[0]), int(bank.shape[1])] if bank.ndim == 2 else list(bank.shape),
        "dtype": str(bank.dtype),
    }
    _validate_metadata(complete)
    _validate_bank(bank, complete)

    # Write via temp files + os.replace so an interrupted save cannot
    # leave a half-written checkpoint behind.
    fd, tmp_bank = tempfile.mkstemp(dir=directory, suffix=".npy.tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, bank, allow_pickle=False)
        os.replace(tmp_bank, directory / BANK_FILENAME)
    except BaseException:
        if os.path.exists(tmp_bank):
            os.unlink(tmp_bank)
        raise

    fd, tmp_meta = tempfile.mkstemp(dir=directory, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(complete, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_meta, directory / METADATA_FILENAME)
    except BaseException:
        if os.path.exists(tmp_meta):
            os.unlink(tmp_meta)
        raise
    return complete


def load_checkpoint(
    directory: Union[str, Path],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load and validate a checkpoint; return ``(memory_bank, metadata)``."""
    directory = Path(directory)
    metadata_path = directory / METADATA_FILENAME
    bank_path = directory / BANK_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    if not bank_path.is_file():
        raise FileNotFoundError(f"Checkpoint memory bank not found: {bank_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = _validate_metadata(json.load(handle))

    bank = np.load(bank_path, allow_pickle=False)
    bank = _validate_bank(bank, metadata)
    return bank, metadata


def load_patchcore_checkpoint(
    directory: Union[str, Path],
    device: Optional[Union[str, Any]] = None,
):
    """Reconstruct a fitted PatchCore model from a checkpoint directory.

    Returns ``(model, metadata)``. The model's preprocessing (resize/crop)
    and hyperparameters come from the metadata; image enhancement
    (CLAHE/unsharp) is *not* part of the model and must be applied by the
    caller using ``metadata["preprocessing"]`` — see ``scripts/predict.py``.
    """
    import torch

    from src.models.patchcore import DefaultPatchCorePreprocess, PatchCore

    bank, metadata = load_checkpoint(directory)
    model_cfg = metadata["model"]
    preprocessing = metadata["preprocessing"]

    preprocess = DefaultPatchCorePreprocess(
        resize_size=preprocessing.get("resize_size"),
        crop_size=preprocessing.get("crop_size"),
    )
    model = PatchCore(
        backbone_layers=model_cfg["layers"],
        pretrained=bool(model_cfg["pretrained"]),
        neighborhood_kernel=int(model_cfg["neighborhood_kernel"]),
        target_embed_dim=int(model_cfg["target_embed_dim"]),
        coreset_ratio=float(model_cfg["coreset_ratio"]),
        proj_dim=int(model_cfg["proj_dim"]),
        chunk_size=int(model_cfg["chunk_size"]),
        gaussian_sigma=float(model_cfg["gaussian_sigma"]),
        seed=int(metadata.get("seed", 42)),
        preprocess=preprocess,
        device=device,
    )
    model.memory_bank = torch.from_numpy(np.ascontiguousarray(bank)).to(model.device)
    return model, metadata
