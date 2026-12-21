"""Baseline and proposed defect detection model definitions.

Exports are lazy so the pickle-free checkpoint helpers (NumPy-only) can be
imported without torch installed; PatchCore imports torch only on use.
"""

from typing import Any

__all__ = [
    "DefaultPatchCorePreprocess",
    "PatchCore",
    "center_crop_tensor",
    "load_checkpoint",
    "load_patchcore_checkpoint",
    "save_checkpoint",
]

_CHECKPOINT_EXPORTS = {"load_checkpoint", "load_patchcore_checkpoint", "save_checkpoint"}
_PATCHCORE_EXPORTS = {"DefaultPatchCorePreprocess", "PatchCore", "center_crop_tensor"}


def __getattr__(name: str) -> Any:
    if name in _CHECKPOINT_EXPORTS:
        from src.models import checkpoint

        return getattr(checkpoint, name)
    if name in _PATCHCORE_EXPORTS:
        from src.models import patchcore

        return getattr(patchcore, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
