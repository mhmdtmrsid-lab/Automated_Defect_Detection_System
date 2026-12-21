"""Shared construction of variant transforms and PatchCore models.

Used by ``scripts/fit_category.py`` and ``scripts/predict.py`` so the
fit-time and predict-time preprocessing can never drift apart. The
transform mirrors ``scripts/run_experiments.py``: optional CLAHE/unsharp
enhancement on the original-resolution PIL image, then resize to the
variant size and convert to a ``[0, 1]`` tensor; ``PatchCore`` itself
applies center-crop + ImageNet normalization.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src.models.patchcore import DefaultPatchCorePreprocess, PatchCore
from src.preprocessing.enhancement import build_enhancer_from_config


def get_variant_config(cfg: Dict[str, Any], variant_name: str) -> Dict[str, Any]:
    """Return the config dict for one ablation variant, or raise clearly."""
    experiments = cfg.get("experiments") or {}
    if variant_name not in experiments:
        raise ValueError(
            f"Unknown variant {variant_name!r}. Available: {sorted(experiments)}"
        )
    return dict(experiments[variant_name])


def preprocessing_spec(
    cfg: Dict[str, Any], variant_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Full preprocessing description stored in checkpoint metadata."""
    spec = dict(cfg.get("preprocessing", {}))
    spec["use_clahe"] = bool(variant_cfg.get("use_clahe", False))
    spec["use_unsharp"] = bool(variant_cfg.get("use_unsharp", False))
    spec["resize_size"] = int(variant_cfg["resize_size"])
    crop_size = variant_cfg.get("crop_size")
    spec["crop_size"] = None if crop_size is None else int(crop_size)
    if "tile_grid_size" in spec:
        spec["tile_grid_size"] = [int(v) for v in spec["tile_grid_size"]]
    return spec


def build_image_transform(
    cfg: Dict[str, Any], variant_cfg: Dict[str, Any]
) -> Callable[[Image.Image], torch.Tensor]:
    """PIL image -> tensor transform for one variant (enhance + resize)."""
    spec = preprocessing_spec(cfg, variant_cfg)
    steps = []
    if spec["use_clahe"] or spec["use_unsharp"]:
        steps.append(build_enhancer_from_config(spec))
    steps.extend(
        [
            T.Resize(
                (spec["resize_size"], spec["resize_size"]),
                interpolation=InterpolationMode.BILINEAR,
            ),
            T.ToTensor(),
        ]
    )
    return T.Compose(steps)


def build_patchcore(
    cfg: Dict[str, Any],
    variant_cfg: Dict[str, Any],
    *,
    seed: int,
    device: Optional[torch.device] = None,
) -> PatchCore:
    """Construct an unfitted PatchCore for one variant from the config."""
    model_cfg = cfg["model"]
    spec = preprocessing_spec(cfg, variant_cfg)
    preprocess = DefaultPatchCorePreprocess(
        resize_size=spec["resize_size"], crop_size=spec["crop_size"]
    )
    return PatchCore(
        backbone_layers=model_cfg["layers"],
        pretrained=bool(model_cfg["pretrained"]),
        neighborhood_kernel=int(model_cfg["neighborhood_kernel"]),
        target_embed_dim=int(model_cfg["target_embed_dim"]),
        coreset_ratio=float(model_cfg["coreset_ratio"]),
        proj_dim=int(model_cfg["proj_dim"]),
        chunk_size=int(model_cfg["chunk_size"]),
        gaussian_sigma=float(model_cfg["gaussian_sigma"]),
        seed=int(seed),
        preprocess=preprocess,
        device=device,
    )


def enhancer_from_metadata(metadata: Dict[str, Any]):
    """Rebuild the PIL enhancer recorded in checkpoint metadata, if any.

    Returns ``None`` when the checkpoint variant used no enhancement.
    """
    spec = dict(metadata.get("preprocessing") or {})
    if not (spec.get("use_clahe") or spec.get("use_unsharp")):
        return None
    return build_enhancer_from_config(spec)


def image_to_tensor(
    image: Image.Image, metadata: Dict[str, Any]
) -> Tuple[torch.Tensor, Image.Image]:
    """Prepare one PIL image for a checkpoint model.

    Applies the recorded enhancement (if any) and resize, returning the
    ``(1, 3, H, W)`` input tensor plus the aligned (resized + cropped,
    unenhanced) RGB image that matches the anomaly map pixel-for-pixel.
    """
    from src.inference import aligned_input_image

    spec = dict(metadata.get("preprocessing") or {})
    resize_size = spec.get("resize_size")
    crop_size = spec.get("crop_size")

    aligned = aligned_input_image(
        image, resize_size=resize_size, crop_size=crop_size
    )

    working = image.convert("RGB")
    enhancer = enhancer_from_metadata(metadata)
    if enhancer is not None:
        working = enhancer(working)
    if resize_size is not None and working.size != (resize_size, resize_size):
        working = working.resize((resize_size, resize_size), Image.BILINEAR)
    tensor = T.ToTensor()(working).unsqueeze(0)
    return tensor, aligned
