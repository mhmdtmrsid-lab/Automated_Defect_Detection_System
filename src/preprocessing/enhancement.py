"""Deterministic image enhancement transforms for industrial defect detection.

Provides CLAHE on the L channel (LAB color space) and optional mild unsharp
masking operating on RGB PIL images or NumPy arrays before resizing and
ImageNet normalization.
"""

from typing import Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image


class ImageEnhancer:
    """Configurable, deterministic RGB image enhancer (CLAHE + unsharp masking).

    Each stage can be independently toggled via ``use_clahe`` and ``use_unsharp``.
    Inputs may be ``PIL.Image.Image`` or ``np.ndarray``; RGB 3-channel output
    matching the input container type is always preserved.
    """

    def __init__(
        self,
        use_clahe: bool = True,
        clip_limit: float = 2.0,
        tile_grid_size: Sequence[int] = (8, 8),
        use_unsharp: bool = True,
        unsharp_sigma: float = 1.0,
        unsharp_amount: float = 0.5,
    ) -> None:
        """Initialize the enhancement pipeline.

        Args:
            use_clahe: Apply CLAHE to the L channel in LAB color space.
            clip_limit: Contrast limit for CLAHE (default ``2.0``).
            tile_grid_size: Grid size ``(rows, cols)`` for CLAHE (default ``(8, 8)``).
            use_unsharp: Apply mild unsharp masking after CLAHE.
            unsharp_sigma: Gaussian blur sigma for unsharp masking (default ``1.0``).
            unsharp_amount: Sharpening blend weight (default ``0.5``).
        """
        self.use_clahe = bool(use_clahe)
        self.clip_limit = float(clip_limit)
        self.tile_grid_size: Tuple[int, int] = (
            int(tile_grid_size[0]),
            int(tile_grid_size[1]),
        )
        self.use_unsharp = bool(use_unsharp)
        self.unsharp_sigma = float(unsharp_sigma)
        self.unsharp_amount = float(unsharp_amount)

    def _enhance_uint8_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Apply enabled enhancement steps to a uint8 `(H, W, 3)` RGB array."""
        out = rgb
        if self.use_clahe:
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=self.tile_grid_size,
            )
            l_eq = clahe.apply(l_chan)
            lab_eq = cv2.merge((l_eq, a_chan, b_chan))
            out = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

        if self.use_unsharp and self.unsharp_amount > 0.0:
            img_f = out.astype(np.float32)
            blurred = cv2.GaussianBlur(
                img_f,
                ksize=(0, 0),
                sigmaX=self.unsharp_sigma,
                sigmaY=self.unsharp_sigma,
            )
            sharpened = img_f + self.unsharp_amount * (img_f - blurred)
            out = np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)

        return out

    def __call__(
        self, image: Union[Image.Image, np.ndarray]
    ) -> Union[Image.Image, np.ndarray]:
        """Enhance an image while preserving its type and RGB 3-channel format."""
        if isinstance(image, Image.Image):
            rgb_img = image.convert("RGB")
            if not self.use_clahe and not self.use_unsharp:
                return rgb_img
            arr = np.asarray(rgb_img, dtype=np.uint8)
            enhanced = self._enhance_uint8_rgb(arr)
            return Image.fromarray(enhanced, mode="RGB")

        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)

        if not self.use_clahe and not self.use_unsharp:
            return arr

        was_float = np.issubdtype(arr.dtype, np.floating)
        if was_float:
            uint8_arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            enhanced_u8 = self._enhance_uint8_rgb(uint8_arr)
            return (enhanced_u8.astype(np.float32) / 255.0).astype(arr.dtype)

        return self._enhance_uint8_rgb(arr.astype(np.uint8))


def build_enhancer_from_config(cfg: dict) -> ImageEnhancer:
    """Construct an ``ImageEnhancer`` from a variant/preprocessing config dict."""
    return ImageEnhancer(
        use_clahe=bool(cfg.get("use_clahe", False)),
        clip_limit=float(cfg.get("clip_limit", 2.0)),
        tile_grid_size=cfg.get("tile_grid_size", (8, 8)),
        use_unsharp=bool(cfg.get("use_unsharp", False)),
        unsharp_sigma=float(cfg.get("unsharp_sigma", 1.0)),
        unsharp_amount=float(cfg.get("unsharp_amount", 0.5)),
    )
