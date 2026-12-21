"""Single-image inference result logic and heatmap rendering.

Pure NumPy/PIL helpers shared by ``scripts/predict.py`` and the tests:
summarizing an anomaly map into score/decision/peak/bounding-box, and
rendering heatmap + overlay PNGs without matplotlib or OpenCV.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image


def summarize_anomaly_map(
    anomaly_map: np.ndarray,
    *,
    threshold: Optional[float] = None,
    pixel_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Summarize one ``(H, W)`` anomaly map.

    The image score is the map maximum (matching ``PatchCore.predict``).
    Decision is ``"defective"`` when ``score > threshold``, ``"good"``
    when ``score <= threshold``, and ``"unknown"`` without a threshold.

    The bounding box covers pixels ``>= pixel_threshold``. When
    ``pixel_threshold`` is not given it defaults to the image threshold,
    or to 75% of the peak score when no threshold is available either.
    Coordinates are inclusive pixel indices in map space, plus normalized
    ``[0, 1]`` versions for resolution-independent display.
    """
    amap = np.asarray(anomaly_map, dtype=np.float64)
    if amap.ndim != 2 or amap.size == 0:
        raise ValueError(f"anomaly_map must be a non-empty 2-D array, got {amap.shape}")
    if not np.all(np.isfinite(amap)):
        raise ValueError("anomaly_map must contain only finite values")
    for name, value in (("threshold", threshold), ("pixel_threshold", pixel_threshold)):
        if value is not None and not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite, got {value!r}")

    height, width = amap.shape
    peak_index = int(np.argmax(amap))
    peak_y, peak_x = divmod(peak_index, width)
    score = float(amap[peak_y, peak_x])

    if threshold is None:
        decision = "unknown"
    elif score > float(threshold):
        decision = "defective"
    else:
        decision = "good"

    if pixel_threshold is not None:
        effective_pixel_threshold = float(pixel_threshold)
        pixel_threshold_source = "argument"
    elif threshold is not None:
        effective_pixel_threshold = float(threshold)
        pixel_threshold_source = "image_threshold"
    else:
        effective_pixel_threshold = 0.75 * score
        pixel_threshold_source = "peak_fraction"

    above = amap >= effective_pixel_threshold
    if np.any(above):
        rows = np.where(np.any(above, axis=1))[0]
        cols = np.where(np.any(above, axis=0))[0]
        y_min, y_max = int(rows[0]), int(rows[-1])
        x_min, x_max = int(cols[0]), int(cols[-1])
        bounding_box: Optional[Dict[str, Any]] = {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "normalized": {
                "x_min": x_min / width,
                "y_min": y_min / height,
                "x_max": (x_max + 1) / width,
                "y_max": (y_max + 1) / height,
            },
            "pixel_count": int(np.sum(above)),
        }
    else:
        bounding_box = None

    return {
        "score": score,
        "threshold": None if threshold is None else float(threshold),
        "decision": decision,
        "pixel_threshold": effective_pixel_threshold,
        "pixel_threshold_source": pixel_threshold_source,
        "peak": {
            "x": int(peak_x),
            "y": int(peak_y),
            "value": score,
            "normalized": {
                "x": (peak_x + 0.5) / width,
                "y": (peak_y + 0.5) / height,
            },
        },
        "bounding_box": bounding_box,
        "map_shape": [int(height), int(width)],
    }


# Compact jet-like colormap anchors (position, RGB) for heatmap rendering.
_COLORMAP_ANCHORS = (
    (0.00, (0, 0, 143)),
    (0.11, (0, 0, 255)),
    (0.36, (0, 255, 255)),
    (0.61, (255, 255, 0)),
    (0.86, (255, 0, 0)),
    (1.00, (128, 0, 0)),
)


def colorize_anomaly_map(
    anomaly_map: np.ndarray,
    *,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Image.Image:
    """Render an anomaly map as an RGB heatmap image (jet-like colors)."""
    amap = np.asarray(anomaly_map, dtype=np.float64)
    if amap.ndim != 2 or amap.size == 0:
        raise ValueError(f"anomaly_map must be a non-empty 2-D array, got {amap.shape}")
    if not np.all(np.isfinite(amap)):
        raise ValueError("anomaly_map must contain only finite values")
    low = float(np.min(amap)) if vmin is None else float(vmin)
    high = float(np.max(amap)) if vmax is None else float(vmax)
    if high <= low:
        high = low + 1e-6
    normalized = np.clip((amap - low) / (high - low), 0.0, 1.0)

    positions = np.array([a[0] for a in _COLORMAP_ANCHORS])
    colors = np.array([a[1] for a in _COLORMAP_ANCHORS], dtype=np.float64)
    rgb = np.stack(
        [np.interp(normalized, positions, colors[:, channel]) for channel in range(3)],
        axis=-1,
    )
    return Image.fromarray(np.rint(rgb).astype(np.uint8), mode="RGB")


def overlay_heatmap(
    image: Image.Image,
    anomaly_map: np.ndarray,
    *,
    alpha: float = 0.5,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Image.Image:
    """Blend a colorized anomaly map over ``image`` (resized to map size)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    heatmap = colorize_anomaly_map(anomaly_map, vmin=vmin, vmax=vmax)
    base = image.convert("RGB")
    if base.size != heatmap.size:
        base = base.resize(heatmap.size, Image.BILINEAR)
    return Image.blend(base, heatmap, alpha)


def aligned_input_image(
    image: Image.Image,
    *,
    resize_size: Optional[int],
    crop_size: Optional[int],
) -> Image.Image:
    """Resize + center-crop a PIL image exactly as the model pipeline does.

    The returned image aligns pixel-for-pixel with the anomaly map, so it
    is the right base for overlays and for the holographic viewer.
    """
    out = image.convert("RGB")
    if resize_size is not None and out.size != (resize_size, resize_size):
        out = out.resize((resize_size, resize_size), Image.BILINEAR)
    if crop_size is not None and (out.width > crop_size or out.height > crop_size):
        if out.width < crop_size or out.height < crop_size:
            raise ValueError(
                f"Cannot center-crop image size {out.size} to larger size {crop_size}."
            )
        left = (out.width - crop_size) // 2
        top = (out.height - crop_size) // 2
        out = out.crop((left, top, left + crop_size, top + crop_size))
    return out
