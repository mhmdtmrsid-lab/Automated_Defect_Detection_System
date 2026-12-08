"""Evaluation metrics for image-level and pixel-level anomaly detection."""

from typing import Dict, List, Union

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def _to_numpy(arr: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a detached CPU NumPy array."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _squeeze_spatial(arr: np.ndarray) -> np.ndarray:
    """Normalize `(N, 1, H, W)` or `(N, H, W)` arrays to shape `(N, H, W)`."""
    if arr.ndim == 4 and arr.shape[1] == 1:
        return arr[:, 0, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Expected shape (N, H, W) or (N, 1, H, W), got {arr.shape}")


def image_auroc(labels: Union[np.ndarray, List[int]], scores: Union[np.ndarray, List[float]]) -> float:
    """Compute image-level ROC AUC score.

    Args:
        labels: Binary ground-truth labels (``0`` = good, ``1`` = defective).
        scores: Predicted image-level anomaly scores (higher = more anomalous).

    Returns:
        Image-level AUROC in ``[0.0, 1.0]``.
    """
    y_true = _to_numpy(labels).astype(np.int64).ravel()
    y_score = _to_numpy(scores).astype(np.float64).ravel()
    if np.unique(y_true).size < 2:
        raise ValueError("image_auroc requires both normal (0) and defective (1) samples.")
    return float(roc_auc_score(y_true, y_score))


def pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Compute pixel-level ROC AUC across all pixels in the evaluation set.

    Args:
        masks: Binary ground-truth masks of shape ``(N, H, W)`` or ``(N, 1, H, W)``.
        anomaly_maps: Continuous anomaly maps of the same spatial shape.

    Returns:
        Pixel-level AUROC in ``[0.0, 1.0]``.
    """
    gt = (_squeeze_spatial(_to_numpy(masks)) > 0.5).astype(np.uint8).ravel()
    preds = _squeeze_spatial(_to_numpy(anomaly_maps)).astype(np.float32).ravel()
    if np.unique(gt).size < 2:
        raise ValueError("pixel_auroc requires both normal and defective pixels.")
    return float(roc_auc_score(gt, preds))


def pro_score(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """Compute Per-Region Overlap (PRO) normalized AUC up to ``fpr_limit``.

    Connected components are extracted per ground-truth mask using 8-connectivity
    via ``scipy.ndimage.label``. For fast exact evaluation on full-resolution maps,
    normal pixel scores are sorted once to compute exact FPR at each threshold
    without repeatedly scanning full image arrays.

    Args:
        masks: Binary ground-truth masks of shape ``(N, H, W)`` or ``(N, 1, H, W)``.
        anomaly_maps: Continuous anomaly maps of the same spatial shape.
        fpr_limit: Upper integration bound on false-positive rate (default ``0.3``).
        num_thresholds: Number of thresholds sampled across the score range.

    Returns:
        Normalized PRO AUC in ``[0.0, 1.0]``.
    """
    if not (0.0 < fpr_limit <= 1.0):
        raise ValueError(f"fpr_limit must be in (0, 1], got {fpr_limit}")

    gt = _squeeze_spatial(_to_numpy(masks)) > 0.5
    preds = _squeeze_spatial(_to_numpy(anomaly_maps)).astype(np.float64)

    # Extract score vectors for every connected defect component across all masks.
    structure = np.ones((3, 3), dtype=np.int32)
    region_scores: List[np.ndarray] = []
    for i in range(gt.shape[0]):
        if not np.any(gt[i]):
            continue
        labeled, num_regions = ndimage.label(gt[i], structure=structure)
        for region_id in range(1, num_regions + 1):
            region_scores.append(preds[i][labeled == region_id])

    if not region_scores:
        raise ValueError("pro_score requires at least one defective region in masks.")

    normal_scores = np.sort(preds[~gt])
    if normal_scores.size == 0:
        raise ValueError("pro_score requires normal (non-defective) pixels.")

    # Generate descending thresholds concentrated around the [0, fpr_limit] FPR band
    # plus global extremes so both steep and flat curves integrate accurately.
    q_low = max(0.0, 1.0 - fpr_limit - 0.05)
    quantiles = np.linspace(1.0, q_low, num_thresholds // 2)
    fpr_band_thresholds = np.quantile(normal_scores, quantiles)
    uniform_thresholds = np.linspace(float(preds.max()), float(preds.min()), num_thresholds // 2)
    thresholds = np.unique(np.concatenate([fpr_band_thresholds, uniform_thresholds]))[::-1]

    # Exact FPR = fraction of normal pixels >= threshold, via binary search on sorted array.
    idx = np.searchsorted(normal_scores, thresholds, side="left")
    fprs = (normal_scores.size - idx) / float(normal_scores.size)

    # Compute mean per-region overlap at each threshold.
    pros = np.zeros_like(thresholds, dtype=np.float64)
    for reg in region_scores:
        # reg[:, None] >= thresholds[None, :] would also work, loop keeps memory tiny.
        reg_sorted = np.sort(reg)
        r_idx = np.searchsorted(reg_sorted, thresholds, side="left")
        pros += (reg_sorted.size - r_idx) / float(reg_sorted.size)
    pros /= float(len(region_scores))

    # Anchor curve at (FPR=0, PRO=0) and restrict/interpolate up to fpr_limit.
    fprs = np.concatenate(([0.0], fprs))
    pros = np.concatenate(([0.0], pros))

    # Sort by FPR ascending (ties keep highest PRO via stable ordering).
    order = np.argsort(fprs, kind="mergesort")
    fprs = fprs[order]
    pros = pros[order]

    within = fprs <= fpr_limit
    fpr_clipped = fprs[within]
    pro_clipped = pros[within]

    if fpr_clipped[-1] < fpr_limit:
        # Linearly interpolate PRO right at fpr_limit.
        above_idx = np.searchsorted(fprs, fpr_limit, side="right")
        if above_idx < fprs.size:
            f0, f1 = fprs[above_idx - 1], fprs[above_idx]
            p0, p1 = pros[above_idx - 1], pros[above_idx]
            alpha = (fpr_limit - f0) / max(f1 - f0, 1e-12)
            p_at_limit = p0 + alpha * (p1 - p0)
        else:
            p_at_limit = pro_clipped[-1]
        fpr_clipped = np.append(fpr_clipped, fpr_limit)
        pro_clipped = np.append(pro_clipped, p_at_limit)

    auc = float(np.trapezoid(pro_clipped, fpr_clipped))
    return float(auc / fpr_limit)


def compute_all_metrics(
    labels: Union[np.ndarray, List[int]],
    scores: Union[np.ndarray, List[float]],
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.3,
) -> Dict[str, float]:
    """Compute Image AUROC, Pixel AUROC, and PRO score in one call.

    Args:
        labels: Binary image labels.
        scores: Predicted image anomaly scores.
        masks: Binary ground-truth masks.
        anomaly_maps: Predicted pixel anomaly maps.
        fpr_limit: FPR cutoff for PRO integration (default ``0.3``).

    Returns:
        Dictionary with keys ``'image_auroc'``, ``'pixel_auroc'``, and ``'pro'``.
    """
    return {
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, anomaly_maps),
        "pro": pro_score(masks, anomaly_maps, fpr_limit=fpr_limit),
    }
