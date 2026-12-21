"""Evaluation metrics for image-level and pixel-level anomaly detection."""

from typing import Dict, List, Union

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata


def _to_numpy(arr: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a detached CPU NumPy array."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _validate_finite(name: str, arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC via average ranks (Mann-Whitney U), handling tied scores."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(
            f"labels and scores must have matching lengths, got "
            f"{y_true.size} and {y_score.size}")
    _validate_finite("scores", y_score)
    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("labels must be binary (0 = normal, 1 = defective)")
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both normal (0) and defective (1) samples")
    ranks = rankdata(y_score, method="average")
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def _paired_spatial(masks, anomaly_maps):
    gt_raw = _squeeze_spatial(_to_numpy(masks))
    preds_raw = _squeeze_spatial(_to_numpy(anomaly_maps))
    if gt_raw.shape != preds_raw.shape:
        raise ValueError(
            f"masks and anomaly_maps must have matching shapes, got "
            f"{gt_raw.shape} and {preds_raw.shape}")
    _validate_finite("masks", gt_raw)
    preds = _validate_finite("anomaly_maps", preds_raw)
    return gt_raw > 0.5, preds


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
    y_true = _to_numpy(labels).ravel()
    y_score = _to_numpy(scores).ravel()
    if y_true.size != y_score.size:
        raise ValueError(
            f"labels and scores must have matching lengths, got "
            f"{y_true.size} and {y_score.size}")
    return _roc_auc(y_true, y_score)


def pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """Compute pixel-level ROC AUC across all pixels in the evaluation set.

    Args:
        masks: Binary ground-truth masks of shape ``(N, H, W)`` or ``(N, 1, H, W)``.
        anomaly_maps: Continuous anomaly maps of the same spatial shape.

    Returns:
        Pixel-level AUROC in ``[0.0, 1.0]``.
    """
    gt, preds = _paired_spatial(masks, anomaly_maps)
    return _roc_auc(gt.astype(np.uint8).ravel(), preds.ravel())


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
    if not np.isfinite(fpr_limit) or not (0.0 < fpr_limit <= 1.0):
        raise ValueError(f"fpr_limit must be in (0, 1], got {fpr_limit}")
    if not isinstance(num_thresholds, int) or isinstance(num_thresholds, bool) \
            or num_thresholds < 2:
        raise ValueError(f"num_thresholds must be an integer >= 2, got {num_thresholds!r}")

    gt, preds = _paired_spatial(masks, anomaly_maps)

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

    auc = float(np.trapezoid(pro_clipped, fpr_clipped)) if hasattr(np, "trapezoid") else float(np.trapz(pro_clipped, fpr_clipped))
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
    labels_arr = _to_numpy(labels).ravel()
    scores_arr = _to_numpy(scores).ravel()
    masks_arr = _squeeze_spatial(_to_numpy(masks))
    if labels_arr.size != scores_arr.size or labels_arr.size != masks_arr.shape[0]:
        raise ValueError(
            "labels, scores, and masks must describe the same number of images, "
            f"got {labels_arr.size}, {scores_arr.size}, and {masks_arr.shape[0]}")
    return {
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, anomaly_maps),
        "pro": pro_score(masks, anomaly_maps, fpr_limit=fpr_limit),
    }


def _paired_segmentation(masks, anomaly_maps, threshold: float):
    """Validate inputs for thresholded segmentation metrics.

    Accepts a single ``(H, W)`` map/mask as well as ``(N, H, W)`` /
    ``(N, 1, H, W)`` stacks. Returns ``(gt_bool, pred_bool)`` arrays.
    """
    if isinstance(threshold, bool) or not np.isfinite(threshold):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    gt_raw = _to_numpy(masks)
    preds_raw = _to_numpy(anomaly_maps)
    if gt_raw.ndim == 2:
        gt_raw = gt_raw[None, :, :]
    if preds_raw.ndim == 2:
        preds_raw = preds_raw[None, :, :]
    gt, preds = _paired_spatial(gt_raw, preds_raw)
    return gt, preds >= float(threshold)


def _overlap_counts(gt: np.ndarray, pred: np.ndarray):
    tp = int(np.sum(gt & pred))
    fp = int(np.sum(~gt & pred))
    fn = int(np.sum(gt & ~pred))
    return tp, fp, fn


def dice_score(masks, anomaly_maps, threshold: float) -> float:
    """Dice coefficient of ``anomaly_maps >= threshold`` vs ground truth.

    Computed globally over all pixels. Two empty segmentations score 1.0;
    exactly one empty scores 0.0.
    """
    gt, pred = _paired_segmentation(masks, anomaly_maps, threshold)
    tp, fp, fn = _overlap_counts(gt, pred)
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return 1.0
    return float(2 * tp / denominator)


def iou_score(masks, anomaly_maps, threshold: float) -> float:
    """Intersection-over-Union of ``anomaly_maps >= threshold`` vs ground truth.

    Computed globally over all pixels. Two empty segmentations score 1.0;
    exactly one empty scores 0.0.
    """
    gt, pred = _paired_segmentation(masks, anomaly_maps, threshold)
    tp, fp, fn = _overlap_counts(gt, pred)
    denominator = tp + fp + fn
    if denominator == 0:
        return 1.0
    return float(tp / denominator)


def segmentation_metrics(masks, anomaly_maps, threshold: float) -> Dict[str, float]:
    """Return ``{"dice": ..., "iou": ...}`` at the given pixel threshold."""
    return {
        "dice": dice_score(masks, anomaly_maps, threshold),
        "iou": iou_score(masks, anomaly_maps, threshold),
    }
