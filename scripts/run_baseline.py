"""Run the PatchCore baseline on MVTec AD and log metrics, maps, and figures."""

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import build_dataloaders, get_category_type
from src.evaluation.metrics import compute_all_metrics
from src.models.patchcore import (
    DefaultPatchCorePreprocess,
    PatchCore,
    center_crop_tensor,
)
from src.utils.config import load_config
from src.utils.results import (
    merge_result_rows,
    read_csv_rows,
    run_fingerprint,
    write_csv_atomic,
)
from src.utils.seed import set_seed
from src.utils.validation import validate_config, validate_dataset


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run PatchCore baseline evaluation on MVTec AD."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config YAML (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to evaluate (default: all 15 categories).",
    )
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=None,
        help="Override coreset subsampling ratio (default: from configs/config.yaml).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override initial image resize size (default: from configs/config.yaml).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override GPU nearest-neighbor query chunk size.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory for CSV results (default: from configs/config.yaml).",
    )
    return parser.parse_args()


def _select_qualitative_indices(
    labels: np.ndarray, masks: np.ndarray
) -> List[int]:
    """Select 3 defective test indices: smallest, median, and upper-quartile defect."""
    defective_indices = np.where(labels == 1)[0]
    if defective_indices.size == 0:
        return []

    areas = masks[defective_indices].reshape(len(defective_indices), -1).sum(axis=1)
    order = np.argsort(areas)
    sorted_idx = defective_indices[order]

    if len(sorted_idx) == 1:
        return [int(sorted_idx[0])]
    if len(sorted_idx) == 2:
        return [int(sorted_idx[0]), int(sorted_idx[1])]

    small_i = int(sorted_idx[0])
    med_i = int(sorted_idx[len(sorted_idx) // 2])
    large_i = int(sorted_idx[int(0.85 * (len(sorted_idx) - 1))])
    return [small_i, med_i, large_i]


def save_qualitative_figure(
    category: str,
    images: np.ndarray,
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    defect_types: List[str],
    out_path: Path,
) -> None:
    """Save a 3-example figure (Image, GT Mask, Anomaly Map Overlay) under 1 MB."""
    selected = _select_qualitative_indices(labels, masks)
    if not selected:
        return

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.5, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    vmin = float(np.percentile(anomaly_maps, 1))
    vmax = float(np.percentile(anomaly_maps, 99.8))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    size_tags = ["Smallest defect", "Median defect", "Large defect"]
    for row_idx, sample_idx in enumerate(selected):
        img = np.transpose(images[sample_idx], (1, 2, 0))
        img = np.clip(img, 0.0, 1.0)
        mask = masks[sample_idx]
        amap = anomaly_maps[sample_idx]
        score = scores[sample_idx]
        d_type = defect_types[sample_idx]
        tag = size_tags[row_idx] if row_idx < len(size_tags) else f"Sample {row_idx}"

        axes[row_idx, 0].imshow(img)
        axes[row_idx, 0].set_title(f"{tag}: {d_type}", fontsize=9, fontweight="bold")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(mask, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title("Ground-Truth Mask", fontsize=9)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(img)
        im = axes[row_idx, 2].imshow(
            amap, cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax
        )
        axes[row_idx, 2].set_title(f"Overlay (score={score:.2f})", fontsize=9)
        axes[row_idx, 2].axis("off")
        fig.colorbar(im, ax=axes[row_idx, 2], fraction=0.046, pad=0.03)

    fig.suptitle(
        f"PatchCore Qualitative Results — {category}",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def evaluate_category(
    category: str,
    cfg: Dict,
    results_dir: Path,
    figures_dir: Path,
    maps_dir: Path,
) -> Dict[str, object]:
    """Fit PatchCore, evaluate on test split, and save maps/figures for one category."""
    seed = int(cfg["seed"])
    set_seed(seed)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    resize_size = int(data_cfg["image_size"])
    cfg_crop = data_cfg.get("crop_size", 224)
    crop_size: Optional[int] = (
        min(int(cfg_crop), resize_size) if cfg_crop is not None else None
    )

    fingerprint = run_fingerprint(
        cfg,
        variant_name="A_baseline",
        variant_cfg={
            "use_clahe": False,
            "use_unsharp": False,
            "resize_size": resize_size,
            "crop_size": crop_size,
        },
        category=category,
        seed=seed,
        data_dir=cfg["paths"]["data_dir"],
        project_root=PROJECT_ROOT,
    )

    loaders = build_dataloaders(category, config=cfg, shuffle_train=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    preprocess = DefaultPatchCorePreprocess(
        resize_size=resize_size, crop_size=crop_size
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
        seed=seed,
        preprocess=preprocess,
        device=device,
    )

    t0 = time.perf_counter()
    model.fit(loaders["train"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_time = time.perf_counter() - t0

    # Collect ground truth and aligned images while predicting test set.
    all_images: List[torch.Tensor] = []
    all_masks: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_defect_types: List[str] = []

    for images, masks, labels, defect_types in loaders["test"]:
        if crop_size is not None:
            images_aligned = center_crop_tensor(images, crop_size)
            masks_aligned = center_crop_tensor(masks, crop_size)
        else:
            images_aligned = images
            masks_aligned = masks
        all_images.append(images_aligned)
        all_masks.append(masks_aligned.squeeze(1))
        all_labels.append(labels)
        all_defect_types.extend(list(defect_types))

    images_np = torch.cat(all_images, dim=0).numpy().astype(np.float32)
    masks_np = (torch.cat(all_masks, dim=0).numpy() > 0.5).astype(np.uint8)
    labels_np = torch.cat(all_labels, dim=0).numpy().astype(np.int64)

    t1 = time.perf_counter()
    scores, anomaly_maps = model.predict(loaders["test"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_time = time.perf_counter() - t1
    infer_ms_per_img = (infer_time / max(1, len(labels_np))) * 1000.0

    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    metrics = compute_all_metrics(
        labels=labels_np,
        scores=scores,
        masks=masks_np,
        anomaly_maps=anomaly_maps,
        fpr_limit=float(eval_cfg["fpr_limit"]),
    )

    # Save compressed anomaly maps and scores for future error analysis.
    maps_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        maps_dir / f"{category}.npz",
        scores=scores.astype(np.float32),
        anomaly_maps=anomaly_maps.astype(np.float32),
        labels=labels_np,
        masks=masks_np,
        defect_types=np.asarray(all_defect_types),
    )

    # Save qualitative figure with 3 defective examples.
    save_qualitative_figure(
        category=category,
        images=images_np,
        masks=masks_np,
        anomaly_maps=anomaly_maps,
        scores=scores,
        labels=labels_np,
        defect_types=all_defect_types,
        out_path=figures_dir / f"{category}_qualitative.png",
    )

    # Clean up GPU memory before the next category.
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "category": category,
        "type": get_category_type(category),
        "image_auroc": float(metrics["image_auroc"]),
        "pixel_auroc": float(metrics["pixel_auroc"]),
        "pro": float(metrics["pro"]),
        "fit_time_s": float(fit_time),
        "infer_ms_per_img": float(infer_ms_per_img),
        "peak_gpu_mb": float(peak_gpu_mb),
        "fingerprint": fingerprint,
    }


def _build_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Append mean rows for object, texture, and all evaluated categories."""
    metric_cols = [
        "image_auroc",
        "pixel_auroc",
        "pro",
        "fit_time_s",
        "infer_ms_per_img",
        "peak_gpu_mb",
    ]
    summary_rows = []
    for cat_type, label in [("object", "mean_object"), ("texture", "mean_texture")]:
        sub = df[df["type"] == cat_type]
        if not sub.empty:
            row = {"category": label, "type": cat_type, "fingerprint": ""}
            for col in metric_cols:
                row[col] = float(sub[col].mean())
            row["peak_gpu_mb"] = float(sub["peak_gpu_mb"].max())
            summary_rows.append(row)

    all_row = {"category": "mean_all", "type": "all", "fingerprint": ""}
    for col in metric_cols:
        all_row[col] = float(df[col].mean())
    all_row["peak_gpu_mb"] = float(df["peak_gpu_mb"].max())
    summary_rows.append(all_row)

    return pd.concat([df, pd.DataFrame(summary_rows)], ignore_index=True)


def main() -> None:
    """Entry point for running PatchCore baseline across requested categories."""
    args = parse_args()
    cfg = load_config(args.config)

    if args.coreset_ratio is not None:
        cfg["model"]["coreset_ratio"] = float(args.coreset_ratio)
    if args.image_size is not None:
        cfg["data"]["image_size"] = int(args.image_size)
    if args.chunk_size is not None:
        cfg["model"]["chunk_size"] = int(args.chunk_size)
    validate_config(cfg)

    results_dir = Path(args.out_dir or cfg["paths"]["results_dir"])
    if not results_dir.is_absolute():
        results_dir = (PROJECT_ROOT / results_dir).resolve()
    figures_dir = Path(cfg["paths"]["baseline_figures_dir"])
    maps_dir = Path(cfg["paths"]["baseline_maps_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    categories = validate_dataset(
        cfg["paths"]["data_dir"],
        categories=args.categories,
        require_all=args.categories is None,
    )

    total_t0 = time.perf_counter()
    rows = []
    for idx, cat in enumerate(categories, start=1):
        row = evaluate_category(cat, cfg, results_dir, figures_dir, maps_dir)
        rows.append(row)
        print(
            f"[{idx:2d}/{len(categories)}] {cat:11s} | "
            f"ImgAUROC={row['image_auroc']:.4f} | "
            f"PixAUROC={row['pixel_auroc']:.4f} | "
            f"PRO={row['pro']:.4f} | "
            f"fit={row['fit_time_s']:.2f}s | "
            f"infer={row['infer_ms_per_img']:.2f}ms/img | "
            f"peakGPU={row['peak_gpu_mb']:.1f}MB",
            flush=True,
        )

    total_time = time.perf_counter() - total_t0
    csv_path = results_dir / "baseline_patchcore.csv"
    summary_categories = {"mean_object", "mean_texture", "mean_all"}
    existing = [r for r in read_csv_rows(csv_path)
                if r.get("category") not in summary_categories]
    merged = merge_result_rows(existing, rows, ["category"])
    merged_df = pd.DataFrame(merged)
    for col in ("image_auroc", "pixel_auroc", "pro", "fit_time_s",
                "infer_ms_per_img", "peak_gpu_mb"):
        merged_df[col] = pd.to_numeric(merged_df[col])
    df = _build_summary_rows(merged_df)
    write_csv_atomic(csv_path, df.to_dict("records"))

    print("\n=== PatchCore Baseline Results ===")
    print(df.to_string(index=False))
    print(f"\nTotal runtime: {total_time:.2f}s | Saved CSV to: {csv_path}")


if __name__ == "__main__":
    main()
