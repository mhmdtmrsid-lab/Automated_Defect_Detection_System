"""Run the 4-variant ablation study (enhancement + resolution) on MVTec AD."""

import argparse
import copy
import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import build_dataloaders, get_category_type, list_categories
from src.evaluation.metrics import compute_all_metrics
from src.models.patchcore import (
    DefaultPatchCorePreprocess,
    PatchCore,
    center_crop_tensor,
)
from src.preprocessing.enhancement import build_enhancer_from_config
from src.utils.config import load_config
from src.utils.seed import set_seed

VARIANT_ORDER = ["A_baseline", "B_enhance", "C_highres", "D_proposed"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run PatchCore ablation experiments across variants and categories."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=VARIANT_ORDER,
        help="Experiment variants to run (default: all four).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to evaluate (default: all 15 categories).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output results directory (default: from configs/config.yaml).",
    )
    parser.add_argument(
        "--no-reuse-baseline",
        action="store_true",
        help="Force recomputing A_baseline even if baseline_patchcore.csv exists.",
    )
    return parser.parse_args()


def _build_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Append mean_object, mean_texture, and mean_all rows to a per-variant table."""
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
            row = {"category": label, "type": cat_type}
            for col in metric_cols:
                decimals = 4 if col in {"image_auroc", "pixel_auroc", "pro"} else 2
                row[col] = round(float(sub[col].mean()), decimals)
            row["peak_gpu_mb"] = round(float(sub["peak_gpu_mb"].max()), 1)
            summary_rows.append(row)

    all_row = {"category": "mean_all", "type": "all"}
    for col in metric_cols:
        decimals = 4 if col in {"image_auroc", "pixel_auroc", "pro"} else 2
        all_row[col] = round(float(df[col].mean()), decimals)
    all_row["peak_gpu_mb"] = round(float(df["peak_gpu_mb"].max()), 1)
    summary_rows.append(all_row)

    return pd.concat([df, pd.DataFrame(summary_rows)], ignore_index=True)


def _try_reuse_baseline(
    category: str,
    baseline_csv: Path,
    baseline_maps_dir: Path,
    variant_maps_dir: Path,
) -> Optional[Dict[str, object]]:
    """Reuse existing A_baseline metrics and .npz maps when available."""
    if not baseline_csv.is_file():
        return None
    src_npz = baseline_maps_dir / f"{category}.npz"
    if not src_npz.is_file():
        return None

    df = pd.read_csv(baseline_csv)
    match = df[df["category"] == category]
    if match.empty:
        return None

    variant_maps_dir.mkdir(parents=True, exist_ok=True)
    dst_npz = variant_maps_dir / f"{category}.npz"
    if src_npz.resolve() != dst_npz.resolve():
        shutil.copy2(src_npz, dst_npz)

    rec = match.iloc[0].to_dict()
    return {
        "variant": "A_baseline",
        "category": category,
        "type": str(rec["type"]),
        "image_auroc": round(float(rec["image_auroc"]), 4),
        "pixel_auroc": round(float(rec["pixel_auroc"]), 4),
        "pro": round(float(rec["pro"]), 4),
        "fit_time_s": round(float(rec["fit_time_s"]), 2),
        "infer_ms_per_img": round(float(rec["infer_ms_per_img"]), 2),
        "peak_gpu_mb": round(float(rec["peak_gpu_mb"]), 1),
    }


def _evaluate_once(
    variant_name: str,
    variant_cfg: Dict,
    category: str,
    base_cfg: Dict,
    maps_dir: Path,
    chunk_size: int,
) -> Dict[str, object]:
    """Run one (variant, category) evaluation with a specific NN chunk size."""
    cfg = copy.deepcopy(base_cfg)
    seed = int(cfg["seed"])
    set_seed(seed)

    resize_size = int(variant_cfg["resize_size"])
    crop_size = (
        int(variant_cfg["crop_size"])
        if variant_cfg.get("crop_size") is not None
        else None
    )
    cfg["data"]["image_size"] = resize_size
    cfg["data"]["crop_size"] = crop_size

    # Combine global enhancement parameters with variant on/off switches.
    enh_params = dict(cfg.get("preprocessing", {}))
    enh_params["use_clahe"] = bool(variant_cfg.get("use_clahe", False))
    enh_params["use_unsharp"] = bool(variant_cfg.get("use_unsharp", False))
    enhancer = build_enhancer_from_config(enh_params)

    transform_steps = []
    if enh_params["use_clahe"] or enh_params["use_unsharp"]:
        transform_steps.append(enhancer)
    transform_steps.extend(
        [
            T.Resize((resize_size, resize_size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
        ]
    )
    pil_transform = T.Compose(transform_steps)

    loaders = build_dataloaders(
        category,
        config=cfg,
        train_transform=pil_transform,
        test_transform=pil_transform,
        shuffle_train=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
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
        chunk_size=chunk_size,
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

    all_masks: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_defect_types: List[str] = []
    for _images, masks, labels, defect_types in loaders["test"]:
        masks_aligned = (
            center_crop_tensor(masks, crop_size) if crop_size is not None else masks
        )
        all_masks.append(masks_aligned.squeeze(1))
        all_labels.append(labels)
        all_defect_types.extend(list(defect_types))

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

    maps_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        maps_dir / f"{category}.npz",
        scores=scores.astype(np.float32),
        anomaly_maps=anomaly_maps.astype(np.float32),
        labels=labels_np,
        masks=masks_np,
        defect_types=np.asarray(all_defect_types),
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "category": category,
        "type": get_category_type(category),
        "image_auroc": round(metrics["image_auroc"], 4),
        "pixel_auroc": round(metrics["pixel_auroc"], 4),
        "pro": round(metrics["pro"], 4),
        "fit_time_s": round(fit_time, 2),
        "infer_ms_per_img": round(infer_ms_per_img, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 1),
    }


def evaluate_with_oom_fallback(
    variant_name: str,
    variant_cfg: Dict,
    category: str,
    base_cfg: Dict,
    maps_dir: Path,
) -> Dict[str, object]:
    """Run evaluation, halving nearest-neighbor chunk_size on CUDA OOM."""
    chunk_size = int(base_cfg["model"]["chunk_size"])
    while chunk_size >= 128:
        try:
            return _evaluate_once(
                variant_name=variant_name,
                variant_cfg=variant_cfg,
                category=category,
                base_cfg=base_cfg,
                maps_dir=maps_dir,
                chunk_size=chunk_size,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            next_chunk = chunk_size // 2
            print(
                f"[WARN] CUDA OOM for {variant_name}/{category} at chunk_size={chunk_size}; "
                f"retrying with chunk_size={next_chunk}",
                flush=True,
            )
            chunk_size = next_chunk

    raise RuntimeError(
        f"CUDA OOM persisted for {variant_name}/{category} even at chunk_size=128."
    )


def main() -> None:
    """Run requested ablation variants across requested categories."""
    args = parse_args()
    cfg = load_config("configs/config.yaml")
    experiments_cfg = cfg["experiments"]

    for v in args.variants:
        if v not in experiments_cfg:
            raise ValueError(
                f"Unknown variant {v!r}. Available: {list(experiments_cfg.keys())}"
            )

    available_cats = list_categories(cfg["paths"]["data_dir"])
    categories = args.categories if args.categories is not None else available_cats
    for c in categories:
        if c not in available_cats:
            raise ValueError(f"Unknown category {c!r}. Available: {available_cats}")

    out_dir = Path(args.out_dir or cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    default_results_dir = Path(cfg["paths"]["results_dir"])
    baseline_csv = default_results_dir / "baseline_patchcore.csv"
    baseline_maps_dir = Path(cfg["paths"]["baseline_maps_dir"])

    all_rows: List[Dict[str, object]] = []
    total_t0 = time.perf_counter()

    for variant_name in args.variants:
        variant_cfg = experiments_cfg[variant_name]
        maps_dir = out_dir / f"{variant_name}_maps"
        variant_rows: List[Dict[str, object]] = []

        print(f"\n=== Running Variant: {variant_name} ({variant_cfg}) ===", flush=True)
        for idx, cat in enumerate(categories, start=1):
            reused = None
            if variant_name == "A_baseline" and not args.no_reuse_baseline:
                reused = _try_reuse_baseline(
                    category=cat,
                    baseline_csv=baseline_csv,
                    baseline_maps_dir=baseline_maps_dir,
                    variant_maps_dir=maps_dir,
                )

            if reused is not None:
                row = reused
                tag = "(reused)"
            else:
                row = evaluate_with_oom_fallback(
                    variant_name=variant_name,
                    variant_cfg=variant_cfg,
                    category=cat,
                    base_cfg=cfg,
                    maps_dir=maps_dir,
                )
                tag = ""

            variant_rows.append(row)
            all_rows.append(row)
            print(
                f"[{variant_name}] [{idx:2d}/{len(categories)}] {cat:11s} | "
                f"ImgAUROC={row['image_auroc']:.4f} | "
                f"PixAUROC={row['pixel_auroc']:.4f} | "
                f"PRO={row['pro']:.4f} | "
                f"fit={row['fit_time_s']:.2f}s | "
                f"infer={row['infer_ms_per_img']:.2f}ms/img | "
                f"peakGPU={row['peak_gpu_mb']:.1f}MB {tag}",
                flush=True,
            )

        # Save per-variant CSV with summary rows.
        var_df = pd.DataFrame(variant_rows).drop(columns=["variant"])
        var_df_summary = _build_summary_rows(var_df)
        var_csv = out_dir / f"{variant_name}.csv"
        var_df_summary.to_csv(var_csv, index=False)
        print(f"Saved per-variant summary CSV: {var_csv}", flush=True)

    ablation_df = pd.DataFrame(all_rows)
    ablation_csv = out_dir / "ablation_all.csv"
    ablation_df.to_csv(ablation_csv, index=False)

    total_time = time.perf_counter() - total_t0
    print(f"\n=== Ablation Complete in {total_time:.2f}s ===")
    print(f"Saved long-format ablation table to: {ablation_csv}")


if __name__ == "__main__":
    main()
