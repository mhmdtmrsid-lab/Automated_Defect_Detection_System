"""Run single-seed or multi-seed ablation experiments on MVTec AD."""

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
        description="Run PatchCore ablation experiments across variants, categories, and seeds."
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
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds to evaluate (default: 42).",
    )
    parser.add_argument(
        "--save-maps-seed",
        type=int,
        default=42,
        help="Save compressed .npz anomaly maps only for this seed (default: 42).",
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
        help="Force recomputing seed-42 results even if already saved.",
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


def _try_reuse_seed42(
    variant_name: str,
    category: str,
    ablation_csv: Path,
    baseline_csv: Path,
    baseline_maps_dir: Path,
    variant_maps_dir: Path,
    require_maps: bool,
) -> Optional[Dict[str, object]]:
    """Reuse existing seed-42 results produced by the current code when available."""
    if ablation_csv.is_file():
        adf = pd.read_csv(ablation_csv)
        match = adf[(adf["variant"] == variant_name) & (adf["category"] == category)]
        maps_ok = (not require_maps) or (variant_maps_dir / f"{category}.npz").is_file()
        if not match.empty and maps_ok:
            rec = match.iloc[0].to_dict()
            return {
                "seed": 42,
                "variant": variant_name,
                "category": category,
                "type": str(rec["type"]),
                "image_auroc": round(float(rec["image_auroc"]), 4),
                "pixel_auroc": round(float(rec["pixel_auroc"]), 4),
                "pro": round(float(rec["pro"]), 4),
                "fit_time_s": round(float(rec["fit_time_s"]), 2),
                "infer_ms_per_img": round(float(rec["infer_ms_per_img"]), 2),
                "peak_gpu_mb": round(float(rec["peak_gpu_mb"]), 1),
            }

    if variant_name == "A_baseline" and baseline_csv.is_file():
        src_npz = baseline_maps_dir / f"{category}.npz"
        if require_maps and not src_npz.is_file():
            return None
        bdf = pd.read_csv(baseline_csv)
        match = bdf[bdf["category"] == category]
        if match.empty:
            return None
        if require_maps:
            variant_maps_dir.mkdir(parents=True, exist_ok=True)
            dst_npz = variant_maps_dir / f"{category}.npz"
            if src_npz.resolve() != dst_npz.resolve():
                shutil.copy2(src_npz, dst_npz)
        rec = match.iloc[0].to_dict()
        return {
            "seed": 42,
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

    return None


def _evaluate_once(
    variant_name: str,
    variant_cfg: Dict,
    category: str,
    base_cfg: Dict,
    maps_dir: Path,
    chunk_size: int,
    seed: int,
    save_maps: bool,
) -> Dict[str, object]:
    """Run one (seed, variant, category) evaluation with a specific NN chunk size."""
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = int(seed)
    set_seed(int(seed))

    resize_size = int(variant_cfg["resize_size"])
    crop_size = (
        int(variant_cfg["crop_size"])
        if variant_cfg.get("crop_size") is not None
        else None
    )
    cfg["data"]["image_size"] = resize_size
    cfg["data"]["crop_size"] = crop_size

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
        seed=int(seed),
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

    if save_maps:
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
        "seed": int(seed),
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
    seed: int,
    save_maps: bool,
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
                seed=seed,
                save_maps=save_maps,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            next_chunk = chunk_size // 2
            print(
                f"[WARN] CUDA OOM for seed={seed} {variant_name}/{category} at "
                f"chunk_size={chunk_size}; retrying with chunk_size={next_chunk}",
                flush=True,
            )
            chunk_size = next_chunk

    raise RuntimeError(
        f"CUDA OOM persisted for seed={seed} {variant_name}/{category} even at chunk_size=128."
    )


def main() -> None:
    """Run requested ablation variants across requested categories and seeds."""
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
    ablation_csv = out_dir / "ablation_all.csv"
    baseline_csv = default_results_dir / "baseline_patchcore.csv"
    baseline_maps_dir = Path(cfg["paths"]["baseline_maps_dir"])
    all_seeds_csv = out_dir / "ablation_all_seeds.csv"

    all_rows: List[Dict[str, object]] = []
    total_t0 = time.perf_counter()

    # Iterate variant -> seed so A completes all seeds before C, and C before D.
    for variant_name in args.variants:
        variant_cfg = experiments_cfg[variant_name]
        maps_dir = out_dir / f"{variant_name}_maps"

        for seed in args.seeds:
            save_maps = int(seed) == int(args.save_maps_seed)
            variant_seed_rows: List[Dict[str, object]] = []
            print(
                f"\n=== Running Variant: {variant_name} | Seed: {seed} "
                f"(save_maps={save_maps}) ===",
                flush=True,
            )

            for idx, cat in enumerate(categories, start=1):
                reused = None
                if int(seed) == 42 and not args.no_reuse_baseline:
                    reused = _try_reuse_seed42(
                        variant_name=variant_name,
                        category=cat,
                        ablation_csv=ablation_csv,
                        baseline_csv=baseline_csv,
                        baseline_maps_dir=baseline_maps_dir,
                        variant_maps_dir=maps_dir,
                        require_maps=save_maps,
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
                        seed=int(seed),
                        save_maps=save_maps,
                    )
                    tag = ""

                variant_seed_rows.append(row)
                all_rows.append(row)
                print(
                    f"[seed={seed}] [{variant_name}] [{idx:2d}/{len(categories)}] {cat:11s} | "
                    f"ImgAUROC={row['image_auroc']:.4f} | "
                    f"PixAUROC={row['pixel_auroc']:.4f} | "
                    f"PRO={row['pro']:.4f} | "
                    f"fit={row['fit_time_s']:.2f}s | "
                    f"infer={row['infer_ms_per_img']:.2f}ms/img | "
                    f"peakGPU={row['peak_gpu_mb']:.1f}MB {tag}",
                    flush=True,
                )

            # Save incremental multi-seed progress after each (variant, seed) sweep.
            pd.DataFrame(all_rows).to_csv(all_seeds_csv, index=False)

            if len(args.seeds) == 1 and int(seed) == 42:
                var_df = pd.DataFrame(variant_seed_rows).drop(columns=["seed", "variant"])
                var_df_summary = _build_summary_rows(var_df)
                var_csv = out_dir / f"{variant_name}.csv"
                var_df_summary.to_csv(var_csv, index=False)

    if len(args.seeds) == 1 and int(args.seeds[0]) == 42:
        pd.DataFrame(all_rows).drop(columns=["seed"]).to_csv(ablation_csv, index=False)

    total_time = time.perf_counter() - total_t0
    print(f"\n=== Multi-Seed Experiments Complete in {total_time:.2f}s ===")
    print(f"Saved multi-seed long table to: {all_seeds_csv}")


if __name__ == "__main__":
    main()
