"""Analyze 4-variant ablation results and generate summary CSVs and paper figures."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import MVTEC_CATEGORIES, MVTecDataset
from src.preprocessing.enhancement import build_enhancer_from_config
from src.utils.config import load_config
from src.utils.results import write_csv_atomic

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.facecolor": "white",
    }
)

VARIANTS = ["A_baseline", "B_enhance", "C_highres", "D_proposed"]
VARIANT_LABELS = {
    "A_baseline": "A (Baseline 224)",
    "B_enhance": "B (Enhance 224)",
    "C_highres": "C (HighRes 336)",
    "D_proposed": "D (Proposed 336)",
}


def build_ablation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean metrics for all, object, texture per variant plus delta vs A."""
    subsets = [
        ("all", df),
        ("object", df[df["type"] == "object"]),
        ("texture", df[df["type"] == "texture"]),
    ]

    # Collect A_baseline means for delta calculation.
    base_means: Dict[str, Dict[str, float]] = {}
    for scope_name, sub in subsets:
        a_sub = sub[sub["variant"] == "A_baseline"]
        base_means[scope_name] = {
            "image_auroc": float(a_sub["image_auroc"].mean()),
            "pixel_auroc": float(a_sub["pixel_auroc"].mean()),
            "pro": float(a_sub["pro"].mean()),
        }

    rows = []
    for scope_name, sub in subsets:
        for variant in VARIANTS:
            v_sub = sub[sub["variant"] == variant]
            if v_sub.empty:
                continue
            img_m = float(v_sub["image_auroc"].mean())
            pix_m = float(v_sub["pixel_auroc"].mean())
            pro_m = float(v_sub["pro"].mean())
            rows.append(
                {
                    "scope": scope_name,
                    "variant": variant,
                    "image_auroc": img_m,
                    "delta_image_auroc": img_m - base_means[scope_name]["image_auroc"],
                    "pixel_auroc": pix_m,
                    "delta_pixel_auroc": pix_m - base_means[scope_name]["pixel_auroc"],
                    "pro": pro_m,
                    "delta_pro": pro_m - base_means[scope_name]["pro"],
                    "mean_fit_time_s": float(v_sub["fit_time_s"].mean()),
                    "mean_infer_ms_per_img": float(v_sub["infer_ms_per_img"].mean()),
                    "max_peak_gpu_mb": float(v_sub["peak_gpu_mb"].max()),
                }
            )
    return pd.DataFrame(rows)


def build_per_category_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-category deltas versus A_baseline for variants B, C, and D."""
    base_df = df[df["variant"] == "A_baseline"].set_index("category")
    rows = []
    for variant in ["B_enhance", "C_highres", "D_proposed"]:
        v_df = df[df["variant"] == variant].set_index("category")
        for cat in MVTEC_CATEGORIES:
            if cat not in v_df.index or cat not in base_df.index:
                continue
            b_row = base_df.loc[cat]
            v_row = v_df.loc[cat]
            rows.append(
                {
                    "category": cat,
                    "type": str(v_row["type"]),
                    "variant": variant,
                    "image_auroc": float(v_row["image_auroc"]),
                    "delta_image_auroc": float(v_row["image_auroc"] - b_row["image_auroc"]),
                    "pixel_auroc": float(v_row["pixel_auroc"]),
                    "delta_pixel_auroc": float(v_row["pixel_auroc"] - b_row["pixel_auroc"]),
                    "pro": float(v_row["pro"]),
                    "delta_pro": float(v_row["pro"] - b_row["pro"]),
                }
            )
    return pd.DataFrame(rows)


def plot_grouped_a_vs_d(df: pd.DataFrame, metric: str, ylabel: str, title: str, out_path: Path) -> None:
    """Save a grouped bar chart comparing A_baseline vs D_proposed per category."""
    a_df = df[df["variant"] == "A_baseline"].set_index("category").loc[list(MVTEC_CATEGORIES)]
    d_df = df[df["variant"] == "D_proposed"].set_index("category").loc[list(MVTEC_CATEGORIES)]

    x = np.arange(len(MVTEC_CATEGORIES))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.bar(x - width / 2, a_df[metric].values, width, label="A_baseline (224, no enhance)", color="#4a5568")
    ax.bar(x + width / 2, d_df[metric].values, width, label="D_proposed (336, CLAHE+unsharp)", color="#2b6cb0")

    min_val = min(float(a_df[metric].min()), float(d_df[metric].min()))
    ax.set_ylim(max(0.0, min_val - 0.05), 1.01)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(MVTEC_CATEGORIES, rotation=35, ha="right")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_delta_heatmap(delta_df: pd.DataFrame, out_path: Path) -> None:
    """Plot a 3-panel heatmap of metric deltas (B, C, D minus A) across categories."""
    metrics = [
        ("delta_image_auroc", "Image AUROC Δ vs A"),
        ("delta_pixel_auroc", "Pixel AUROC Δ vs A"),
        ("delta_pro", "PRO Δ vs A"),
    ]
    variants = ["B_enhance", "C_highres", "D_proposed"]
    short_cols = ["B\n(Enh 224)", "C\n(HR 336)", "D\n(Prop 336)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.8), sharey=True)
    for ax, (col, title) in zip(axes, metrics):
        piv = (
            delta_df.pivot(index="category", columns="variant", values=col)
            .loc[list(MVTEC_CATEGORIES), variants]
        )
        mat = piv.values
        vmax = max(0.02, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(short_cols)
        ax.set_title(title, fontweight="bold", pad=8)

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_color = "white" if abs(val) > 0.65 * vmax else "black"
                ax.text(
                    c,
                    r,
                    f"{val:+.4f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color=txt_color,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    axes[0].set_yticks(range(len(MVTEC_CATEGORIES)))
    axes[0].set_yticklabels(MVTEC_CATEGORIES)
    fig.suptitle(
        "Per-Category Metric Deltas Relative to Baseline (A_baseline)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_comparison(
    cfg: dict,
    delta_df: pd.DataFrame,
    results_dir: Path,
    out_path: Path,
) -> None:
    """Compare A_baseline vs D_proposed on 6 test images (successes and failures)."""
    # Include tile, wood, grid, screw, pill, plus one failure/contrast case (capsule/cable).
    # Pick representative images dynamically from saved .npz maps:
    # - tile, wood, screw, grid: where D improves or shows distinct behavior
    # - pill, capsule: include lower-score / failure or degradation examples
    target_cats = ["tile", "wood", "grid", "screw", "pill", "capsule"]

    d_deltas = delta_df[delta_df["variant"] == "D_proposed"].set_index("category")

    fig, axes = plt.subplots(len(target_cats), 4, figsize=(11.5, 2.75 * len(target_cats)))
    data_dir = Path(cfg["paths"]["data_dir"])

    for row_idx, cat in enumerate(target_cats):
        npz_a = np.load(results_dir / "A_baseline_maps" / f"{cat}.npz")
        npz_d = np.load(results_dir / "D_proposed_maps" / f"{cat}.npz")

        labels = npz_a["labels"]
        masks_a = npz_a["masks"]
        masks_d = npz_d["masks"]
        maps_a = npz_a["anomaly_maps"]
        maps_d = npz_d["anomaly_maps"]
        scores_a = npz_a["scores"]
        scores_d = npz_d["scores"]
        defect_types = npz_a["defect_types"]

        def_indices = np.where(labels == 1)[0]
        # Compute per-image mean anomaly inside GT mask vs outside GT mask (contrast ratio)
        # to pick a clear improvement for improved categories and a failure/weak case for degraded ones.
        pro_delta = float(d_deltas.loc[cat, "delta_pro"])
        img_delta = float(d_deltas.loc[cat, "delta_image_auroc"])

        areas = masks_a[def_indices].reshape(len(def_indices), -1).sum(axis=1)
        if cat in {"pill", "capsule"}:
            # Highlight a challenging / failure-prone small or subtle defect.
            small_candidates = def_indices[np.argsort(areas)[: max(1, len(areas) // 3)]]
            # Pick the one with lowest D score among small defects (hardest detection case).
            chosen = int(small_candidates[np.argmin(scores_d[small_candidates])])
            case_note = "Challenging / failure" if (pro_delta < 0 or img_delta < 0) else "Hard small case"
        else:
            # Pick a small-to-median defect where resolution/enhancement effect is visible.
            chosen = int(def_indices[np.argsort(areas)[len(areas) // 4]])
            case_note = "Improved PRO" if pro_delta >= 0 else "Mixed / regression"

        # Load raw image at 224 crop (for A_baseline) and 336 crop (for D_proposed).
        ds = MVTecDataset(data_dir, cat, split="test", image_size=256, load_mask=False)
        img_path = ds.samples[chosen][0]
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            arr_256 = np.asarray(im_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            arr_384 = np.asarray(im_rgb.resize((384, 384), Image.BILINEAR), dtype=np.float32) / 255.0
        arr_crop_224 = arr_256[16:240, 16:240]
        arr_crop_336 = arr_384[24:360, 24:360]

        vmin_a, vmax_a = float(np.percentile(maps_a, 1)), float(np.percentile(maps_a, 99.7))
        vmin_d, vmax_d = float(np.percentile(maps_d, 1)), float(np.percentile(maps_d, 99.7))

        axes[row_idx, 0].imshow(arr_crop_224)
        axes[row_idx, 0].set_title(
            f"{cat} ({defect_types[chosen]})\n[{case_note}]", fontsize=8.5, fontweight="bold"
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(masks_d[chosen], cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 1].set_title("GT Mask (336 crop)", fontsize=8.5)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(arr_crop_224)
        axes[row_idx, 2].imshow(
            maps_a[chosen], cmap="jet", alpha=0.5, vmin=vmin_a, vmax=max(vmax_a, vmin_a + 1e-6)
        )
        axes[row_idx, 2].set_title(f"A_baseline (s={scores_a[chosen]:.2f})", fontsize=8.5)
        axes[row_idx, 2].axis("off")

        axes[row_idx, 3].imshow(arr_crop_336)
        axes[row_idx, 3].imshow(
            maps_d[chosen], cmap="jet", alpha=0.5, vmin=vmin_d, vmax=max(vmax_d, vmin_d + 1e-6)
        )
        axes[row_idx, 3].set_title(
            f"D_proposed (s={scores_d[chosen]:.2f}, ΔPRO={pro_delta:+.3f})", fontsize=8.5
        )
        axes[row_idx, 3].axis("off")

    fig.suptitle(
        "Qualitative Comparison: A_baseline vs. D_proposed (Successes & Failure Cases)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=85, bbox_inches="tight")
    plt.close(fig)


def plot_enhancement_before_after(cfg: dict, out_path: Path) -> None:
    """Show before/after effect of CLAHE + unsharp masking on 2 example images."""
    data_dir = Path(cfg["paths"]["data_dir"])
    enh_cfg = dict(cfg.get("preprocessing", {}))
    enh_cfg["use_clahe"] = True
    enh_cfg["use_unsharp"] = True
    enhancer = build_enhancer_from_config(enh_cfg)

    examples = [
        ("wood", "liquid"),
        ("tile", "rough"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    for r, (cat, defect_hint) in enumerate(examples):
        ds = MVTecDataset(data_dir, cat, split="test", image_size=256, load_mask=False)
        idx = next(
            (i for i, s in enumerate(ds.samples) if s[3] == defect_hint),
            next(i for i, s in enumerate(ds.samples) if s[2] == 1),
        )
        img_path, _, _, d_type = ds.samples[idx]
        with Image.open(img_path) as im:
            orig = im.convert("RGB")
        enh = enhancer(orig)

        orig_np = np.asarray(orig.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
        enh_np = np.asarray(enh.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
        diff_np = np.abs(enh_np - orig_np)
        diff_gray = diff_np.mean(axis=2)

        axes[r, 0].imshow(orig_np)
        axes[r, 0].set_title(f"{cat} ({d_type}) — Original", fontsize=9.5, fontweight="bold")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(enh_np)
        axes[r, 1].set_title("Enhanced (CLAHE + Unsharp)", fontsize=9.5)
        axes[r, 1].axis("off")

        im_d = axes[r, 2].imshow(diff_gray, cmap="magma", vmin=0.0, vmax=max(0.15, float(np.percentile(diff_gray, 99.5))))
        axes[r, 2].set_title("Absolute Pixel Difference", fontsize=9.5)
        axes[r, 2].axis("off")
        fig.colorbar(im_d, ax=axes[r, 2], fraction=0.046, pad=0.03)

    fig.suptitle(
        "Effect of Deterministic DIP Enhancement (LAB CLAHE + Mild Unsharp Masking)",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=95, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate ablation summary CSVs and all ablation figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    figures_dir = Path(cfg["paths"]["ablation_figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    ablation_csv = results_dir / "ablation_all.csv"
    df = pd.read_csv(ablation_csv)

    summary_df = build_ablation_summary(df)
    summary_path = results_dir / "ablation_summary.csv"
    write_csv_atomic(summary_path, summary_df.to_dict("records"))

    delta_df = build_per_category_delta(df)
    delta_path = results_dir / "per_category_delta.csv"
    write_csv_atomic(delta_path, delta_df.to_dict("records"))

    plot_grouped_a_vs_d(
        df,
        metric="pro",
        ylabel="PRO Score (FPR <= 0.3)",
        title="PRO Score per Category: Baseline (A) vs. Proposed (D)",
        out_path=figures_dir / "pro_a_vs_d.png",
    )
    plot_grouped_a_vs_d(
        df,
        metric="pixel_auroc",
        ylabel="Pixel AUROC",
        title="Pixel AUROC per Category: Baseline (A) vs. Proposed (D)",
        out_path=figures_dir / "pixel_auroc_a_vs_d.png",
    )
    plot_delta_heatmap(delta_df, figures_dir / "delta_heatmap.png")
    plot_qualitative_comparison(cfg, delta_df, results_dir, figures_dir / "qualitative_a_vs_d.png")
    plot_enhancement_before_after(cfg, figures_dir / "enhancement_before_after.png")

    print("=== Ablation Summary ===")
    print(summary_df.to_string(index=False))

    print("\n=== Per-Category Deltas for D_proposed vs A_baseline ===")
    d_only = delta_df[delta_df["variant"] == "D_proposed"].sort_values("delta_pro", ascending=False)
    print(d_only[["category", "type", "delta_image_auroc", "delta_pixel_auroc", "delta_pro"]].to_string(index=False))

    print("\n=== Generated Figure Sizes ===")
    for p in sorted(figures_dir.glob("*.png")):
        print(f"{p.name:32s}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
