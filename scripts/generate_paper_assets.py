"""Generate multi-seed summaries, statistical tests, LaTeX tables, and paper figures."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import MVTEC_CATEGORIES, MVTecDataset
from src.utils.config import load_config
from src.utils.results import write_csv_atomic

# Okabe-Ito colorblind-friendly palette
PALETTE = {
    "A_baseline": "#56B4E9",  # Sky blue
    "C_highres": "#009E73",   # Bluish green
    "D_proposed": "#E69F00",  # Orange
}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
    }
)


def compute_multiseed_summary(df_seeds: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std across seeds of category-averaged metrics."""
    variants = ["A_baseline", "C_highres", "D_proposed"]
    scopes = [
        ("all", df_seeds),
        ("object", df_seeds[df_seeds["type"] == "object"]),
        ("texture", df_seeds[df_seeds["type"] == "texture"]),
    ]

    # Precompute seed-level scope averages for A_baseline to get paired deltas.
    rows = []
    for scope_name, sub in scopes:
        a_per_seed = (
            sub[sub["variant"] == "A_baseline"]
            .groupby("seed")[["image_auroc", "pixel_auroc", "pro"]]
            .mean()
        )
        for variant in variants:
            v_sub = sub[sub["variant"] == variant]
            per_seed = v_sub.groupby("seed")[
                ["image_auroc", "pixel_auroc", "pro", "fit_time_s", "infer_ms_per_img"]
            ].mean()
            d_per_seed = per_seed[["image_auroc", "pixel_auroc", "pro"]] - a_per_seed

            rows.append(
                {
                    "scope": scope_name,
                    "variant": variant,
                    "n_seeds": int(per_seed.shape[0]),
                    "image_auroc_mean": float(per_seed["image_auroc"].mean()),
                    "image_auroc_std": float(per_seed["image_auroc"].std(ddof=1)),
                    "delta_image_auroc_mean": float(d_per_seed["image_auroc"].mean()),
                    "pixel_auroc_mean": float(per_seed["pixel_auroc"].mean()),
                    "pixel_auroc_std": float(per_seed["pixel_auroc"].std(ddof=1)),
                    "delta_pixel_auroc_mean": float(d_per_seed["pixel_auroc"].mean()),
                    "pro_mean": float(per_seed["pro"].mean()),
                    "pro_std": float(per_seed["pro"].std(ddof=1)),
                    "delta_pro_mean": float(d_per_seed["pro"].mean()),
                    "fit_time_s_mean": float(per_seed["fit_time_s"].mean()),
                    "infer_ms_per_img_mean": float(per_seed["infer_ms_per_img"].mean()),
                    "max_peak_gpu_mb": float(v_sub["peak_gpu_mb"].max()),
                }
            )
    return pd.DataFrame(rows)


def compute_per_category_multiseed(df_seeds: pd.DataFrame) -> pd.DataFrame:
    """Compute per-category mean and std across seeds for A, C, and D."""
    variants = ["A_baseline", "C_highres", "D_proposed"]
    rows = []
    for cat in MVTEC_CATEGORIES:
        for variant in variants:
            sub = df_seeds[(df_seeds["category"] == cat) & (df_seeds["variant"] == variant)]
            if sub.empty:
                continue
            rows.append(
                {
                    "category": cat,
                    "type": str(sub["type"].iloc[0]),
                    "variant": variant,
                    "image_auroc_mean": float(sub["image_auroc"].mean()),
                    "image_auroc_std": float(sub["image_auroc"].std(ddof=1)),
                    "pixel_auroc_mean": float(sub["pixel_auroc"].mean()),
                    "pixel_auroc_std": float(sub["pixel_auroc"].std(ddof=1)),
                    "pro_mean": float(sub["pro"].mean()),
                    "pro_std": float(sub["pro"].std(ddof=1)),
                    "fit_time_s_mean": float(sub["fit_time_s"].mean()),
                    "infer_ms_per_img_mean": float(sub["infer_ms_per_img"].mean()),
                    "max_peak_gpu_mb": float(sub["peak_gpu_mb"].max()),
                }
            )
    return pd.DataFrame(rows)


def run_statistical_tests(cat_ms: pd.DataFrame) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests across 15 categories for C vs A and D vs A."""
    a_df = cat_ms[cat_ms["variant"] == "A_baseline"].set_index("category").loc[list(MVTEC_CATEGORIES)]
    rows = []
    for variant in ["C_highres", "D_proposed"]:
        v_df = cat_ms[cat_ms["variant"] == variant].set_index("category").loc[list(MVTEC_CATEGORIES)]
        for metric in ["image_auroc", "pixel_auroc", "pro"]:
            diff = v_df[f"{metric}_mean"].values - a_df[f"{metric}_mean"].values
            n_imp = int(np.sum(diff > 1e-6))
            n_deg = int(np.sum(diff < -1e-6))
            n_tie = int(len(diff) - n_imp - n_deg)
            median_diff = float(np.median(diff))
            mean_diff = float(np.mean(diff))
            mean_seed_std = float(
                0.5 * (v_df[f"{metric}_std"].mean() + a_df[f"{metric}_std"].mean())
            )
            nonzero = diff[np.abs(diff) > 1e-9]
            if nonzero.size > 0:
                res = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
                stat, p_val = float(res.statistic), float(res.pvalue)
            else:
                stat, p_val = 0.0, 1.0

            rows.append(
                {
                    "comparison": f"{variant} vs A_baseline",
                    "metric": metric,
                    "n_categories": len(diff),
                    "n_improved": n_imp,
                    "n_degraded": n_deg,
                    "n_tied": n_tie,
                    "mean_diff": mean_diff,
                    "median_diff": median_diff,
                    "mean_seed_std": mean_seed_std,
                    "wilcoxon_stat": stat,
                    "p_value": p_val,
                }
            )
    return pd.DataFrame(rows)


def _fmt(mean_v: float, std_v: float, bold: bool = False) -> str:
    """Format `0.9887 $\\pm$ 0.0005` for LaTeX tables."""
    txt = f"{mean_v:.4f}$\\pm${std_v:.4f}"
    return f"\\textbf{{{txt}}}" if bold else txt


def generate_latex_tables(
    ms_summary: pd.DataFrame,
    cat_ms: pd.DataFrame,
    ablation_single: pd.DataFrame,
    tables_dir: Path,
) -> None:
    """Write IEEE booktabs LaTeX tables and README to docs/paper_tables/."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. table_main_results.tex
    b_rows = {}
    for scope_name, sub in [
        ("all", ablation_single[ablation_single["variant"] == "B_enhance"]),
        ("object", ablation_single[(ablation_single["variant"] == "B_enhance") & (ablation_single["type"] == "object")]),
        ("texture", ablation_single[(ablation_single["variant"] == "B_enhance") & (ablation_single["type"] == "texture")]),
    ]:
        b_rows[scope_name] = {
            "image_auroc": float(sub["image_auroc"].mean()),
            "pixel_auroc": float(sub["pixel_auroc"].mean()),
            "pro": float(sub["pro"].mean()),
        }

    lines_main = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Ablation results on MVTec AD (15 categories). Variants A, C, and D report 3-seed mean $\\pm$ std (seeds 42, 43, 44); Variant B$^{\\dagger}$ reports single-seed (42) baseline check. Bold indicates best mean per scope.}",
        "\\label{tab:main_results}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{llccc ccc ccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{\\textbf{All Categories (15)}} & \\multicolumn{3}{c}{\\textbf{Objects (10)}} & \\multicolumn{3}{c}{\\textbf{Textures (5)}} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8} \\cmidrule(lr){9-11}",
        "\\textbf{Variant} & \\textbf{Config} & Img AUC & Pix AUC & PRO & Img AUC & Pix AUC & PRO & Img AUC & Pix AUC & PRO \\\\",
        "\\midrule",
    ]

    variant_labels = [
        ("A_baseline", "A (Baseline)", "224, raw"),
        ("B_enhance", "B (Enhance)$^{\\dagger}$", "224, CLAHE+USM"),
        ("C_highres", "C (HighRes)", "336, raw"),
        ("D_proposed", "D (Proposed)", "336, CLAHE+USM"),
    ]

    # Determine best mean per (scope, metric) across all 4 variants
    best_vals: Dict[Tuple[str, str], float] = {}
    for sc in ["all", "object", "texture"]:
        for m in ["image_auroc", "pixel_auroc", "pro"]:
            vals = [
                float(ms_summary.loc[(ms_summary["scope"] == sc) & (ms_summary["variant"] == v), f"{m}_mean"].iloc[0])
                for v in ["A_baseline", "C_highres", "D_proposed"]
            ] + [b_rows[sc][m]]
            best_vals[(sc, m)] = max(vals)

    for v_key, v_disp, cfg_desc in variant_labels:
        cells = [v_disp, cfg_desc]
        for sc in ["all", "object", "texture"]:
            for m in ["image_auroc", "pixel_auroc", "pro"]:
                if v_key == "B_enhance":
                    val = b_rows[sc][m]
                    s = f"{val:.4f}"
                    if abs(val - best_vals[(sc, m)]) < 1e-6:
                        s = f"\\textbf{{{s}}}"
                    cells.append(s)
                else:
                    row = ms_summary[(ms_summary["scope"] == sc) & (ms_summary["variant"] == v_key)].iloc[0]
                    mv, sv = float(row[f"{m}_mean"]), float(row[f"{m}_std"])
                    cells.append(_fmt(mv, sv, bold=abs(mv - best_vals[(sc, m)]) < 1e-6))
        lines_main.append(" & ".join(cells) + " \\\\")

    lines_main.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )
    (tables_dir / "table_main_results.tex").write_text("\n".join(lines_main) + "\n", encoding="utf-8")

    # 2. table_per_category.tex (A vs C vs D: Pixel AUROC & PRO, 3-seed mean ± std)
    lines_cat = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-category Pixel AUROC and PRO (3-seed mean $\\pm$ std) on MVTec AD comparing Baseline (A), HighRes (C), and Proposed (D).}",
        "\\label{tab:per_category}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{ll ccc ccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{\\textbf{Pixel AUROC}} & \\multicolumn{3}{c}{\\textbf{PRO (FPR $\\leq$ 0.30)}} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "\\textbf{Category} & \\textbf{Type} & A (224) & C (336) & D (336+Enh) & A (224) & C (336) & D (336+Enh) \\\\",
        "\\midrule",
    ]

    for cat in MVTEC_CATEGORIES:
        cat_disp = cat.replace("_", "\\_")
        cat_type = str(cat_ms.loc[cat_ms["category"] == cat, "type"].iloc[0])
        sub = cat_ms[cat_ms["category"] == cat].set_index("variant")

        pix_best = max(float(sub.loc[v, "pixel_auroc_mean"]) for v in ["A_baseline", "C_highres", "D_proposed"])
        pro_best = max(float(sub.loc[v, "pro_mean"]) for v in ["A_baseline", "C_highres", "D_proposed"])

        pix_cells = [
            _fmt(
                float(sub.loc[v, "pixel_auroc_mean"]),
                float(sub.loc[v, "pixel_auroc_std"]),
                bold=abs(float(sub.loc[v, "pixel_auroc_mean"]) - pix_best) < 1e-6,
            )
            for v in ["A_baseline", "C_highres", "D_proposed"]
        ]
        pro_cells = [
            _fmt(
                float(sub.loc[v, "pro_mean"]),
                float(sub.loc[v, "pro_std"]),
                bold=abs(float(sub.loc[v, "pro_mean"]) - pro_best) < 1e-6,
            )
            for v in ["A_baseline", "C_highres", "D_proposed"]
        ]
        lines_cat.append(f"{cat_disp} & {cat_type} & " + " & ".join(pix_cells + pro_cells) + " \\\\")

    lines_cat.append("\\midrule")
    for sc, label in [("object", "Mean (Objects)"), ("texture", "Mean (Textures)"), ("all", "Mean (All 15)")]:
        sub = ms_summary[ms_summary["scope"] == sc].set_index("variant")
        pix_best = max(float(sub.loc[v, "pixel_auroc_mean"]) for v in ["A_baseline", "C_highres", "D_proposed"])
        pro_best = max(float(sub.loc[v, "pro_mean"]) for v in ["A_baseline", "C_highres", "D_proposed"])
        pix_cells = [
            _fmt(
                float(sub.loc[v, "pixel_auroc_mean"]),
                float(sub.loc[v, "pixel_auroc_std"]),
                bold=abs(float(sub.loc[v, "pixel_auroc_mean"]) - pix_best) < 1e-6,
            )
            for v in ["A_baseline", "C_highres", "D_proposed"]
        ]
        pro_cells = [
            _fmt(
                float(sub.loc[v, "pro_mean"]),
                float(sub.loc[v, "pro_std"]),
                bold=abs(float(sub.loc[v, "pro_mean"]) - pro_best) < 1e-6,
            )
            for v in ["A_baseline", "C_highres", "D_proposed"]
        ]
        lines_cat.append(f"\\textbf{{{label}}} & -- & " + " & ".join(pix_cells + pro_cells) + " \\\\")

    lines_cat.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )
    (tables_dir / "table_per_category.tex").write_text("\n".join(lines_cat) + "\n", encoding="utf-8")

    # 3. table_efficiency.tex
    lines_eff = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Runtime and peak GPU memory per variant on NVIDIA Quadro RTX 3000 (6 GB VRAM).}",
        "\\label{tab:efficiency}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Variant} & \\textbf{Fit (s/cat)} & \\textbf{Infer (ms/img)} & \\textbf{Peak GPU (MB)} \\\\",
        "\\midrule",
    ]
    b_all = ablation_single[ablation_single["variant"] == "B_enhance"]
    for v_key, v_disp in [
        ("A_baseline", "A (Baseline, 224)"),
        ("B_enhance", "B (Enhance, 224)$^{\\dagger}$"),
        ("C_highres", "C (HighRes, 336)"),
        ("D_proposed", "D (Proposed, 336)"),
    ]:
        if v_key == "B_enhance":
            fit_m = float(b_all["fit_time_s"].mean())
            inf_m = float(b_all["infer_ms_per_img"].mean())
            gpu_m = float(b_all["peak_gpu_mb"].max())
        else:
            row = ms_summary[(ms_summary["scope"] == "all") & (ms_summary["variant"] == v_key)].iloc[0]
            fit_m = float(row["fit_time_s_mean"])
            inf_m = float(row["infer_ms_per_img_mean"])
            gpu_m = float(row["max_peak_gpu_mb"])
        lines_eff.append(f"{v_disp} & {fit_m:.2f} & {inf_m:.2f} & {gpu_m:.1f} \\\\")
    lines_eff.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    (tables_dir / "table_efficiency.tex").write_text("\n".join(lines_eff) + "\n", encoding="utf-8")

    # 4. README.md for paper_tables
    readme_txt = """# Paper LaTeX Tables

These IEEE-compatible `booktabs` tables are automatically generated from the verified CSV outputs using:

```powershell
python scripts/generate_paper_assets.py
```

Required LaTeX preamble packages: `\\usepackage{booktabs}` (and `\\usepackage{graphicx}` if scaling).

- `table_main_results.tex`: Summary of variants A, B, C, and D across All (15), Object (10), and Texture (5) categories (`outputs/results/multiseed_summary.csv` for A, C, D across seeds 42, 43, 44; `outputs/results/ablation_all.csv` seed 42 for B).
- `table_per_category.tex`: Per-category Pixel AUROC and PRO (3-seed mean $\\pm$ std) for A, C, and D (`outputs/results/per_category_multiseed.csv`).
- `table_efficiency.tex`: Mean fit time, per-image inference latency, and maximum peak GPU memory on NVIDIA Quadro RTX 3000 (6 GB VRAM).
"""
    (tables_dir / "README.md").write_text(readme_txt, encoding="utf-8")


def generate_paper_figures(
    cfg: dict,
    cat_ms: pd.DataFrame,
    ablation_single: pd.DataFrame,
    results_dir: Path,
    paper_fig_dir: Path,
) -> List[Tuple[str, str, int, float]]:
    """Generate 300 DPI colorblind-friendly figures (< 1 MB) and return failure info."""
    paper_fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. PRO per category A vs C vs D with 3-seed std error bars
    x = np.arange(len(MVTEC_CATEGORIES))
    width = 0.27
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for offset, var, lbl in [
        (-width, "A_baseline", "A: Baseline (224)"),
        (0.0, "C_highres", "C: HighRes (336)"),
        (width, "D_proposed", "D: Proposed (336+Enh)"),
    ]:
        sub = cat_ms[cat_ms["variant"] == var].set_index("category").loc[list(MVTEC_CATEGORIES)]
        ax.bar(
            x + offset,
            sub["pro_mean"].values,
            width,
            yerr=sub["pro_std"].values,
            capsize=2.0,
            error_kw={"elinewidth": 0.8},
            label=lbl,
            color=PALETTE[var],
            edgecolor="black",
            linewidth=0.3,
        )

    ax.set_ylim(0.70, 1.01)
    ax.set_ylabel("PRO (FPR $\\leq$ 0.30)")
    ax.set_title("Per-Category PRO Score Across 3 Seeds (Mean $\\pm$ Std)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(MVTEC_CATEGORIES, rotation=35, ha="right")
    ax.legend(ncol=3, loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(paper_fig_dir / "pro_multiseed_a_c_d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Multi-seed delta heatmap (B seed-42, C 3-seed mean, D 3-seed mean vs A 3-seed mean)
    a_cat = cat_ms[cat_ms["variant"] == "A_baseline"].set_index("category").loc[list(MVTEC_CATEGORIES)]
    b_cat = ablation_single[ablation_single["variant"] == "B_enhance"].set_index("category").loc[list(MVTEC_CATEGORIES)]
    c_cat = cat_ms[cat_ms["variant"] == "C_highres"].set_index("category").loc[list(MVTEC_CATEGORIES)]
    d_cat = cat_ms[cat_ms["variant"] == "D_proposed"].set_index("category").loc[list(MVTEC_CATEGORIES)]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.4), sharey=True)
    metric_specs = [
        ("image_auroc", "Image AUROC $\\Delta$"),
        ("pixel_auroc", "Pixel AUROC $\\Delta$"),
        ("pro", "PRO $\\Delta$"),
    ]
    col_labels = ["B*\n(224+E)", "C\n(336)", "D\n(336+E)"]
    for ax, (m, title) in zip(axes, metric_specs):
        mat = np.column_stack(
            [
                b_cat[m].values - a_cat[f"{m}_mean"].values,
                c_cat[f"{m}_mean"].values - a_cat[f"{m}_mean"].values,
                d_cat[f"{m}_mean"].values - a_cat[f"{m}_mean"].values,
            ]
        )
        vmax = max(0.02, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, cmap="PuOr", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(col_labels)
        ax.set_title(title, fontweight="bold")
        for r in range(mat.shape[0]):
            for c_idx in range(mat.shape[1]):
                val = mat[r, c_idx]
                txt_col = "white" if abs(val) > 0.55 * vmax else "black"
                ax.text(c_idx, r, f"{val:+.3f}", ha="center", va="center", fontsize=6.2, color=txt_col)
        fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)

    axes[0].set_yticks(range(len(MVTEC_CATEGORIES)))
    axes[0].set_yticklabels(MVTEC_CATEGORIES)
    fig.suptitle("Metric Deltas vs. 3-Seed Baseline (*B from Seed 42)", fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(paper_fig_dir / "delta_heatmap_multiseed.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Failure cases of best variant (C_highres) at 300 DPI under 1 MB
    # Pick 4 concrete cases where C_highres underperforms A_baseline or fails on subtle defects:
    # - transistor (PixAUROC -0.0226, PRO -0.0170)
    # - pill (ImgAUROC -0.0046, PixAUROC -0.0048)
    # - cable (ImgAUROC -0.0037, PixAUROC -0.0022)
    # - capsule (a tiny crack sample with low anomaly score / partial localization)
    failure_cats = ["transistor", "pill", "cable", "capsule"]
    data_dir = Path(cfg["paths"]["data_dir"])
    fig, axes = plt.subplots(len(failure_cats), 4, figsize=(6.8, 6.2))
    failure_details: List[Tuple[str, str, int, float]] = []

    for row_idx, cat in enumerate(failure_cats):
        npz_a = np.load(results_dir / "A_baseline_maps" / f"{cat}.npz")
        npz_c = np.load(results_dir / "C_highres_maps" / f"{cat}.npz")

        labels = npz_a["labels"]
        masks_a = npz_a["masks"]
        masks_c = npz_c["masks"]
        maps_a = npz_a["anomaly_maps"]
        maps_c = npz_c["anomaly_maps"]
        scores_a = npz_a["scores"]
        scores_c = npz_c["scores"]
        defect_types = npz_a["defect_types"]

        def_indices = np.where(labels == 1)[0]
        # Select defective image with lowest contrast ratio (mean inside GT / mean outside GT) under C_highres
        contrasts = []
        for idx in def_indices:
            m = masks_c[idx] > 0
            in_m = float(maps_c[idx][m].mean()) if m.any() else 0.0
            out_m = float(maps_c[idx][~m].mean()) if (~m).any() else 1.0
            contrasts.append(in_m / max(out_m, 1e-6))
        chosen = int(def_indices[int(np.argmin(contrasts))])
        d_type = str(defect_types[chosen])
        failure_details.append((cat, d_type, chosen, float(scores_c[chosen])))

        ds = MVTecDataset(data_dir, cat, split="test", image_size=256, load_mask=False)
        img_path = ds.samples[chosen][0]
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            arr_256 = np.asarray(im_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            arr_384 = np.asarray(im_rgb.resize((384, 384), Image.BILINEAR), dtype=np.float32) / 255.0
        arr_crop_224 = arr_256[16:240, 16:240]
        arr_crop_336 = arr_384[24:360, 24:360]

        vmin_a, vmax_a = float(np.percentile(maps_a, 1)), float(np.percentile(maps_a, 99.7))
        vmin_c, vmax_c = float(np.percentile(maps_c, 1)), float(np.percentile(maps_c, 99.7))

        axes[row_idx, 0].imshow(arr_crop_336)
        axes[row_idx, 0].set_title(f"{cat} ({d_type})", fontsize=7.5, fontweight="bold")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(masks_c[chosen], cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 1].set_title("GT Mask (336)", fontsize=7.5)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(arr_crop_224)
        axes[row_idx, 2].imshow(maps_a[chosen], cmap="cividis", alpha=0.55, vmin=vmin_a, vmax=max(vmax_a, vmin_a + 1e-6))
        axes[row_idx, 2].set_title(f"A (s={scores_a[chosen]:.2f})", fontsize=7.5)
        axes[row_idx, 2].axis("off")

        axes[row_idx, 3].imshow(arr_crop_336)
        axes[row_idx, 3].imshow(maps_c[chosen], cmap="cividis", alpha=0.55, vmin=vmin_c, vmax=max(vmax_c, vmin_c + 1e-6))
        axes[row_idx, 3].set_title(f"C (s={scores_c[chosen]:.2f})", fontsize=7.5)
        axes[row_idx, 3].axis("off")

    fig.suptitle("Representative Failure Cases of Best Variant (C_highres vs. A_baseline)", fontweight="bold", y=0.995)
    plt.tight_layout()
    fail_path = paper_fig_dir / "failure_cases_highres.png"
    fig.savefig(fail_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Quantize to 256-color PNG if needed so 300 DPI file stays strictly < 1 MB
    if fail_path.stat().st_size > 950 * 1024:
        with Image.open(fail_path) as im:
            q = im.convert("P", palette=Image.ADAPTIVE, colors=256)
            q.save(fail_path, optimize=True, dpi=(300, 300))

    return failure_details


def write_captions(failure_details: List[Tuple[str, str, int, float]], out_path: Path) -> None:
    """Write one-line factual captions for paper figures and failure panels."""
    lines = [
        "# Paper Figure Captions",
        "",
        "- **pro_multiseed_a_c_d.png**: Per-category PRO scores (FPR <= 0.30) across 3 random seeds (mean +/- std) for `A_baseline` (224), `C_highres` (336), and `D_proposed` (336 + CLAHE/unsharp).",
        "- **delta_heatmap_multiseed.png**: Per-category Image AUROC, Pixel AUROC, and PRO differences relative to the 3-seed `A_baseline` mean (`B_enhance` from seed 42; `C_highres` and `D_proposed` from 3-seed means).",
        "- **failure_cases_highres.png**: Four representative failure or regression cases of `C_highres` compared against `A_baseline` (`transistor`, `pill`, `cable`, and `capsule`) overlaid with colorblind-safe `cividis` heatmaps.",
        "",
        "## Individual Panels in `failure_cases_highres.png`",
        "",
    ]
    notes = {
        "transistor": "Global structural displacement in `transistor` receives diffused activation at 336x336 because the fixed convolutional receptive field covers a smaller fraction of the component layout.",
        "pill": "Benign red speckles and embossed lettering on `pill` elevate normal-surface anomaly scores, masking a small defect.",
        "cable": "Localized color/strand variation on `cable` triggers background responses that compete with the true defect region.",
        "capsule": "A micro-scale surface defect on `capsule` produces weak peak score separation against normal specular highlights on the shell.",
    }
    for cat, d_type, idx, score_c in failure_details:
        lines.append(f"- **{cat} (`{d_type}`, test idx {idx}, C score {score_c:.2f})**: {notes[cat]}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run full multi-seed statistical analysis, table export, and paper figure generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    tables_dir = PROJECT_ROOT / "docs" / "paper_tables"
    paper_fig_dir = Path(cfg["paths"]["figures_dir"]) / "paper"

    df_seeds = pd.read_csv(results_dir / "ablation_all_seeds.csv")
    ablation_single = pd.read_csv(results_dir / "ablation_all.csv")

    ms_summary = compute_multiseed_summary(df_seeds)
    write_csv_atomic(results_dir / "multiseed_summary.csv", ms_summary.to_dict("records"))

    cat_ms = compute_per_category_multiseed(df_seeds)
    write_csv_atomic(results_dir / "per_category_multiseed.csv", cat_ms.to_dict("records"))

    stats_df = run_statistical_tests(cat_ms)
    write_csv_atomic(results_dir / "statistical_tests.csv", stats_df.to_dict("records"))

    generate_latex_tables(ms_summary, cat_ms, ablation_single, tables_dir)
    failure_details = generate_paper_figures(cfg, cat_ms, ablation_single, results_dir, paper_fig_dir)
    write_captions(failure_details, PROJECT_ROOT / "docs" / "figure_captions.md")

    print("=== Multi-Seed Summary (Mean ± Std over 3 Seeds) ===")
    print(ms_summary.to_string(index=False))

    print("\n=== Paired Wilcoxon Signed-Rank Tests (n = 15 categories, seed-averaged) ===")
    print(stats_df.to_string(index=False))
    print(
        "\nInterpretation note: Wilcoxon tests paired category-level differences across n=15 "
        "non-independent benchmark categories without multiple-comparison correction; compare "
        "median_diff against mean_seed_std to separate real gains from random-seed noise."
    )

    print("\n=== Paper Figure Sizes ===")
    for p in sorted(paper_fig_dir.glob("*.png")):
        print(f"{p.name:32s}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
