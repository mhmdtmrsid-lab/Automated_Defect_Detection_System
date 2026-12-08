# Ablation Error Analysis: DIP Enhancement & Higher Resolution on PatchCore

This document summarizes the factual findings from the 4-variant ablation study across all 15 MVTec AD categories (`outputs/results/ablation_all.csv`, `outputs/results/ablation_summary.csv`, `outputs/results/per_category_delta.csv`).

---

## 1. Aggregate Results & Honest Assessment

| Scope | Variant | Image AUROC (Δ vs A) | Pixel AUROC (Δ vs A) | PRO (Δ vs A) | Mean Fit (s) | Mean Infer (ms/img) | Max Peak GPU (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | `A_baseline` (224, no enh) | 0.9887 (+0.0000) | 0.9789 (+0.0000) | 0.9097 (+0.0000) | 53.62 | 119.57 | 1962.0 |
| all | `B_enhance` (224, CLAHE+unsharp) | 0.9859 (-0.0028) | 0.9763 (-0.0026) | 0.9025 (-0.0072) | 31.11 | 137.47 | 1091.6 |
| all | `C_highres` (336, no enh) | **0.9918 (+0.0031)** | **0.9812 (+0.0023)** | **0.9385 (+0.0288)** | 66.38 | 162.40 | 2098.2 |
| all | `D_proposed` (336, CLAHE+unsharp) | 0.9905 (+0.0017) | 0.9792 (+0.0004) | 0.9340 (+0.0243) | 71.34 | 172.90 | 2098.2 |
| object | `A_baseline` | 0.9887 (+0.0000) | 0.9837 (+0.0000) | 0.9234 (+0.0000) | 52.68 | 120.62 | 1962.0 |
| object | `B_enhance` | 0.9861 (-0.0026) | 0.9833 (-0.0005) | 0.9195 (-0.0038) | 30.43 | 136.02 | 1091.6 |
| object | `C_highres` | **0.9912 (+0.0025)** | 0.9832 (-0.0005) | **0.9463 (+0.0230)** | 65.52 | 162.83 | 2098.2 |
| object | `D_proposed` | 0.9906 (+0.0019) | 0.9831 (-0.0006) | 0.9454 (+0.0221) | 70.20 | 174.73 | 2098.2 |
| texture | `A_baseline` | 0.9888 (+0.0000) | 0.9692 (+0.0000) | 0.8825 (+0.0000) | 55.51 | 117.47 | 1497.8 |
| texture | `B_enhance` | 0.9855 (-0.0033) | 0.9623 (-0.0069) | 0.8686 (-0.0139) | 32.47 | 140.38 | 886.6 |
| texture | `C_highres` | **0.9930 (+0.0042)** | **0.9771 (+0.0079)** | **0.9228 (+0.0404)** | 68.08 | 161.56 | 1639.4 |
| texture | `D_proposed` | 0.9902 (+0.0014) | 0.9715 (+0.0023) | 0.9113 (+0.0288) | 73.61 | 169.24 | 1639.4 |

**Key takeaway:** `D_proposed` improves over `A_baseline` on average across all three metrics (`+0.0017` Image AUROC, `+0.0004` Pixel AUROC, `+0.0243` PRO), with PRO improving on 14 of 15 categories. However, the factorial ablation demonstrates that **increasing spatial resolution (`C_highres`, 336×336 without enhancement) accounts for the full gain and outperforms `D_proposed` on average** (`0.9918` vs `0.9905` Image AUROC, `0.9812` vs `0.9792` Pixel AUROC, `0.9385` vs `0.9340` PRO). Applying CLAHE + unsharp masking alone (`B_enhance`) **hurts** all three metrics on average (`-0.0028` Image AUROC, `-0.0026` Pixel AUROC, `-0.0072` PRO).

---

## 2. Categories Where `D_proposed` Helps vs. Hurts (vs. `A_baseline`)

### Top Improvements (`D_proposed` minus `A_baseline`)
- **PRO:** `grid` (`+0.0500`), `toothbrush` (`+0.0498`), `wood` (`+0.0414`), `zipper` (`+0.0406`), `capsule` (`+0.0370`), `carpet` (`+0.0254`), `bottle` (`+0.0244`), `screw` (`+0.0240`), `metal_nut` (`+0.0238`).
- **Image AUROC:** `capsule` (`+0.0163`), `screw` (`+0.0098`), `tile` (`+0.0072`), `carpet` (`+0.0060`), `toothbrush` (`+0.0056`).
- **Pixel AUROC:** `grid` (`+0.0121`), `zipper` (`+0.0089`), `screw` (`+0.0050`), `bottle` (`+0.0040`), `toothbrush` (`+0.0039`).
- Notice that on a subset of structured/high-contrast categories (`grid`, `zipper`, `capsule` ImgAUROC, `bottle` PixAUROC/PRO, `cable` ImgAUROC/PRO, `leather` PixAUROC/PRO), `D_proposed` slightly edges out `C_highres`, showing that local contrast enhancement can complement high resolution when background textures are regular.

### Degradations (`D_proposed` minus `A_baseline`)
- **`transistor`:** `Pixel AUROC -0.0245`, `PRO -0.0179` (`C_highres` shows nearly the same drop: `-0.0226` Pixel AUROC, `-0.0170` PRO).
- **`pill`:** `Image AUROC -0.0161`, `Pixel AUROC -0.0077` (though `PRO` rises `+0.0179`).
- **`wood`:** `Image AUROC -0.0114`, `Pixel AUROC -0.0023` (whereas `C_highres` achieves `Pixel AUROC +0.0149` and `PRO +0.0658` without enhancement).
- **`tile`:** `Pixel AUROC -0.0043` (whereas `C_highres` achieves `Pixel AUROC +0.0074` and `PRO +0.0426`).
- **`cable`:** `Image AUROC -0.0019`, `Pixel AUROC -0.0023` (consistent across both `C_highres` and `D_proposed`).

---

## 3. Runtime & GPU Memory Trade-Off

- **Inference latency:** Moving from `224×224` (`A_baseline`: `119.57 ms/img`) to `336×336` (`C_highres`: `162.40 ms/img`, `+35.8%`) increases inference time due to `2.25×` more patches (`42×42 = 1,764` vs `28×28 = 784`) and a `2.25×` larger coreset memory bank. Adding CPU CLAHE + unsharp preprocessing adds another ~`10.5 ms/img` (`D_proposed`: `172.90 ms/img`, `+44.6%` vs `A_baseline`).
- **Fit time:** `B_enhance` (`31.11s`) is faster than the original `A_baseline` log (`53.62s`) only because the coreset projection was optimized to avoid per-step `[N, 128]` GPU allocations; comparing directly under the same code (`B_enhance` vs `C_highres` vs `D_proposed`), `336×336` roughly doubles fit time (`31.11s` → `66.38s` / `71.34s`).
- **Peak GPU memory:** All 4 variants fit comfortably inside the 6 GB Quadro RTX 3000 without OOM or chunk-size reduction (`max_peak_gpu_mb = 2098.2 MB` on `hazelnut` for `C_highres` and `D_proposed` vs `1962.0 MB` logged for `A_baseline` and `1091.6 MB` for `B_enhance`).

---

## 4. Three Hypotheses Explaining These Observations

1. **Spatial patch density drives small-defect localization (`C_highres` & `D_proposed` PRO gains):** Increasing input resolution from `224×224` to `336×336` increases `layer2` patch density from `28×28` to `42×42` (`2.25×`), directly preserving fine cracks, pinholes, and thin wire/tooth defects (`grid`, `toothbrush`, `wood`, `zipper`, `screw`, `capsule`) that were previously blurred out by `3×3` pooling and `sigma=4` smoothing.
2. **CLAHE + unsharp masking induces domain shift against frozen ImageNet features (`B_enhance` degradation, `D_proposed < C_highres`):** Frozen `wide_resnet50_2` weights expect natural ImageNet luminance/contrast statistics. As shown in `outputs/figures/ablation/enhancement_before_after.png`, CLAHE + unsharp amplifies benign grain and stochastic speckles in normal regions (`wood` grain, `tile` speckles, `pill` red dots), increasing intra-class variance in the normal memory bank and lowering pixel/image separation compared to unenhanced `C_highres`.
3. **Fixed convolutional receptive field hurts global structural localization on `transistor` at `336×336`:** `WideResNet-50` `layer2+layer3` kernels cover a fixed pixel area. At `336×336`, each patch sees a smaller fraction of the overall transistor layout (`~44%` of the relative object width compared to `224×224`), weakening pixel-level localization of misplaced/missing-component structural anomalies (`transistor` Pixel AUROC `-0.0226` in `C_highres`, `-0.0245` in `D_proposed`).
