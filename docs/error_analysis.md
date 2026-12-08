# Ablation Error Analysis: DIP Enhancement & Higher Resolution on PatchCore

This document summarizes the factual findings from the 4-variant ablation study and 3-seed robustness evaluation (seeds `42, 43, 44`) across all 15 MVTec AD categories (`outputs/results/ablation_all.csv`, `outputs/results/ablation_all_seeds.csv`, `outputs/results/multiseed_summary.csv`, `outputs/results/per_category_multiseed.csv`, `outputs/results/statistical_tests.csv`).

---

## 1. Multi-Seed Aggregate Results & Honest Assessment

| Scope | Variant | Image AUROC (mean ± std) | Pixel AUROC (mean ± std) | PRO (mean ± std) | Fit (s/cat) | Infer (ms/img) | Max Peak GPU (MB) |
| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |
| all | `A_baseline` (224, raw) | 0.9885 ± 0.0003 | 0.9788 ± 0.0001 | 0.9095 ± 0.0003 | 36.90 | 128.99 | 1962.0 |
| all | `B_enhance` (224, CLAHE+USM)† | 0.9859 | 0.9763 | 0.9025 | 31.11 | 137.47 | 1091.6 |
| all | `C_highres` (336, raw) | **0.9918 ± 0.0001** | **0.9811 ± 0.0000** | **0.9389 ± 0.0003** | 67.79 | 176.95 | 2098.2 |
| all | `D_proposed` (336, CLAHE+USM) | 0.9902 ± 0.0002 | 0.9792 ± 0.0001 | 0.9340 ± 0.0001 | 70.82 | 173.67 | 2098.2 |
| object | `A_baseline` | 0.9882 ± 0.0004 | **0.9837 ± 0.0000** | 0.9231 ± 0.0003 | 36.46 | 128.69 | 1962.0 |
| object | `C_highres` | **0.9912 ± 0.0001** | 0.9831 ± 0.0001 | **0.9466 ± 0.0003** | 66.03 | 170.82 | 2098.2 |
| object | `D_proposed` | 0.9903 ± 0.0003 | 0.9831 ± 0.0001 | 0.9455 ± 0.0003 | 69.72 | 175.09 | 2098.2 |
| texture | `A_baseline` | 0.9889 ± 0.0001 | 0.9690 ± 0.0001 | 0.8824 ± 0.0004 | 37.78 | 129.58 | 1497.8 |
| texture | `C_highres` | **0.9930 ± 0.0003** | **0.9772 ± 0.0001** | **0.9234 ± 0.0005** | 71.31 | 189.19 | 1639.4 |
| texture | `D_proposed` | 0.9901 ± 0.0001 | 0.9715 ± 0.0001 | 0.9110 ± 0.0003 | 73.03 | 170.83 | 1639.4 |

*† Variant `B_enhance` was evaluated on seed 42 only (`outputs/results/ablation_all.csv`).*

**Honest conclusion:** Across 3 seeds, **`C_highres` (336×336 without CLAHE/unsharp) is consistently the strongest overall variant**, outperforming both `A_baseline` and `D_proposed` on all three `all`-category means (`Image AUROC 0.9918`, `Pixel AUROC 0.9811`, `PRO 0.9389`) with very low seed-to-seed variance (`std <= 0.0003`). While `D_proposed` still beats `A_baseline` on average (`+0.0245` PRO, `14/15` categories improved, Wilcoxon `p = 0.000854`), adding CLAHE + unsharp masking lowers `Image AUROC` (`-0.0016` vs C), `Pixel AUROC` (`-0.0019` vs C), and `PRO` (`-0.0049` vs C) on average.

---

## 2. Paired Wilcoxon Signed-Rank Tests (`n = 15` categories, seed-averaged)

| Comparison | Metric | Improved / Degraded / Tied | Mean Δ | Median Δ | Mean Seed Std | Wilcoxon W | p-value |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `C_highres` vs `A_baseline` | Image AUROC | 9 / 3 / 3 | +0.0033 | +0.0010 | 0.0007 | 11.0 | 0.026855 |
| `C_highres` vs `A_baseline` | Pixel AUROC | 12 / 3 / 0 | +0.0023 | +0.0029 | 0.0002 | 26.0 | 0.055359 |
| `C_highres` vs `A_baseline` | PRO | 14 / 1 / 0 | +0.0293 | +0.0292 | 0.0008 | 4.0 | 0.000427 |
| `D_proposed` vs `A_baseline` | Image AUROC | 9 / 3 / 3 | +0.0018 | +0.0010 | 0.0007 | 24.0 | 0.266113 |
| `D_proposed` vs `A_baseline` | Pixel AUROC | 10 / 5 / 0 | +0.0004 | +0.0029 | 0.0002 | 41.0 | 0.280337 |
| `D_proposed` vs `A_baseline` | PRO | 14 / 1 / 0 | +0.0245 | +0.0238 | 0.0008 | 6.0 | 0.000854 |

- **Interpretation & limits:** For `PRO`, both `C_highres` (`median Δ = +0.0292`, `p = 0.000427`) and `D_proposed` (`median Δ = +0.0238`, `p = 0.000854`) exceed the average seed-to-seed noise (`0.0008`) by `> 29×`. For `Image AUROC` and `Pixel AUROC`, `C_highres` reaches `p = 0.0269` (Image) and borderline `p = 0.0554` (Pixel), whereas `D_proposed`'s Image/Pixel AUROC differences vs `A_baseline` are not statistically significant (`p > 0.26`). Note that `n = 15` benchmark categories are not independent random samples and no multiple-comparison correction is applied.

---

## 3. Categories Where `C_highres` / `D_proposed` Help vs. Hurt

- **Largest 3-seed PRO gains (`C_highres` vs `A_baseline`):** `wood` (`+0.0655`), `toothbrush` (`+0.0515`), `grid` (`+0.0508`), `tile` (`+0.0426`), `capsule` (`+0.0404`), `zipper` (`+0.0346`), `screw` (`+0.0292`).
- **Cases where `D_proposed` edges `C_highres`:** `capsule` Image AUROC (`0.9936` vs `0.9865`), `zipper` PRO (`0.9678` vs `0.9621`) and Pixel AUROC (`0.9917` vs `0.9904`), `bottle` Pixel AUROC (`0.9874` vs `0.9858`), `leather` Pixel AUROC (`0.9931` vs `0.9925`).
- **Consistent degradations vs `A_baseline`:**
  - `transistor`: `C_highres` drops `Pixel AUROC -0.0238` and `PRO -0.0171` (`D_proposed`: `-0.0251` / `-0.0184`).
  - `pill`: `C_highres` drops `Image AUROC -0.0031` and `Pixel AUROC -0.0050` (`D_proposed`: `-0.0143` / `-0.0078`), though `PRO` improves (`+0.0225` / `+0.0183`).
  - `cable`: `C_highres` drops `Image AUROC -0.0045` and `Pixel AUROC -0.0021` (`D_proposed`: `-0.0027` / `-0.0023`), while `PRO` improves (`+0.0113` / `+0.0123`).

---

## 4. Runtime & GPU Memory Trade-Off

- Moving from `224×224` (`A_baseline`: `36.90s` fit, `128.99 ms/img` infer, `1962.0 MB` max peak GPU) to `336×336` (`C_highres`: `67.79s` fit, `176.95 ms/img`, `2098.2 MB` max peak GPU) roughly doubles fit time and adds `+37%` inference latency due to `2.25×` patch count (`42×42` vs `28×28`). All variants stay comfortably below the 6 GB VRAM ceiling (`~2.05 GB` peak on `hazelnut`).

---

## 5. Three Hypotheses Explaining These Observations

1. **Higher spatial patch density drives small-defect PRO gains:** Moving from `28×28` to `42×42` patches (`2.25×` density) preserves fine cracks, pinholes, and thin structural defects (`wood`, `toothbrush`, `grid`, `tile`, `capsule`, `screw`, `zipper`).
2. **CLAHE + unsharp masking shifts textures away from frozen ImageNet features:** Amplifying local contrast and high-frequency edges exaggerates normal stochastic grain (`wood`, `tile`) and benign surface speckles (`pill`), increasing normal-patch variance relative to `C_highres`.
3. **Fixed convolutional receptive field reduces global layout sensitivity on `transistor`:** At `336×336`, `WideResNet-50` `layer2+3` patches cover a smaller fraction of the transistor body, making large global displacement/missing-part anomalies harder to separate from normal background grids pixel-by-pixel.
