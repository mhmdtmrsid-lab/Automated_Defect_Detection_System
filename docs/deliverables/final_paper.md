# Automated Defect Detection in Industrial Products Using AI Models and Smart Holographic Visualization

**Mohamed Tamer Saied, Mohamed Hamed Mostafa Khater, Ahmed Mohamed Ahmed Mohamed Ahmed, Abd Wahab Reda Sayed, and Mohamed Hani Monir Ali**  
Faculty of Engineering, New Ismailia National University  
ELE 261 — Image Processing  
Lecturer: Dr. Ahmed Magdy  
[STUDENT IDS / EMAILS / SECTION — TO BE COMPLETED]

## Abstract

Industrial defect detection is commonly a one-class problem: defect-free products are available for training, whereas defect types are rare, diverse, and not known in advance. This paper studies a PatchCore-style memory-bank system for unsupervised defect detection and localization on the MVTec AD benchmark and asks whether classical image enhancement and higher input resolution improve a frozen deep-feature baseline. Patch embeddings are extracted from layers 2 and 3 of an ImageNet-pretrained WideResNet-50, locally aggregated, and compared with a greedy-coreset memory bank containing 10% of nominal patch embeddings. Four fixed variants separate the effects of enhancement and resolution: A, a raw 224 × 224 baseline; B, LAB-space CLAHE plus unsharp masking at 224 × 224; C, raw 336 × 336 input; and D, enhancement at 336 × 336. Across all 15 categories, the best overall variant is C_highres, with three-seed mean image AUROC 0.9918 ± 0.0001, pixel AUROC 0.9811 ± 0.0000, and per-region overlap (PRO) 0.9389 ± 0.0003. The combined D_proposed variant improves PRO over the baseline (0.9340 ± 0.0001 versus 0.9095 ± 0.0003) but remains below C on all three aggregate metrics, while enhancement alone at 224 × 224 reduces performance. The results show that, for this frozen-backbone setting, preserving spatial detail through higher resolution is more valuable than fixed CLAHE/unsharp enhancement, which can amplify normal texture. The system output is presented through a holographic-style inspection layer that aligns the product image, anomaly heatmap, peak/bounding-box indication, score, and decision for operator verification; no true holographic hardware is claimed.

**Keywords:** anomaly detection; defect localization; industrial inspection; PatchCore; MVTec AD; CLAHE; unsharp masking; holographic-style visualization.

---

## I. Introduction

Visual quality control must identify scratches, cracks, contamination, missing parts, displaced components, and texture irregularities before defective products reach customers. Supervised classification is difficult because every defect type would need labeled examples, yet production defects are rare and new failure modes can appear. The more realistic formulation is unsupervised or one-class anomaly detection: model normal appearance from defect-free images and flag regions that cannot be explained by that model.

Detection alone is insufficient for an inspection station. An operator also needs localization—where the suspected defect is—and a comprehensible presentation of the evidence. This work therefore combines three elements:

1. a PatchCore-style nominal patch memory bank [@roth2022patchcore];
2. a controlled study of classical enhancement and input resolution; and
3. a holographic-style visualization layer for operator-facing inspection.

The main finding is deliberately reported without forcing the original proposal to win. Higher resolution without enhancement is the strongest overall configuration. Enhancement plus high resolution improves localization over the standard baseline, mainly because of resolution, but enhancement itself is not beneficial on aggregate in this setting.

### Contributions

- A reproducible PatchCore-style implementation evaluated on all 15 MVTec AD categories.
- A fixed 2 × 2 factorial ablation separating CLAHE/unsharp enhancement from 224-to-336 resolution increase.
- Three-seed results for A, C, and D; a labeled single-seed check for B; object/texture scopes; per-category deltas; and paired Wilcoxon tests.
- Error analysis showing where resolution helps, where enhancement hurts, and which categories regress.
- A holographic-style inspection presentation design that aligns product, heatmap, peak/box, score, and decision without claiming volumetric holographic hardware.

---

## II. Related Work

### A. Benchmark and Evaluation

MVTec AD contains object and texture categories with normal-only training images and pixel-precise anomaly annotations for defective test images [@bergmann2019mvtec; @bergmann2021mvtec]. Its evaluation tradition emphasizes both detection and localization. Pixel AUROC measures ranking over all pixels, whereas PRO rewards overlap with each connected defect region and is therefore less dominated by a few large regions. This paper reports image AUROC, pixel AUROC, and PRO integrated to a false-positive-rate limit of 0.30.

### B. Feature-Memory and Correspondence Methods

SPADE retrieves normal reference images and uses deep pyramid correspondences to find sub-image regions without close normal matches [@cohen2020spade]. PaDiM fits a multivariate Gaussian to patch embeddings at each spatial position and uses Mahalanobis distance for scoring [@defard2021padim]. PatchCore instead stores locally aware nominal patch features in a memory bank, compresses it by greedy coreset subsampling, and scores a test patch by its nearest-neighbor distance to nominal patches [@roth2022patchcore]. PatchCore is attractive for a course-scale system because it requires no defective training data, no backbone fine-tuning, and produces a spatial anomaly map directly.

### C. Student–Teacher Methods

STFPM trains a student network to match a pretrained teacher's multi-scale feature pyramid on normal images; discrepancy indicates anomaly [@wang2021stfpm]. RD4AD uses reverse distillation, where a student decoder restores teacher representations from a compact one-class embedding [@deng2022rd4ad]. These methods can be strong and efficient, but they require training a student for each category and managing the risk that the student also reproduces anomalous features. The present project instead studies preprocessing/resolution around a frozen memory-bank core.

### D. Classical Enhancement

Adaptive histogram equalization increases local contrast; CLAHE limits histogram amplification to reduce noise over-enhancement [@pizer1987adaptive; @zuiderveld1994clahe]. Unsharp masking adds a scaled high-frequency residual to emphasize edges [@polesel2000unsharp]. These operations are intuitive for human viewing and for some classical detectors. Their effect on frozen ImageNet features is less obvious: enhancement changes the input distribution and may amplify normal stochastic texture as much as defect contrast. That uncertainty motivates the ablation.

### E. Published Benchmark Context

Table I places the project in literature context. These published numbers are **not** directly comparable with the present results because protocols differ in backbone selection, input size, memory-bank ratio, score formulation, and hardware. In particular, the original PatchCore paper reports 0.990 image AUROC, 0.981 pixel AUROC, and 0.935 PRO with a 10% bank, and 0.991 image AUROC with a 25% bank [@roth2022patchcore]. The present implementation is PatchCore-style and should not be described as an exact reproduction of the authors' system.

**TABLE I. Published MVTec AD context (different protocols; not this project's results)**

| Method | Image AUROC | Pixel AUROC | PRO | Note |
|---|---:|---:|---:|---|
| SPADE [@cohen2020spade] | 0.855 | 0.960 | 0.917 | Correspondence method |
| PaDiM [@defard2021padim] | 0.953 | 0.975 | 0.921 | WideResNet-50 configuration |
| STFPM [@wang2021stfpm] | 0.955 | 0.970 | 0.921 | Student–teacher matching |
| RD4AD [@deng2022rd4ad] | 0.985 | 0.978 | 0.939 | Reverse distillation |
| PatchCore 10% [@roth2022patchcore] | 0.990 | 0.981 | 0.935 | Original authors' protocol |
| PatchCore 25% [@roth2022patchcore] | 0.991 | 0.981 | 0.934 | Larger memory bank |

---

## III. Dataset

Experiments use MVTec AD [@bergmann2019mvtec; @bergmann2021mvtec], obtained from the official source under CC BY-NC-SA 4.0. The dataset is not redistributed in the repository.

The recorded repository statistics in `outputs/results/dataset_stats.csv` contain 15 categories: 10 objects (bottle, cable, capsule, hazelnut, metal_nut, pill, screw, toothbrush, transistor, zipper) and 5 textures (carpet, grid, leather, tile, wood). There are 3,629 defect-free training images and 1,725 test images, comprising 467 good and 1,258 defective images, for 5,354 images total. The summed number of defect types across categories is 73. Native resolutions recorded in the statistics range from 700 × 700 to 1024 × 1024. Mean defect area ranges from 0.335% of the image for screw to 14.489% for metal_nut, illustrating why image-level detection and region-level localization must both be measured.

> **Figure 1 placeholder:** Dataset sample grid.  
> Source file: `outputs/figures/sample_grid.png`.  
> Caption to finalize: Representative MVTec AD object and texture categories. Defective test images have pixel-precise ground-truth masks; training images are defect-free.

> **Figure 2 placeholder:** Class balance and defect-area distribution.  
> Source files: `outputs/figures/class_balance.png`; `outputs/figures/defect_area_distribution.png`.  
> Caption to finalize: Training/test composition and defect-size variation motivate image AUROC, pixel AUROC, and PRO rather than accuracy alone.

---

## IV. Methodology

### A. Overview

For each category, a memory bank is built from defect-free training images. A test image is converted into patch embeddings, each patch is scored by distance to its nearest nominal patch in the bank, and the resulting patch-distance grid is upsampled and smoothed into an anomaly map. The image score is the maximum of the smoothed map in this implementation.

```text
Product image
 -> optional CLAHE + unsharp masking
 -> resize / center crop / ImageNet normalization
 -> frozen WideResNet-50 layer2 + layer3
 -> local patch aggregation and embedding pooling
 -> nearest-neighbor distance to coreset memory bank
 -> anomaly map and image score
 -> holographic-style inspection view
```

### B. Enhancement Branch

When enhancement is enabled, the RGB image is converted to LAB color space and CLAHE is applied to the L channel with clip limit 2.0 and an 8 × 8 tile grid. The image is converted back to RGB and unsharp masking is applied with Gaussian sigma 1.0 and amount 0.5. These values are fixed in `configs/config.yaml` for every category; there is no per-category enhancement tuning.

> **Figure 3 placeholder:** Enhancement before/after comparison.  
> Source file: `outputs/figures/ablation/enhancement_before_after.png`.  
> Caption to finalize: LAB CLAHE plus mild unsharp masking increases local contrast and edge strength. The ablation tests whether this visual enhancement also improves frozen deep-feature anomaly detection.

### C. Feature Extraction and Memory Bank

The backbone is ImageNet-pretrained `wide_resnet50_2` [@zagoruyko2016wide], kept frozen. Features from `layer2` and `layer3` are aggregated over a 3 × 3 neighborhood, spatially aligned, concatenated, and pooled along the channel dimension to 1024-dimensional patch embeddings.

Nominal patch embeddings from the category's training images are reduced by greedy coreset subsampling to 10% of the full bank. Coreset selection uses random projection to 128 dimensions. Nearest-neighbor queries are processed in chunks of 2048 patches to limit GPU memory. The anomaly map is bilinearly upsampled to the crop size and Gaussian-smoothed with sigma 4.0.

Implementation note: this is a PatchCore-style system. It does not claim bit-identical equivalence to the original PatchCore implementation; in particular, the image score is taken from the smoothed anomaly-map maximum rather than the original paper's reweighted image-score formulation.

### D. Ablation Variants

**TABLE II. Fixed factorial ablation variants**

| Variant | Enhancement | Resize → crop | Interpretation |
|---|---|---:|---|
| A_baseline | None | 256 → 224 | Standard reference |
| B_enhance | CLAHE + unsharp | 256 → 224 | Enhancement only |
| C_highres | None | 384 → 336 | Resolution only |
| D_proposed | CLAHE + unsharp | 384 → 336 | Combined proposal |

The patch grid increases from 28 × 28 at crop 224 to 42 × 42 at crop 336 in the recorded analysis, a 2.25× increase in patch count.

### E. Smart Holographic-Style Inspection Layer

The inspection layer being added presents the product image and anomaly heatmap in spatial alignment, marks the peak and/or bounding box of the strongest suspected region, and displays the category, variant, anomaly score, and decision state. Layered panels, glow/depth cues, and floating annotations provide a smart holographic inspection-station appearance for demonstration and operator review.

This is accurately described as **holographic-style visualization**, not true volumetric holography and not specialized holographic hardware. The scientific detection claim rests on the anomaly map and score; the visualization layer is a decision-support interface. Future work can connect the same aligned overlay to an AR headset, transparent display, or holographic display after geometric calibration and latency/user testing.

A binary accept/reject decision requires a threshold policy. Threshold selection must use held-out normal data or an explicitly stated operating rule, not defective test labels. [THRESHOLD POLICY / DEMO DECISION RULE — TO BE CONFIRMED BEFORE FINAL SUBMISSION.]

---

## V. Experimental Protocol

### A. Configuration and Hardware

All hyperparameters are stored in `configs/config.yaml`: batch size 16, two data-loader workers, WideResNet-50 `layer2`/`layer3`, neighborhood kernel 3, target embedding dimension 1024, coreset ratio 0.10, projection dimension 128, nearest-neighbor chunk size 2048, Gaussian sigma 4.0, and PRO false-positive-rate limit 0.30.

The recorded reference environment in `docs/reproducibility.md` is Windows 10/11, Python 3.11.7, and an NVIDIA Quadro RTX 3000 GPU with 6 GB VRAM. The repository also documents a Linux/Colab reproduction script. Dataset files are expected under `data/mvtec_ad/` and are not committed.

### B. Seeds and Metrics

Variants A, C, and D are reported as mean ± standard deviation over seeds 42, 43, and 44. Variant B is a single-seed result at seed 42 and is marked with † wherever it appears. Because the backbone is frozen, seed variation primarily reflects coreset/projection randomness rather than deep-network training variance.

Metrics are category-averaged image AUROC, pixel AUROC, and PRO. Object, texture, and all-category scopes are reported. Paired Wilcoxon signed-rank tests compare seed-averaged per-category values for C versus A and D versus A across 15 categories.

### C. Reproducibility

The repository provides configuration, seed handling, dataset notes, result CSVs, generated figures, LaTeX tables, and step-by-step reproduction commands in `README.md` and `docs/reproducibility.md`. Recorded expected runtimes on the reference GPU are approximately 12–21 minutes for the baseline, about 70 minutes for the four-variant single-seed ablation, and about 138 minutes for the A/C/D multi-seed run when seed 42 is reused. Minor floating-point variation across hardware/software is possible.

---

## VI. Results

### A. Aggregate Ablation Results

**TABLE III. Aggregate results across all 15 categories**

| Variant | Config | Image AUROC | Pixel AUROC | PRO | Fit (s/cat) | Infer (ms/img) | Peak GPU (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| A_baseline | 224, raw | 0.9885 ± 0.0003 | 0.9788 ± 0.0001 | 0.9095 ± 0.0003 | 36.90 | 128.99 | 1962.0 |
| B_enhance† | 224, CLAHE+USM | 0.9859 | 0.9763 | 0.9025 | 31.11 | 137.47 | 1091.6 |
| **C_highres** | **336, raw** | **0.9918 ± 0.0001** | **0.9811 ± 0.0000** | **0.9389 ± 0.0003** | 67.79 | 176.95 | 2098.2 |
| D_proposed | 336, CLAHE+USM | 0.9902 ± 0.0002 | 0.9792 ± 0.0001 | 0.9340 ± 0.0001 | 70.82 | 173.67 | 2098.2 |

† B_enhance: seed 42 only. A/C/D: mean ± standard deviation over seeds 42, 43, and 44. Source: `outputs/results/multiseed_summary.csv`, `outputs/results/ablation_all.csv`, and `docs/error_analysis.md`.

C_highres is best on all three aggregate metrics. Relative to A_baseline, C improves image AUROC by 0.0033, pixel AUROC by 0.0023, and PRO by 0.0293 in the multi-seed summary. D_proposed also improves over A, especially PRO by 0.0245, but D is below C by 0.0016 image AUROC, 0.0019 pixel AUROC, and 0.0049 PRO. B_enhance is below A on all three metrics in the single-seed ablation summary, indicating that fixed enhancement alone hurts in this setting.

### B. Object and Texture Scopes

**TABLE IV. Object and texture scopes for A, C, and D (three seeds)**

| Scope | Variant | Image AUROC | Pixel AUROC | PRO |
|---|---|---:|---:|---:|
| Object | A_baseline | 0.9882 ± 0.0004 | **0.9837 ± 0.0000** | 0.9231 ± 0.0003 |
| Object | **C_highres** | **0.9912 ± 0.0001** | 0.9831 ± 0.0001 | **0.9466 ± 0.0003** |
| Object | D_proposed | 0.9903 ± 0.0003 | 0.9831 ± 0.0001 | 0.9455 ± 0.0003 |
| Texture | A_baseline | 0.9889 ± 0.0001 | 0.9690 ± 0.0001 | 0.8824 ± 0.0004 |
| Texture | **C_highres** | **0.9930 ± 0.0003** | **0.9772 ± 0.0001** | **0.9234 ± 0.0005** |
| Texture | D_proposed | 0.9901 ± 0.0001 | 0.9715 ± 0.0001 | 0.9110 ± 0.0003 |

Source: `outputs/results/multiseed_summary.csv`.

The clearest resolution gain is in texture PRO: C reaches 0.9234 versus 0.8824 for A. For objects, A retains a very small pixel-AUROC advantage over C and D (0.9837 versus 0.9831), while C has the best object image AUROC and PRO. This nuance matters: higher resolution is not uniformly better on every scope/metric, but it is best overall and especially strong for region localization.

### C. Statistical Tests

**TABLE V. Paired Wilcoxon signed-rank tests across 15 categories**

| Comparison | Metric | Improved / degraded / tied | Mean Δ | Median Δ | p-value |
|---|---|---:|---:|---:|---:|
| C vs A | Image AUROC | 9 / 3 / 3 | +0.0033 | +0.0010 | 0.026855 |
| C vs A | Pixel AUROC | 12 / 3 / 0 | +0.0023 | +0.0029 | 0.055359 |
| C vs A | PRO | 14 / 1 / 0 | +0.0293 | +0.0292 | 0.000427 |
| D vs A | Image AUROC | 9 / 3 / 3 | +0.0018 | +0.0010 | 0.266113 |
| D vs A | Pixel AUROC | 10 / 5 / 0 | +0.0004 | +0.0029 | 0.280337 |
| D vs A | PRO | 14 / 1 / 0 | +0.0245 | +0.0238 | 0.000854 |

Source: `outputs/results/statistical_tests.csv`.

The PRO improvements for C and D are large relative to seed variation and are supported by the paired tests. Image/pixel AUROC differences are smaller: C versus A is significant for image AUROC at the conventional 0.05 level and borderline for pixel AUROC, while D versus A is not significant for either AUROC measure. These tests use 15 benchmark categories, which are not independent random samples, and no multiple-comparison correction is applied; p-values should therefore be interpreted as supporting evidence, not as proof of universal superiority.

### D. Per-Category Behavior and Error Analysis

The largest recorded three-seed PRO gains for C over A are wood (+0.0655), toothbrush (+0.0515), grid (+0.0508), tile (+0.0426), capsule (+0.0404), zipper (+0.0346), and screw (+0.0292). These are consistent with the hypothesis that denser patches preserve fine cracks, thin structures, and small local defects.

D occasionally edges C in individual categories—for example capsule image AUROC (0.9936 versus 0.9865), zipper PRO (0.9678 versus 0.9621), bottle pixel AUROC (0.9874 versus 0.9858), and leather pixel AUROC (0.9931 versus 0.9925)—but those cases do not overturn the aggregate result.

Consistent regressions relative to A include transistor, where C loses 0.0238 pixel AUROC and 0.0171 PRO; pill, where C loses 0.0031 image AUROC and 0.0050 pixel AUROC despite improving PRO; and cable, where C loses 0.0045 image AUROC and 0.0021 pixel AUROC despite improving PRO. D shows similar or larger regressions on transistor and pill. These cases suggest that global displacement, benign speckles/lettering, and localized color/strand variation remain difficult.

> **Figure 4 placeholder:** Per-category PRO for A, C, and D across three seeds.  
> Source file: `outputs/figures/paper/pro_multiseed_a_c_d.png`.

> **Figure 5 placeholder:** Multi-seed delta heatmap.  
> Source file: `outputs/figures/paper/delta_heatmap_multiseed.png`.  
> Note: B is seed 42 only; C and D are three-seed means relative to the three-seed A mean.

> **Figure 6 placeholder:** Qualitative A-versus-D comparison.  
> Source file: `outputs/figures/ablation/qualitative_a_vs_d.png`.

> **Figure 7 placeholder:** Failure/regression cases for C_highres.  
> Source file: `outputs/figures/paper/failure_cases_highres.png`.  
> Caption source: `docs/figure_captions.md` (transistor, pill, cable, capsule).

### E. Runtime and Memory

Moving from A to C increases recorded mean fit time from 36.90 to 67.79 s/category and recorded inference time from 128.99 to 176.95 ms/image, while maximum peak GPU memory increases from 1962.0 to 2098.2 MB. All recorded variants remain below the 6 GB VRAM ceiling of the reference GPU.

Efficiency values are repository-recorded pipeline measurements, not isolated model-only latency. They should be interpreted cautiously across variants because B is single-seed and timing can be affected by data loading, enhancement, smoothing, reuse, and run order. A deployment claim would require a separate clean timing protocol with warm-up and repeated measurements.

---

## VII. Discussion

### A. Why Resolution Helps

The strongest effect is localization. Increasing crop size from 224 to 336 increases patch density by 2.25×, preserving small defects that may be averaged away at lower resolution. This explains the large PRO gains in wood, grid, tile, capsule, zipper, and screw. Image AUROC also improves, but by a smaller margin because the baseline is already near the metric ceiling.

### B. Why Fixed Enhancement Hurts on Aggregate

CLAHE and unsharp masking are deterministic and category-independent. They amplify local contrast, but they also amplify normal grain and benign high-frequency structures. Because the backbone is frozen and was pretrained on natural images rather than CLAHE-enhanced industrial textures, enhanced normal patches can move away from the nominal feature distribution. The evidence supports this interpretation: B is worse than A, and D is worse than C, even though D still beats A because the resolution gain outweighs the enhancement penalty.

This does not prove that enhancement is always harmful. Adaptive enhancement, category-aware parameters, enhancement-aware feature training, or applying enhancement only for operator viewing might behave differently. Those are extensions, not conclusions of the present fixed-parameter study.

### C. Strengths

- No defective training examples are required.
- The method detects and localizes with one anomaly map.
- The factorial design separates enhancement from resolution.
- Results cover all 15 categories, object/texture scopes, multiple seeds for the main variants, and failure cases.
- The recommended C configuration remains within a 6 GB GPU memory budget in the recorded environment.
- The holographic-style layer makes the evidence inspectable by an operator.

### D. Limitations

1. **Category-specific memory banks.** The product category must be known or selected; automatic routing and open-set product recognition are not evaluated.
2. **Benchmark scope.** MVTec AD imaging is controlled. Lighting change, pose variation, motion blur, new cameras, and production-line drift are not tested.
3. **Center crop and square resize.** Defects outside the center crop cannot contribute to pixel metrics, and square resizing changes geometry for non-square native images.
4. **Fixed smoothing.** Gaussian sigma is fixed at 4.0 for both 224 and 336 crops, so relative smoothing differs by resolution.
5. **Single-seed B.** Enhancement-only evidence is weaker than the three-seed A/C/D evidence.
6. **No calibrated operating threshold.** AUROC/PRO are threshold-free. Deployment needs threshold selection, false-alarm analysis, and cost-sensitive operating-point evaluation.
7. **Visualization not user-validated.** The holographic-style layer is an interface design/demo, not evidence of improved operator accuracy or true holographic display performance.
8. **Statistical limits.** Fifteen categories are a benchmark suite, not independent samples from all industrial products; multiple comparisons are not corrected.
9. **Implementation differences.** Results should not be presented as exact reproduction of the original PatchCore authors' protocol or scores.

---

## VIII. Publication Potential and Future Work

The present work is a strong course mini-project and a foundation for a publishable extension, but it is not yet a complete journal submission. Suitable target types after extension include IEEE Access, Springer image-processing/machine-vision journals, intelligent-manufacturing venues, and industrial-inspection workshops/conferences. Current scope, indexing, fees, and deadlines must be checked before submission.

Priority extensions are:

1. identical-protocol comparison with PaDiM, STFPM, RD4AD, and newer memory-bank methods;
2. a second benchmark or locally collected industrial dataset;
3. threshold calibration on held-out normal images with precision/recall, Dice/IoU, and false-alarm cost;
4. robustness tests for illumination, pose, blur, noise, and camera shift;
5. adaptive or learned enhancement, including enhancement used only for display;
6. memory-bank compression and clean end-to-end latency measurement;
7. automatic category routing; and
8. user evaluation of the holographic-style interface and optional AR/transparent-display integration.

---

## IX. Conclusion

This project evaluated whether classical enhancement and higher resolution improve PatchCore-style unsupervised defect detection on MVTec AD. The evidence favors raw high-resolution input: C_highres achieves the best aggregate image AUROC (0.9918), pixel AUROC (0.9811), and PRO (0.9389). The combined enhancement/high-resolution variant D_proposed improves PRO over the 224 baseline but does not beat C, and enhancement alone hurts. The practical recommendation is therefore to use the 336 × 336 raw configuration for detection/localization, reserve enhancement for visualization or future adaptive study, and present results through the holographic-style inspection layer for operator verification.

---

## Author Contributions

Mohamed Tamer Saied implemented the baseline PatchCore model and conducted the comparisons/benchmarking. Mohamed Hamed Mostafa Khater prepared the dataset, performed exploratory data analysis, and implemented preprocessing. Ahmed Mohamed Ahmed Mohamed Ahmed conducted evaluation, visualization, and error analysis and prepared the presentation slides. Abd Wahab Reda Sayed was responsible for system integration and the Smart Holographic layer. Mohamed Hani Monir Ali conducted the literature review and research paper writing.

## Acknowledgment

[CONFIRM ACKNOWLEDGMENT WORDING.] The authors thank Dr. Ahmed Magdy for course guidance. MVTec AD is used under its CC BY-NC-SA 4.0 license with attribution to the dataset creators [@bergmann2019mvtec; @bergmann2021mvtec].

## Data and Code Availability

The MVTec AD dataset must be obtained from the official source after accepting its license; it is not redistributed with the code. Project configuration, scripts, result CSVs, figures, and reproducibility notes are maintained in the repository. [REPOSITORY URL / RELEASE TAG / COMMIT HASH — TO BE COMPLETED BEFORE SUBMISSION.]

## References

References are maintained in `references.bib`. Principal citations: MVTec AD [@bergmann2019mvtec; @bergmann2021mvtec]; SPADE [@cohen2020spade]; PaDiM [@defard2021padim]; STFPM [@wang2021stfpm]; PatchCore [@roth2022patchcore]; RD4AD [@deng2022rd4ad]; Wide Residual Networks [@zagoruyko2016wide]; adaptive histogram equalization/CLAHE [@pizer1987adaptive; @zuiderveld1994clahe]; and unsharp masking [@polesel2000unsharp].
