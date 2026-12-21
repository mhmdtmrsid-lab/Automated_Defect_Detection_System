# Automated Defect Detection in Industrial Products Using AI Models and Smart Holographic Visualization

## Research Proposal — ELE 261 Image Processing Mini Project

**Faculty of Engineering, New Ismailia National University**  
**Course:** ELE 261 — Image Processing  
**Lecturer:** Dr. Ahmed Magdy  
**Team size:** 5 students

| Team member | Student ID | Primary responsibility |
|---|---|---|
| Mohamed Tamer Saied | [STUDENT ID] | Baseline PatchCore implementation and comparisons/benchmarking |
| Mohamed Hamed Mostafa Khater | [STUDENT ID] | Dataset preparation, EDA, and preprocessing |
| Ahmed Mohamed Ahmed Mohamed Ahmed | [STUDENT ID] | Evaluation, visualization, error analysis, and presentation slides |
| Abd Wahab Reda Sayed | [STUDENT ID] | System integration and Smart Holographic layer |
| Mohamed Hani Monir Ali | [STUDENT ID] | Literature review and research paper writing |

> **Status note for conversion:** This proposal is written prospectively, as a proposal should be, but its design is consistent with the implementation and benchmark protocol already present in the repository. Final measured outcomes belong in `final_paper.md`, not in the proposal claims.

---

## Abstract

Industrial visual inspection must detect rare, small, and previously unseen defects while training data usually contain only defect-free products. This project proposes an unsupervised defect detection and localization system based on PatchCore memory-bank modeling of locally aware patch features from a frozen ImageNet-pretrained WideResNet-50. The central research question is whether classical digital image processing enhancement—contrast-limited adaptive histogram equalization (CLAHE) in LAB space followed by mild unsharp masking—and/or higher input resolution improve detection and localization over a standard 224 × 224 PatchCore baseline. A fixed four-variant factorial ablation will separate the effects of enhancement and resolution across all 15 MVTec AD categories. Performance will be measured with image-level AUROC, pixel-level AUROC, and per-region overlap (PRO), supported by per-category analysis, qualitative heatmaps, failure cases, runtime, and GPU-memory measurements. The inspection output will also be presented through a **smart holographic-style visualization layer**: an interactive inspection view that aligns the product image, anomaly heatmap, peak/bounding-box indication, anomaly score, and accept/reject decision for an operator. This layer is a visualization and decision-support interface; it does not claim true volumetric holographic hardware. Future integration with an actual holographic or augmented-reality display is treated as an extension.

**Keywords:** industrial inspection; anomaly detection; defect localization; PatchCore; MVTec AD; CLAHE; unsharp masking; image enhancement; holographic-style visualization.

---

## 1. Problem Definition and Motivation

### 1.1 Real-world significance

Manufactured products can contain scratches, cracks, dents, contamination, missing parts, displaced components, and texture irregularities. Manual inspection is slow, subjective, and difficult to scale, while supervised defect classifiers require labeled examples of every defect type. In real production, defect examples are scarce, new failure modes appear, and the cost of a missed defect can be much higher than the cost of reviewing a false alarm.

The practical setting is therefore **one-class / unsupervised anomaly detection**: learn a model of normal appearance from defect-free images only, then assign a high anomaly score to regions that do not match the learned normal distribution. A useful system must do more than classify an image as defective; it must localize the suspected region so that an operator can verify the decision quickly.

### 1.2 Research gap and scientific value

PatchCore is a strong memory-bank method for this setting [@roth2022patchcore]. However, two common image-processing choices remain worth testing explicitly rather than assuming:

1. **Classical enhancement before deep feature extraction.** CLAHE and unsharp masking can make weak local contrast and edges more visible to a human observer, but a frozen ImageNet backbone was not trained on CLAHE-enhanced industrial textures. Enhancement may therefore either expose defects or amplify normal grain, speckles, lettering, and specular highlights.
2. **Input resolution.** Increasing the crop from 224 × 224 to 336 × 336 increases patch density by a factor of 2.25, which may preserve small defects, but it also changes the effective receptive-field coverage, increases computation, and may weaken sensitivity to global structural displacement.

Many student projects apply enhancement because it looks better visually. The scientific value of this project is to test that assumption with a controlled factorial design, fixed hyperparameters, multiple seeds, category-level statistics, and honest reporting if enhancement does not help.

A second gap is presentation. An anomaly score alone is not an inspection system. Operators need the product, the suspected region, the score, and the decision in one aligned view. The proposed holographic-style layer addresses that human–machine interface problem without overstating the available hardware.

### 1.3 Research questions and hypotheses

- **RQ1:** Does LAB-space CLAHE plus mild unsharp masking improve PatchCore detection/localization at fixed resolution?
- **RQ2:** Does increasing the input crop from 224 × 224 to 336 × 336 improve detection/localization without enhancement?
- **RQ3:** Do enhancement and higher resolution combine constructively, or does one dominate?
- **RQ4:** Which categories benefit or degrade, and are the differences larger than seed-to-seed variation?
- **RQ5:** Can the anomaly map be presented in a clear holographic-style inspection view that supports operator verification?

Working hypotheses are that higher resolution will mainly help small/local defects and PRO; enhancement may help low-contrast defects but may hurt stochastic textures; and the combined variant must be judged against both single-change variants, not only against the baseline.

### 1.4 Expected contributions

1. A reproducible PatchCore implementation and evaluation pipeline for all 15 MVTec AD categories.
2. A fixed 2 × 2 ablation separating enhancement and resolution effects.
3. Multi-seed aggregate and per-category results with paired statistical testing and failure analysis.
4. A clear recommendation of the best variant based on evidence, including a negative result for enhancement if that is what the data show.
5. A holographic-style inspection visualization layer for product/heatmap/peak-or-box/score/decision presentation, with an honest path toward future AR/holographic hardware.
6. Documented code, configuration, dataset notes, and reproduction instructions suitable for course submission and possible extension toward publication.

---

## 2. Literature Review

### 2.1 Benchmark dataset

MVTec AD is a standard real-world benchmark for unsupervised industrial anomaly detection [@bergmann2019mvtec; @bergmann2021mvtec]. It contains 15 categories—10 objects and 5 textures—with defect-free training images, mixed good/defective test images, and pixel-precise ground-truth masks for defective test images. This matches the industrial constraint that normal examples are available while defect types are diverse and not exhaustively labeled in training.

### 2.2 Method families

**Feature-correspondence and memory-bank methods.** SPADE uses multi-resolution features from a pretrained network and nearest-neighbor correspondences to localize anomalous sub-images [@cohen2020spade]. PaDiM models a multivariate Gaussian distribution for patch embeddings at each spatial position and scores deviations with Mahalanobis distance [@defard2021padim]. PatchCore stores locally aware nominal patch features in a memory bank, compresses the bank with greedy coreset subsampling, and scores test patches by nearest-neighbor distance [@roth2022patchcore]. These methods avoid training a defect classifier and usually localize well, but memory size, search cost, alignment assumptions, and backbone choice matter.

**Student–teacher and distillation methods.** STFPM trains a student to match a pretrained teacher's feature pyramid on normal images; feature discrepancy becomes the anomaly map [@wang2021stfpm]. RD4AD reverses the usual flow: a student decoder restores multi-scale teacher representations from a compact one-class embedding [@deng2022rd4ad]. These approaches can be efficient at inference but require per-category student training and careful control of the identity-shortcut problem.

**Classical enhancement.** Adaptive histogram equalization and CLAHE increase local contrast while limiting noise amplification through histogram clipping [@pizer1987adaptive; @zuiderveld1994clahe]. Unsharp masking adds a scaled high-frequency residual to the image to emphasize edges and fine detail [@polesel2000unsharp]. Their interaction with frozen deep features is an empirical question: the same operation that makes a crack more visible can also make normal texture look less like the ImageNet feature distribution.

**Backbone.** WideResNet-50 is a wide residual network [@zagoruyko2016wide]. Mid-level features are appropriate here because early layers are too local and final classification features are too semantic/spatially coarse for precise defect localization.

### 2.3 Published benchmark context

The values below are **published context only**. They are not results of this project and must not be compared as if protocols were identical: papers differ in backbone, input size/cropping, memory-bank ratio, score reweighting, thresholding, hardware, and sometimes category-specific tuning.

| Published method | Image AUROC | Pixel AUROC | PRO | Protocol note |
|---|---:|---:|---:|---|
| SPADE [@cohen2020spade] | 0.855 | 0.960 | 0.917 | WideResNet-50 features; early correspondence method |
| PaDiM [@defard2021padim] | 0.953 | 0.975 | 0.921 | WideResNet-50 configuration; a separately selected backbone was reported at 0.979 image AUROC |
| STFPM [@wang2021stfpm] | 0.955 | 0.970 | 0.921 | Student–teacher feature-pyramid matching |
| RD4AD [@deng2022rd4ad] | 0.985 | 0.978 | 0.939 | Reverse distillation; 256 × 256 setting reported by the authors |
| PatchCore, 10% bank [@roth2022patchcore] | 0.990 | 0.981 | 0.935 | WideResNet-50; 224 × 224 crop in the main comparison |
| PatchCore, 25% bank [@roth2022patchcore] | 0.991 | 0.981 | 0.934 | Larger memory bank than this project's 10% setting |

The literature suggests three design lessons: pretrained mid-level patch features are powerful; localization metrics must accompany image-level detection; and small numerical differences near the ceiling require identical protocols and uncertainty analysis before claiming superiority.

---

## 3. Dataset Description

### 3.1 Source, size, and structure

The project will use the official MVTec AD dataset [@bergmann2019mvtec; @bergmann2021mvtec], downloaded after accepting its CC BY-NC-SA 4.0 license. The dataset itself will not be committed to the repository.

The repository's recorded dataset statistics (`outputs/results/dataset_stats.csv`) contain:

- **15 categories:** bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, and zipper.
- **10 object categories** and **5 texture categories** (carpet, grid, leather, tile, wood).
- **3,629 defect-free training images.**
- **1,725 test images:** 467 good and 1,258 defective.
- **5,354 images in total.**
- **73 defect types** summed across categories.
- Native resolutions in the recorded statistics range from 700 × 700 to 1024 × 1024 depending on category.
- Mean defect area varies widely by category, for example 0.335% for screw and 14.489% for metal_nut in `outputs/results/dataset_stats.csv`, motivating both image-level and region-level metrics.

Expected local layout:

```text
data/mvtec_ad/
  <category>/
    train/good/
    test/good/
    test/<defect_type>/
    ground_truth/<defect_type>/<image_stem>_mask.png
```

### 3.2 Preprocessing steps

Images are converted to RGB, optionally enhanced, resized, center-cropped, converted to tensors, and normalized with ImageNet mean/std before the frozen backbone. Ground-truth masks are resized with nearest-neighbor interpolation and aligned to the same crop as the image/anomaly map.

The two resolution settings are:

- Standard: resize to 256 × 256, center-crop to 224 × 224.
- High resolution: resize to 384 × 384, center-crop to 336 × 336.

The optional enhancement is deterministic and fixed in `configs/config.yaml`: CLAHE on the L channel in LAB space with clip limit 2.0 and tile grid 8 × 8, followed by unsharp masking with Gaussian sigma 1.0 and amount 0.5.

### 3.3 Justification for dataset choice

MVTec AD is appropriate because it is public, widely used, industrially motivated, and provides pixel-level masks. It includes both objects and textures, small and large defects, and structural as well as surface anomalies. Its normal-only training split matches the proposed unsupervised method. Its limitations—controlled imaging, category-specific models, and possible benchmark saturation—will be stated explicitly rather than hidden.

---

## 4. Methodology

### 4.1 Pipeline architecture

```text
Input product image
  -> optional LAB CLAHE + unsharp masking
  -> resize + center crop + ImageNet normalization
  -> frozen WideResNet-50 layer2 + layer3 features
  -> 3 x 3 local neighborhood aggregation
  -> channel pooling to 1024-dimensional patch embeddings
  -> nearest-neighbor distance to PatchCore coreset memory bank
  -> patch anomaly map -> bilinear upsampling -> Gaussian smoothing (sigma = 4)
  -> image anomaly score + pixel anomaly map
  -> holographic-style inspection view
       (product + heatmap overlay + peak/bounding box + score + decision)
```

A separate memory bank is built for each category from that category's defect-free training images. The product category must therefore be known or selected before inspection; automatic category routing is outside the present scope.

### 4.2 Filtering, enhancement, and feature extraction

The enhancement branch tests two classical operations:

1. **LAB CLAHE:** convert RGB to LAB, apply CLAHE only to the lightness channel, then convert back to RGB. This targets local contrast while reducing direct color distortion.
2. **Unsharp masking:** add 0.5 times the difference between the image and its Gaussian-blurred version (sigma 1.0), emphasizing edges and fine structures.

Feature extraction uses ImageNet-pretrained `wide_resnet50_2`, frozen during the project. Features from `layer2` and `layer3` are locally aggregated with a 3 × 3 neighborhood kernel, aligned spatially, concatenated, and pooled along channels to a target embedding dimension of 1024, as configured in `configs/config.yaml`.

### 4.3 Model rationale

PatchCore is selected because it is strong on MVTec AD, needs no defective training examples, localizes defects, and has an interpretable memory-bank mechanism: a test patch is anomalous when no similar normal patch exists in the bank [@roth2022patchcore]. Greedy coreset subsampling keeps 10% of nominal patch embeddings, balancing accuracy against memory/search cost. Random projection to 128 dimensions is used during coreset selection, and nearest-neighbor search is chunked (chunk size 2048) to fit a 6 GB GPU.

The implementation is PatchCore-style rather than a claim of bit-identical reproduction of the original authors' code. Any deviations—such as image scoring from the smoothed anomaly-map maximum and the absence of original PatchCore score reweighting—must be documented in the final paper.

### 4.4 Smart holographic-style visualization layer

The visualization layer will present, in one operator-facing view:

- the original product image;
- the anomaly heatmap aligned over the product;
- the peak anomaly location and/or a bounding box around the strongest suspected region;
- the image-level anomaly score;
- the category and variant used;
- an accept/review/reject decision once a threshold policy is selected; and
- controls to compare raw, enhanced, baseline, and high-resolution outputs where available.

The visual language may use depth, glow, layered panels, and floating annotations to evoke a smart holographic inspection station. The proposal does **not** claim a true light-field/volumetric hologram or specialized holographic hardware. A future extension could project the same aligned overlay onto an AR headset, transparent display, or holographic fan/display after calibration and latency testing.

### 4.5 Fixed ablation variants

| Variant | Enhancement | Resize → crop | Purpose |
|---|---|---:|---|
| A_baseline | None | 256 → 224 | Standard PatchCore reference |
| B_enhance | CLAHE + unsharp | 256 → 224 | Isolate enhancement at standard resolution |
| C_highres | None | 384 → 336 | Isolate resolution without enhancement |
| D_proposed | CLAHE + unsharp | 384 → 336 | Test combined proposal |

Hyperparameters are fixed before evaluation and recorded in `configs/config.yaml`. The test set will not be used for per-category tuning or for selecting different settings per category.

---

## 5. Experiments and Evaluation Plan

### 5.1 Baseline versus proposed model

The primary comparison is not only D versus A. The factorial design requires all pairwise interpretations:

- B − A: enhancement effect at 224.
- C − A: resolution effect without enhancement.
- D − C: enhancement effect at 336.
- D − B: resolution effect with enhancement.
- D − A: combined effect.

The recommended deployment variant will be selected from aggregate evidence and cost, even if that recommendation is C rather than the originally proposed D.

### 5.2 Metrics

- **Image AUROC:** ranking of defective versus good test images.
- **Pixel AUROC:** ranking of defective versus normal pixels.
- **PRO (per-region overlap):** region-level localization quality integrated up to a false-positive-rate limit of 0.30, following the MVTec AD evaluation tradition [@bergmann2021mvtec]. PRO is important because pixel AUROC can be dominated by large defect regions.
- **Runtime and memory:** fit time per category, inference milliseconds per image, and peak GPU memory.
- **Qualitative outputs:** product image, ground-truth mask, anomaly heatmap/overlay, and failure cases.

The brief lists PSNR, SSIM, IoU, Dice, and accuracy as examples. Those are not all appropriate for threshold-free anomaly ranking. If a binary operating threshold is introduced for the inspection view, threshold-dependent measures such as Dice/IoU, precision, recall, and false-alarm rate should be reported at a threshold selected without using defective test labels.

### 5.3 Seeds and statistical analysis

Variants A, C, and D will be evaluated with seeds 42, 43, and 44. Variant B may be run with seed 42 as a single-seed enhancement check if compute is limited, and that limitation must be labeled wherever B appears. Seed variation mainly reflects coreset/projection randomness because the backbone is frozen and training is normal-only memory-bank construction.

Analysis will report:

- mean ± standard deviation across seeds for category-averaged metrics;
- object, texture, and all-category scopes;
- per-category deltas versus A;
- paired Wilcoxon signed-rank tests across the 15 categories; and
- explicit caveats that 15 benchmark categories are not independent random samples and that multiple-comparison correction is not applied unless added before submission.

### 5.4 Error analysis and visual comparison

Error analysis will identify categories with the largest gains and regressions, compare object versus texture behavior, and inspect representative successes and failures. Hypotheses will be tied to defect size, texture stochasticity, benign speckles/lettering, specular highlights, and global structural displacement. Qualitative figures must show failures as well as successes.

### 5.5 Reproducibility protocol

All paths, hyperparameters, preprocessing settings, and variants are centralized in `configs/config.yaml`. Seeds are fixed, data order is deterministic for evaluation, and the environment/hardware are recorded in `docs/reproducibility.md`. The recorded reference environment is Windows 10/11, Python 3.11.7, and an NVIDIA Quadro RTX 3000 with 6 GB VRAM. Dataset files and model weights remain outside Git because of licensing and size.

---

## 6. Expected Results and Discussion Criteria

The project will be considered technically successful if:

1. all 15 categories run end to end from documented commands;
2. baseline and ablation results are complete and traceable to CSV outputs;
3. the best variant is identified without hiding negative enhancement effects;
4. localization quality is demonstrated visually and with PRO/pixel AUROC;
5. runtime and memory are reported honestly; and
6. the holographic-style view correctly aligns product, heatmap, peak/box, score, and decision.

Discussion will address strengths, limitations, category-specific behavior, cost–accuracy trade-offs, and whether enhancement is recommended. A result in which raw high-resolution input beats enhancement is still a valid scientific contribution because it prevents an unnecessary preprocessing step.

---

## 7. Potential for Publication

### 7.1 Suggested venues

With substantial extension and validation, suitable target venue types include:

- IEEE Access or another IEEE journal with applied computer-vision scope;
- Springer journals in image processing, machine vision, or intelligent manufacturing;
- conferences/workshops on industrial inspection, anomaly detection, or applied deep learning; and
- regional/national engineering research conferences as an intermediate step.

Venue selection must be confirmed against current scope, article-processing charges, indexing, and submission deadlines at the time of submission. No venue acceptance is implied by this proposal.

### 7.2 Extensions required for publishable quality

- Compare against additional strong methods under one identical protocol.
- Add a second dataset or a locally collected product dataset.
- Study threshold calibration and false-alarm cost on held-out normal data.
- Evaluate robustness to lighting, pose, blur, noise, and camera shift.
- Test adaptive/category-aware enhancement instead of one fixed enhancement for all textures.
- Reduce memory-bank/search cost and measure end-to-end latency including visualization.
- Validate the holographic-style interface with users and, if hardware becomes available, an AR/transparent-display prototype.
- Release a clean reproducibility package with environment locking and result fingerprints.

---

## 8. Work Plan and Deliverables

### 8.1 Work plan

| Phase | Work | Output |
|---|---|---|
| 1 | Literature review and problem framing | Related-work notes and references |
| 2 | Dataset download, verification, EDA | Dataset statistics and sample figures |
| 3 | PatchCore baseline implementation | Baseline CSV, maps, qualitative figures |
| 4 | Enhancement and resolution ablation | Four-variant results |
| 5 | Multi-seed and statistical analysis | Summary tables, deltas, Wilcoxon tests |
| 6 | Holographic-style inspection view | Demo screenshots/video placeholder |
| 7 | Paper, proposal, slides, documentation | Final submission package |

**Deadline:** [CONFIRM DEADLINE — the brief shows 11-12-2026; confirm whether this was the proposal deadline, final deadline, or an extended date.]

### 8.2 Deliverables

1. Research proposal in PDF format.
2. Final research paper in IEEE/Springer format.
3. Source code and documentation.
4. Presentation slides.
5. Dataset description and reproducibility notes.
6. Result CSVs, figures, and qualitative anomaly maps generated by the pipeline.
7. Holographic-style inspection-view demonstration assets.

---

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Enhancement amplifies normal texture | Fixed ablation; recommend raw input if evidence favors it |
| High resolution increases latency/memory | Report fit/inference/GPU cost; chunked nearest-neighbor search; 10% coreset |
| Category-specific failures are hidden by averages | Per-category tables, object/texture scopes, failure figures |
| Test-set tuning inflates results | Fixed config; no per-category selection; document protocol |
| Dataset licensing prevents redistribution | Download from official source; do not commit dataset |
| Holographic claim is overstated | Describe accurately as holographic-style visualization; hardware as future work |
| Team IDs are incomplete | Confirm student IDs before PDF conversion |

---

## References

References are maintained in `references.bib` and should be rendered during PDF conversion with a citation processor. Key sources are MVTec AD [@bergmann2019mvtec; @bergmann2021mvtec], SPADE [@cohen2020spade], PaDiM [@defard2021padim], STFPM [@wang2021stfpm], PatchCore [@roth2022patchcore], RD4AD [@deng2022rd4ad], Wide Residual Networks [@zagoruyko2016wide], CLAHE [@pizer1987adaptive; @zuiderveld1994clahe], and unsharp masking [@polesel2000unsharp].
