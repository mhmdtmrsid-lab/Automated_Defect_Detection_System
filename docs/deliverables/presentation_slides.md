# Presentation Slides — ELE 261

**Topic:** Automated Defect Detection in Industrial Products Using AI Models and Smart Holographic Visualization  
**Course:** ELE 261 — Image Processing  
**Lecturer:** Dr. Ahmed Magdy  
**Faculty of Engineering, New Ismailia National University**

> Conversion note: Each `## Slide N` section is one slide. “On-slide content” is what should appear visually. “Speaker notes” should be pasted into PowerPoint/Google Slides presenter notes, not shown on the slide. Replace all bracketed placeholders before presenting.

---

## Slide 1 — Title

### On-slide content

**Automated Defect Detection in Industrial Products**  
**Using AI Models and Smart Holographic Visualization**

ELE 261 — Image Processing  
Faculty of Engineering, New Ismailia National University  
Lecturer: Dr. Ahmed Magdy

Team: Mohamed Tamer Saied, Mohamed Hamed Mostafa Khater, Ahmed Mohamed Ahmed Mohamed Ahmed, Abd Wahab Reda Sayed, Mohamed Hani Monir Ali

Visual: one strong product + anomaly-heatmap image, preferably from `outputs/figures/ablation/qualitative_a_vs_d.png` or a clean baseline qualitative figure.

### Speaker notes

Introduce the team and the question: can we detect and localize industrial defects when training data contain only good products, and do classical enhancement and higher resolution actually help a modern deep-feature method? Preview the honest headline: high resolution helps; fixed enhancement does not.

Team roles: Mohamed Tamer Saied — baseline PatchCore implementation and comparisons/benchmarking; Mohamed Hamed Mostafa Khater — dataset preparation, EDA, and preprocessing; Ahmed Mohamed Ahmed Mohamed Ahmed — evaluation, visualization, error analysis, and presentation slides; Abd Wahab Reda Sayed — system integration and Smart Holographic layer; Mohamed Hani Monir Ali — literature review and research paper writing.

---

## Slide 2 — Problem and Motivation

### On-slide content

- Defects are rare, diverse, and often unseen during training.
- Manual inspection is slow and subjective.
- Supervised classifiers need labeled examples of every defect type.
- Industry needs **detection + localization + operator-verifiable evidence**.

Visual: small defect examples from `outputs/figures/sample_grid.png`.

### Speaker notes

Explain the one-class setting. We learn what normal looks like from defect-free images. A score alone is not enough; the operator must see where the suspected defect is. Mention examples such as cracks, scratches, contamination, missing/displaced parts, and texture faults.

---

## Slide 3 — Research Gap and Questions

### On-slide content

**Does classical enhancement help frozen deep features?**  
**Does higher resolution help enough to justify its cost?**

- RQ1: CLAHE + unsharp masking at fixed resolution?
- RQ2: 224 → 336 crop without enhancement?
- RQ3: Do enhancement and resolution combine?
- RQ4: Which categories gain or regress?
- RQ5: How should evidence be shown to an operator?

### Speaker notes

Stress that enhancement looks better to humans but may shift normal textures away from ImageNet feature distribution. The project tests the assumption instead of applying enhancement blindly. The factorial design separates the two effects.

---

## Slide 4 — Literature and Benchmark Context

### On-slide content

| Method | Image AUROC | Pixel AUROC | PRO |
|---|---:|---:|---:|
| SPADE | 0.855 | 0.960 | 0.917 |
| PaDiM | 0.953 | 0.975 | 0.921 |
| STFPM | 0.955 | 0.970 | 0.921 |
| RD4AD | 0.985 | 0.978 | 0.939 |
| PatchCore 10% | 0.990 | 0.981 | 0.935 |

Published results, different protocols — context only.

### Speaker notes

Summarize method families: correspondence/memory bank, Gaussian patch modeling, student–teacher, and reverse distillation. PatchCore is selected because it is strong, needs no defective training images, and localizes directly. Warn that published numbers use different protocols and are not a direct ranking against our implementation.

---

## Slide 5 — Dataset: MVTec AD

### On-slide content

- 15 categories: 10 objects + 5 textures
- 3,629 defect-free training images
- 1,725 test images: 467 good + 1,258 defective
- 5,354 images total; 73 defect types
- Pixel-precise masks for defective test images
- Mean defect area: 0.335% (screw) to 14.489% (metal_nut)

Visual: `outputs/figures/sample_grid.png` and/or `outputs/figures/class_balance.png`.

### Speaker notes

Explain why MVTec AD fits: normal-only training, industrial categories, object and texture defects, and ground-truth masks. Mention CC BY-NC-SA 4.0 licensing and that the dataset is not redistributed in the repo. Defect-size variation motivates PRO in addition to pixel AUROC.

---

## Slide 6 — Method Pipeline

### On-slide content

```text
Product image
  -> optional CLAHE + unsharp masking
  -> resize / crop / normalize
  -> frozen WideResNet-50 layer2 + layer3
  -> patch embeddings
  -> nearest nominal patch in coreset memory bank
  -> anomaly map + image score
  -> holographic-style inspection view
```

Key settings: 10% coreset, 1024-D embeddings, Gaussian sigma 4.0.

### Speaker notes

Walk through the pipeline left to right. A separate memory bank is built per category from good images only. A test patch is anomalous when no similar normal patch exists. The map maximum is the image score in this implementation. Be precise: this is PatchCore-style, not a claim of exact reproduction of the original authors' code.

---

## Slide 7 — Enhancement and Resolution Ablation

### On-slide content

| Variant | Enhancement | Crop |
|---|---|---:|
| A_baseline | No | 224 × 224 |
| B_enhance | CLAHE + unsharp | 224 × 224 |
| C_highres | No | 336 × 336 |
| D_proposed | CLAHE + unsharp | 336 × 336 |

CLAHE: LAB L-channel, clip 2.0, tiles 8 × 8  
Unsharp: sigma 1.0, amount 0.5

Visual: `outputs/figures/ablation/enhancement_before_after.png`.

### Speaker notes

Explain the 2 × 2 design. B−A isolates enhancement at 224; C−A isolates resolution; D−C tests enhancement at 336; D−A is the combined effect. Hyperparameters are fixed for all categories; no per-category tuning on the test set.

---

## Slide 8 — Smart Holographic-Style Inspection Layer

### On-slide content

One operator view:

- product image
- aligned anomaly heatmap
- peak / bounding box
- anomaly score
- category + variant
- accept / review / reject decision

**Holographic-style visualization — not claimed holographic hardware.**

Visual: [INSERT DEMO SCREENSHOT WHEN AVAILABLE].

### Speaker notes

Describe the interface honestly. It uses layered panels, glow/depth cues, and floating annotations to present evidence like a smart holographic inspection station. The detection evidence is the heatmap and score. True AR/transparent/holographic display integration is future work after calibration and user testing. Mention that a binary decision needs a threshold policy selected without defective test labels.

---

## Slide 9 — Evaluation Protocol

### On-slide content

- Metrics: image AUROC, pixel AUROC, PRO (FPR ≤ 0.30)
- A/C/D: seeds 42, 43, 44
- B: seed 42 only (†)
- Scopes: all categories, objects, textures
- Paired Wilcoxon tests across 15 categories
- Runtime + peak GPU memory recorded
- Hardware: Quadro RTX 3000, 6 GB

### Speaker notes

Explain each metric briefly. PRO is region-level localization and is less dominated by large defects than pixel AUROC. Seed variation mainly reflects coreset/projection randomness because the backbone is frozen. B must always be labeled single-seed.

---

## Slide 10 — Main Results

### On-slide content

| Variant | Image AUROC | Pixel AUROC | PRO |
|---|---:|---:|---:|
| A_baseline | 0.9885 | 0.9788 | 0.9095 |
| B_enhance† | 0.9859 | 0.9763 | 0.9025 |
| **C_highres** | **0.9918** | **0.9811** | **0.9389** |
| D_proposed | 0.9902 | 0.9792 | 0.9340 |

**C_highres is best overall. Enhancement alone hurts.**

### Speaker notes

Give the headline without hiding the negative result. D beats A, especially PRO, but D is still below C. Therefore the D gain is driven by resolution, while enhancement imposes a penalty. B is single-seed, so its evidence is weaker, but it agrees with D-versus-C.

---

## Slide 11 — Where Resolution Helps

### On-slide content

Largest C-vs-A PRO gains:

- wood +0.0655
- toothbrush +0.0515
- grid +0.0508
- tile +0.0426
- capsule +0.0404
- zipper +0.0346
- screw +0.0292

336 crop: 42 × 42 patches vs 28 × 28 = 2.25× patch density.

Visual: `outputs/figures/paper/pro_multiseed_a_c_d.png`.

### Speaker notes

Connect gains to small/local defects and fine texture structure. Texture PRO rises from 0.8824 for A to 0.9234 for C. Mention the nuance that object pixel AUROC is 0.9837 for A versus 0.9831 for C, so resolution is best overall but not literally every scope/metric.

---

## Slide 12 — Error Analysis and Limitations

### On-slide content

Regressions / hard cases:

- transistor: global displacement; C PRO −0.0171 vs A
- pill: benign speckles/lettering; C image AUROC −0.0031 vs A
- cable: strand/color variation; C image AUROC −0.0045 vs A

Limitations: category must be known; controlled benchmark; center crop; no calibrated threshold yet; visualization not user-validated.

Visual: `outputs/figures/paper/failure_cases_highres.png`.

### Speaker notes

Show failures, not only successes. Higher resolution can reduce effective global context for displaced components and can make benign local variation more prominent. Statistical caveat: 15 categories are not independent samples and multiple comparisons are not corrected. Timing values are pipeline measurements and need a clean protocol for deployment claims.

---

## Slide 13 — Cost, Recommendation, and Publication Path

### On-slide content

Recorded cost A → C:

- fit: 36.90 → 67.79 s/category
- inference: 128.99 → 176.95 ms/image
- peak GPU: 1962.0 → 2098.2 MB

**Recommendation:** deploy C_highres for detection; use enhancement only for viewing/future adaptive study.

Next: threshold calibration, second dataset, robustness, identical-protocol baselines, AR/holographic display prototype.

### Speaker notes

Frame the trade-off: C costs more time but remains within 6 GB GPU memory in the recorded environment. Publication requires more than the course benchmark: another dataset, calibrated operating point, robustness tests, stronger identical-protocol comparisons, and user validation of the interface.

---

## Slide 14 — Conclusion and Questions

### On-slide content

- PatchCore-style memory bank detects and localizes without defective training data.
- **336 × 336 raw input is best overall:** 0.9918 / 0.9811 / 0.9389.
- Fixed CLAHE + unsharp masking does not help aggregate detection.
- Holographic-style layer presents product, heatmap, peak/box, score, and decision.
- Future: calibrated threshold + real AR/holographic display integration.

**Thank you — Questions?**

Team: Mohamed Tamer Saied, Mohamed Hamed Mostafa Khater, Ahmed Mohamed Ahmed Mohamed Ahmed, Abd Wahab Reda Sayed, Mohamed Hani Monir Ali

### Speaker notes

Close with the evidence-based recommendation, not the original hope. If asked why D is called proposed but C is recommended, answer directly: D was the combined hypothesis; the factorial experiment showed resolution helped and enhancement hurt, so recommending C is the scientific result.

---

## Appendix Slide A — Statistical Tests

### On-slide content

| Comparison | Metric | Mean Δ | p-value |
|---|---|---:|---:|
| C vs A | Image AUROC | +0.0033 | 0.026855 |
| C vs A | Pixel AUROC | +0.0023 | 0.055359 |
| C vs A | PRO | +0.0293 | 0.000427 |
| D vs A | Image AUROC | +0.0018 | 0.266113 |
| D vs A | Pixel AUROC | +0.0004 | 0.280337 |
| D vs A | PRO | +0.0245 | 0.000854 |

### Speaker notes

Use only if asked. PRO gains are the clearest. D-versus-A AUROC gains are not statistically significant in this 15-category paired test. Do not overclaim p-values.

## Appendix Slide B — Reproducibility

### On-slide content

- Config: `configs/config.yaml`
- Results: `outputs/results/*.csv`
- Figures: `outputs/figures/`
- Notes: `docs/reproducibility.md`
- Dataset: official MVTec AD download, CC BY-NC-SA 4.0
- Seeds: A/C/D 42/43/44; B 42 only

### Speaker notes

Use if asked how to rerun. Mention expected GPU runtimes from the reproducibility notes and that dataset/model files are not committed. [ADD REPOSITORY URL / COMMIT HASH BEFORE PRESENTING.]
