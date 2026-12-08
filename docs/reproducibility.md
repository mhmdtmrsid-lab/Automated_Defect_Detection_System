# Reproducibility Guide

This document records the exact software/hardware environment, dataset expectations, commands, expected runtimes, and known sources of nondeterminism for reproducing all results in this repository.

---

## 1. Verified Hardware & Software Environment

- **OS:** Windows 10/11 (PowerShell 5.1) — also compatible with Linux/Colab via `scripts/reproduce_all.sh`
- **GPU:** NVIDIA **Quadro RTX 3000** (6.00 GB VRAM), Driver `580.92` (`CUDA 13.0` driver interface)
- **Python:** `3.11.7`
- **Pinned Key Dependencies** (full list in `requirements.txt`):
  - `torch==2.14.1+cu126`
  - `torchvision==0.29.1+cu126`
  - `opencv-python==5.1.0.95`
  - `numpy==2.4.6`
  - `scipy==1.17.1`
  - `scikit-learn==1.9.1`
  - `scikit-image==0.26.0`
  - `pillow==13.0.0`
  - `matplotlib==3.11.2`
  - `pandas==3.1.2`
  - `PyYAML==6.0.4`
  - `timm==1.0.31`

---

## 2. Dataset Source, License, and Expected Layout

> **Note:** MVTec AD dataset files are **not** included in this repository due to licensing restrictions (**CC BY-NC-SA 4.0**). You must accept the license terms and download the dataset manually from the official MVTec website.

Extract MVTec AD into `data/mvtec_ad/` so the layout matches:

```text
data/
├── README.md
└── mvtec_ad/
    ├── license.txt
    ├── readme.txt
    └── <category>/          # 15 categories: bottle, cable, capsule, carpet, grid,
        ├── train/good/      # hazelnut, leather, metal_nut, pill, screw, tile,
        ├── test/<type>/     # toothbrush, transistor, wood, zipper
        └── ground_truth/<defect_type>/*_mask.png
```

---

## 3. Configuration & Random Seeds

- All paths, hyperparameters, preprocessing settings, and fixed ablation variants (`A_baseline`, `B_enhance`, `C_highres`, `D_proposed`) are defined in `configs/config.yaml`.
- **Single-seed ablation:** `seed: 42`
- **Multi-seed robustness:** `seeds: [42, 43, 44]` for `A_baseline`, `C_highres`, and `D_proposed`.
- `src/utils/seed.py` fixes `PYTHONHASHSEED`, Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic = True`, and `cudnn.benchmark = False`. `DataLoader` workers use a seeded `torch.Generator` and deterministic worker seeding.

---

## 4. Step-by-Step Execution & Expected Runtime (Quadro RTX 3000 6 GB)

Activate `.venv` first (`.\.venv\Scripts\Activate.ps1`), or run the master scripts `scripts/reproduce_all.ps1` (Windows) / `scripts/reproduce_all.sh` (Linux/Colab):

| Step | Command | Expected Runtime |
| --- | --- | --- |
| 1. Environment check | `python scripts/check_env.py` | ~5s |
| 2. Metrics unit tests | `python tests/test_metrics.py` | <1s |
| 3. Dataset statistics | `python scripts/dataset_stats.py` | ~22s |
| 4. PatchCore baseline (`A_baseline`, seed 42) | `python scripts/run_baseline.py` | ~12–21 min |
| 5. 4-variant ablation (`A, B, C, D`, seed 42) | `python scripts/run_experiments.py --variants A_baseline B_enhance C_highres D_proposed --seeds 42` | ~70 min *(~50 min if `A` is reused)* |
| 6. Multi-seed robustness (`A, C, D`, seeds 42, 43, 44) | `python scripts/run_experiments.py --variants A_baseline C_highres D_proposed --seeds 42 43 44` | ~138 min *(with seed 42 reused)* |
| 7. Analysis, LaTeX tables & paper figures | `python scripts/analyze_ablation.py` & `python scripts/generate_paper_assets.py` | ~40s |

---

## 5. Known Sources of Nondeterminism

Even with fixed seeds (`42, 43, 44`), minor floating-point variations (typically `< 1e-4` in AUROC/PRO) can arise across different hardware or software stacks due to:
1. Non-atomic GPU reductions in CUDA `adaptive_avg_pool1d`, `interpolate(bilinear)`, and `torch.cdist`.
2. Minor numerical differences across CUDA / cuDNN / PyTorch / OpenCV / Pillow builds.
3. Exact tie-breaking order in `torch.argmax` during greedy k-center coreset selection if underlying floating-point sums differ by `1 ULP`.

Our 3-seed evaluation across seeds `42`, `43`, and `44` shows seed-to-seed standard deviation on aggregate `all`-category means is `<= 0.0003` for Image AUROC, `<= 0.0001` for Pixel AUROC, and `<= 0.0003` for PRO.
