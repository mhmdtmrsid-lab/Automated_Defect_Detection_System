# Automated Defect Detection in Industrial Products

Research-oriented mini project for **Image Processing (ELE 261)** investigating automated surface and structural defect detection in industrial products using AI models, benchmarked on the **MVTec AD** dataset.

## Team

- **Member 1:** *(TBD — see `docs/team_roles.md`)*
- **Member 2:** *(TBD)*
- **Member 3:** *(TBD)*
- **Member 4:** *(TBD)*
- **Member 5:** *(TBD)*

## Setup Instructions (Windows PowerShell)

1. Clone the repository and navigate to the project root:
   ```powershell
   git clone <REPO_URL>
   cd Automated_Defect_Detection_System
   ```

2. Create and activate the Python virtual environment (Python 3.11 recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   > If PowerShell blocks script execution, run once:
   > `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

3. Upgrade `pip` and install pinned dependencies (includes PyTorch CUDA `cu126` wheels):
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Verify your environment and GPU setup:
   ```powershell
   python scripts/check_env.py
   ```

## How to Run

- Environment smoke test:
  ```powershell
  python scripts/check_env.py
  ```
- Training, evaluation, and visualization scripts will be added under `scripts/` and `src/` in upcoming phases, configured via `configs/config.yaml`.

## Baseline

The baseline model is **PatchCore** (`wide_resnet50_2` pretrained on ImageNet, `layer2` + `layer3` features, 10% greedy coreset subsampling, `sigma=4` Gaussian smoothing), configured in `configs/config.yaml`.

To reproduce the baseline results across all 15 MVTec AD categories:

```powershell
.\.venv\Scripts\Activate.ps1
python tests/test_metrics.py
python scripts/run_baseline.py
```

Outputs are written to `outputs/results/baseline_patchcore.csv`, `outputs/figures/baseline/`, and `outputs/results/baseline_maps/` (gitignored).

## Proposed Method and Ablation

We evaluate a 4-variant factorial ablation built on the frozen PatchCore core (`configs/config.yaml` under `experiments`):
- `A_baseline`: no enhancement, `resize 256 -> crop 224`
- `B_enhance`: LAB CLAHE (`clip_limit=2.0`, `tile_grid_size=(8, 8)`) + unsharp masking (`sigma=1.0`, `amount=0.5`), `resize 256 -> crop 224`
- `C_highres`: no enhancement, `resize 384 -> crop 336`
- `D_proposed`: LAB CLAHE + unsharp masking, `resize 384 -> crop 336`

To reproduce the full 15-category ablation study and generate summary tables and figures:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_experiments.py
python scripts/analyze_ablation.py
```

Outputs are saved to `outputs/results/ablation_all.csv`, `outputs/results/ablation_summary.csv`, `outputs/results/per_category_delta.csv`, `outputs/figures/ablation/`, and `docs/error_analysis.md`.

## Results & Full Reproduction

Multi-seed summary across all 15 MVTec AD categories (seeds `42, 43, 44` for A, C, D; seed `42` for B; hardware: NVIDIA Quadro RTX 3000 6 GB):

| Variant | Config | Image AUROC | Pixel AUROC | PRO | Fit (s/cat) | Infer (ms/img) | Peak GPU (MB) |
| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |
| `A_baseline` | 224, raw | 0.9885 ± 0.0003 | 0.9788 ± 0.0001 | 0.9095 ± 0.0003 | 36.90 | 128.99 | 1962.0 |
| `B_enhance`† | 224, CLAHE+USM | 0.9859 | 0.9763 | 0.9025 | 31.11 | 137.47 | 1091.6 |
| **`C_highres`** | **336, raw** | **0.9918 ± 0.0001** | **0.9811 ± 0.0000** | **0.9389 ± 0.0003** | **67.79** | **176.95** | **2098.2** |
| `D_proposed` | 336, CLAHE+USM | 0.9902 ± 0.0002 | 0.9792 ± 0.0001 | 0.9340 ± 0.0001 | 70.82 | 173.67 | 2098.2 |

To reproduce the complete pipeline end to end (Windows or Linux/Colab) and regenerate LaTeX tables and 300 DPI paper figures:

```powershell
# Full pipeline (see docs/reproducibility.md for per-step runtimes)
.\scripts\reproduce_all.ps1

# Multi-seed + paper tables/figures only:
python scripts/run_experiments.py --variants A_baseline C_highres D_proposed --seeds 42 43 44
python scripts/generate_paper_assets.py
```

See [docs/reproducibility.md](docs/reproducibility.md), [docs/error_analysis.md](docs/error_analysis.md), [docs/figure_captions.md](docs/figure_captions.md), and `docs/paper_tables/`.

## Folder Overview

```text
Automated_Defect_Detection_System/
├── configs/             # YAML configuration files (seeds, paths, hyperparameters)
├── data/                # Local dataset directory (gitignored except data/README.md)
├── docs/                # Decision log and team role assignments
├── notebooks/           # Exploratory data analysis and prototyping notebooks
├── outputs/
│   ├── figures/         # Generated plots and visual comparisons
│   └── results/         # Quantitative metrics and evaluation tables
├── scripts/             # Runnable entry-point scripts (e.g., check_env.py)
├── src/
│   ├── data/            # Dataset loaders and transforms
│   ├── evaluation/      # Metrics (AUROC, F1, PRO, etc.)
│   ├── models/          # Baseline and proposed defect detection models
│   ├── preprocessing/   # Image preprocessing pipelines
│   ├── utils/           # Reproducibility (seed.py) and config loading (config.py)
│   └── visualization/   # Heatmaps, overlays, and result plots
├── .gitignore
├── CONTRIBUTING.md
├── README.md
└── requirements.txt
```

## Git Workflow

Follow these rules to keep collaboration clean across all 5 team members:

1. **Pull before you start:** Always sync `main` before creating a new branch (`git checkout main; git pull origin main`).
2. **One branch per feature:** Never work directly on `main`. Branch from `main` using `feature/<name>` (or `docs/<name>` for paper/docs).
3. **Commit small and often:** Write clear, focused commits following `<type>: <short message>`.
4. **Open a Pull Request into `main`:** All changes must go through a PR with at least 1 teammate review.
5. **Never push directly to `main`.**
6. **Never commit datasets or model weights:** Keep `data/*` (except `data/README.md`), `.venv/`, and `*.pt`/`*.pth`/`*.ckpt` untracked.
