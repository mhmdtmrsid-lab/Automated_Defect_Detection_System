# Automated Defect Detection in Industrial Products

Research-oriented mini project for **Image Processing (ELE 261)** investigating automated surface and structural defect detection in industrial products using AI models, benchmarked on the **MVTec AD** dataset.

## Team

- Mohamed Tamer Saied — Baseline PatchCore implementation and comparisons/benchmarking
- Mohamed Hamed Mostafa Khater — Dataset preparation, EDA, and preprocessing
- Ahmed Mohamed Ahmed Mohamed Ahmed — Evaluation, visualization, error analysis, and presentation slides
- Abd Wahab Reda Sayed — System integration and Smart Holographic layer
- Mohamed Hani Monir Ali — Literature review and research paper writing

See `docs/team_roles.md` for the team's role areas.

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

### One-click inspection app (Windows)

After the one-time setup above and placing MVTec AD under `data/mvtec_ad/`,
just **double-click `run_demo.bat`** in the project root. No PowerShell
commands are needed for everyday runs. It will:

1. Use `.venv\Scripts\python.exe` when present (otherwise `python`).
2. Fit + calibrate the `bottle` / `C_highres` checkpoint **only on the
   first run** (a few minutes); later runs reuse
   `outputs/checkpoints/bottle_C_highres_seed42/` and skip fitting.
3. Predict the default sample image
   (`data/mvtec_ad/bottle/test/broken_large/000.png`), copy the outputs to
   `demo/sample/`, start a local server, and open the Smart Holographic
   viewer in your browser with the result already loaded.
4. Keep serving until you press **Ctrl+C** in the demo window.

In the browser app you can:

- **Upload & inspect** any JPG/PNG/BMP/WebP image — single or batch
  (up to 20) — or capture a camera snapshot, choosing any of the 15
  MVTec AD categories and any ablation variant. Accuracy is best when
  the product, framing, and background resemble that category's
  training images.
- **Custom Product mode:** name a new product and upload good/reference
  photos of it (at least 10, 30+ recommended). They are saved under
  `data/custom/<name>/train/good/`, a checkpoint is fitted + calibrated,
  and the product appears in the Category list for future inspections.
- **Model management:** checkpoint status (threshold, fingerprint,
  memory-bank shape) with Fit/Refit buttons. Fitting/prediction run as
  background jobs with live status and log tail; a category/variant is
  auto-fitted on first inspection.
- **Dataset samples:** browse test images per category/defect type and
  inspect one with a click.
- **History & dashboard:** every inspection is recorded in
  `outputs/app_history.json` (uploads in `outputs/uploads/`, outputs in
  `outputs/predictions/`), with filters, click-to-reload, delete, CSV
  export, and dashboard cards (totals, good/defective, defective rate,
  average score, per-category bars).
- **Reports:** download `result.json`, `overlay.png`, or a
  self-contained HTML inspection report.

The server binds to `127.0.0.1` only — uploads and history never leave
this machine. Stop it with **Ctrl+C** in the demo window (or close the
window).

Launcher options: `--category`, `--variant`, `--image`, `--checkpoint`,
`--port`, `--refit`, `--no-open`, `--no-serve`. The same launcher works
from a terminal on any OS: `python scripts/run_demo.py`.

### Manual commands

- Environment smoke test:
  ```powershell
  python scripts/check_env.py
  ```
- Unit tests: `python -m unittest discover -s tests`
- Fit one category, predict one image, and open the holographic viewer:
  see [Single-Category Fit, Inference & Holographic Viewer](#single-category-fit-inference--holographic-viewer) below.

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

## Single-Category Fit, Inference & Holographic Viewer

Fit PatchCore for one category/variant and save a checkpoint. With
`--calibrate`, an image-score threshold is estimated from a deterministic
held-out split of `train/good` (temporary fit on the rest, threshold at the
configured percentile of held-out good scores), then the final model is
refitted on all of `train/good`:

```powershell
python scripts/fit_category.py --category bottle --variant C_highres --calibrate
# options: --config, --seed, --out-dir, --calibration-fraction (0.2),
#          --threshold-percentile (99), --device, --batch-size
```

A checkpoint is a directory (default
`outputs/checkpoints/<category>_<variant>_seed<seed>/`) containing exactly
two pickle-free files:

- `memory_bank.npy` — coreset memory bank (plain NumPy array).
- `metadata.json` — format version, category, variant, seed, model and
  preprocessing settings, calibrated `threshold` (or `null`), calibration
  details, the run fingerprint the bank was created from, and the bank
  shape/dtype. Loading validates all of these against the bank.

Run single-image inference from a checkpoint:

```powershell
python scripts/predict.py `
    --checkpoint outputs/checkpoints/bottle_C_highres_seed42 `
    --image data/mvtec_ad/bottle/test/broken_large/000.png
# options: --out-dir, --pixel-threshold, --device
```

Outputs (default `outputs/predictions/<category>_<image-stem>/`):
`original.png` (aligned resized+cropped input), `heatmap.png`,
`overlay.png`, `anomaly_map.npy`, and `result.json` / `demo.json` with
category, score, threshold, decision (`defective` when score > threshold,
`good` when score <= threshold, `unknown` without a threshold), peak
location, and the bounding box of pixels at/above the pixel threshold
(default: the image threshold, else 75% of the peak score).

Open the **Smart Holographic Inspection Viewer** by double-clicking
`demo/index.html` (or serving the repo root, e.g.
`python -m http.server 8000`, then visiting `http://localhost:8000/demo/`),
and load `original.png`, `overlay.png`, and `result.json` — or drag & drop
all three onto the stage. It is a holographic-style *visualization layer*
for the results, not physical holography hardware. See
[demo/README.md](demo/README.md) for exact usage.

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
