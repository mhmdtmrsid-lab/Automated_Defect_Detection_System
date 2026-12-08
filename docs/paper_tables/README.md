# Paper LaTeX Tables

These IEEE-compatible `booktabs` tables are automatically generated from the verified CSV outputs using:

```powershell
python scripts/generate_paper_assets.py
```

Required LaTeX preamble packages: `\usepackage{booktabs}` (and `\usepackage{graphicx}` if scaling).

- `table_main_results.tex`: Summary of variants A, B, C, and D across All (15), Object (10), and Texture (5) categories (`outputs/results/multiseed_summary.csv` for A, C, D across seeds 42, 43, 44; `outputs/results/ablation_all.csv` seed 42 for B).
- `table_per_category.tex`: Per-category Pixel AUROC and PRO (3-seed mean $\pm$ std) for A, C, and D (`outputs/results/per_category_multiseed.csv`).
- `table_efficiency.tex`: Mean fit time, per-image inference latency, and maximum peak GPU memory on NVIDIA Quadro RTX 3000 (6 GB VRAM).
