#!/usr/bin/env bash
# End-to-end reproducibility pipeline for Automated Defect Detection (MVTec AD).
# Designed for Linux / Google Colab with CUDA GPU and requirements.txt installed.

set -euo pipefail

echo "=== Step 1/7: Environment smoke test (~5s) ==="
python3 scripts/check_env.py

echo "=== Step 2/7: Unit tests (~1s) ==="
python3 tests/test_metrics.py

echo "=== Step 3/7: MVTec AD dataset statistics (~25s) ==="
python3 scripts/dataset_stats.py

echo "=== Step 4/7: PatchCore baseline on all 15 categories (~12-20 min on 6 GB GPU) ==="
python3 scripts/run_baseline.py

echo "=== Step 5/7: 4-variant single-seed ablation (seed 42, ~60-70 min) ==="
python3 scripts/run_experiments.py --variants A_baseline B_enhance C_highres D_proposed --seeds 42

echo "=== Step 6/7: Multi-seed robustness (seeds 42, 43, 44 for A, C, D, ~110 min) ==="
python3 scripts/run_experiments.py --variants A_baseline C_highres D_proposed --seeds 42 43 44

echo "=== Step 7/7: Analysis, statistical tests, LaTeX tables, and paper figures (~30s) ==="
python3 scripts/analyze_ablation.py
python3 scripts/generate_paper_assets.py

echo "=== Full reproduction pipeline finished successfully ==="
