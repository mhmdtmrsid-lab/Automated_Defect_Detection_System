<#
.SYNOPSIS
End-to-end reproducibility pipeline for Automated Defect Detection (MVTec AD).

.DESCRIPTION
Runs environment check, dataset stats, PatchCore baseline, 4-variant ablation,
3-seed robustness experiments, analysis, and LaTeX/figure generation in order.
Designed for Windows PowerShell with an activated .venv on a 6 GB GPU.
#>

$ErrorActionPreference = "Stop"

Write-Host "=== Step 1/7: Environment smoke test (~5s) ==="
python "scripts/check_env.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 2/7: Unit tests (~1s) ==="
python "tests/test_metrics.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 3/7: MVTec AD dataset statistics (~25s) ==="
python "scripts/dataset_stats.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 4/7: PatchCore baseline on all 15 categories (~12-20 min on Quadro RTX 3000) ==="
python "scripts/run_baseline.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 5/7: 4-variant single-seed ablation (seed 42, ~60-70 min) ==="
python "scripts/run_experiments.py" --variants A_baseline B_enhance C_highres D_proposed --seeds 42
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 6/7: Multi-seed robustness (seeds 42, 43, 44 for A, C, D, ~110 min) ==="
python "scripts/run_experiments.py" --variants A_baseline C_highres D_proposed --seeds 42 43 44
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Step 7/7: Analysis, statistical tests, LaTeX tables, and paper figures (~30s) ==="
python "scripts/analyze_ablation.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python "scripts/generate_paper_assets.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Full reproduction pipeline finished successfully ==="
