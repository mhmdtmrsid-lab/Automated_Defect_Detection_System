"""Verify consistency between CSV experiment outputs and LaTeX tables/papers."""

import re
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _check_present(text: str, needle: str, label: str, errors: List[str], checks: List[str]) -> None:
    """Record whether an expected formatted numeric string is present in LaTeX text."""
    if needle in text:
        checks.append(f"OK   {label}: found '{needle}'")
    else:
        errors.append(f"FAIL {label}: missing '{needle}'")


def check_table_main_results(
    tex: str, ms_sum: pd.DataFrame, ab_sum: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Verify all 4 variants x 3 scopes x 3 metrics in table_main_results.tex."""
    checks: List[str] = []
    errors: List[str] = []

    for scope in ["all", "object", "texture"]:
        for var in ["A_baseline", "C_highres", "D_proposed"]:
            row = ms_sum[(ms_sum["scope"] == scope) & (ms_sum["variant"] == var)].iloc[0]
            for m in ["image_auroc", "pixel_auroc", "pro"]:
                expected = f"{float(row[f'{m}_mean']):.4f}$\\pm${float(row[f'{m}_std']):.4f}"
                _check_present(tex, expected, f"main_table[{scope},{var},{m}]", errors, checks)

        b_row = ab_sum[(ab_sum["scope"] == scope) & (ab_sum["variant"] == "B_enhance")].iloc[0]
        for m in ["image_auroc", "pixel_auroc", "pro"]:
            expected = f"{float(b_row[m]):.4f}"
            _check_present(tex, expected, f"main_table[{scope},B_enhance,{m}]", errors, checks)

    return checks, errors


def check_table_per_category(
    tex: str, cat_ms: pd.DataFrame, ms_sum: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Verify all 15 categories and 3 summary rows in table_per_category.tex."""
    checks: List[str] = []
    errors: List[str] = []

    for _, row in cat_ms.iterrows():
        cat = str(row["category"])
        var = str(row["variant"])
        for m in ["pixel_auroc", "pro"]:
            expected = f"{float(row[f'{m}_mean']):.4f}$\\pm${float(row[f'{m}_std']):.4f}"
            _check_present(tex, expected, f"per_cat[{cat},{var},{m}]", errors, checks)

    for scope in ["object", "texture", "all"]:
        for var in ["A_baseline", "C_highres", "D_proposed"]:
            row = ms_sum[(ms_sum["scope"] == scope) & (ms_sum["variant"] == var)].iloc[0]
            for m in ["pixel_auroc", "pro"]:
                expected = f"{float(row[f'{m}_mean']):.4f}$\\pm${float(row[f'{m}_std']):.4f}"
                _check_present(tex, expected, f"per_cat_mean[{scope},{var},{m}]", errors, checks)

    return checks, errors


def check_table_efficiency(
    tex: str, ms_sum: pd.DataFrame, ab_sum: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Verify fit time, inference latency, and peak GPU memory in table_efficiency.tex."""
    checks: List[str] = []
    errors: List[str] = []

    for var in ["A_baseline", "C_highres", "D_proposed"]:
        row = ms_sum[(ms_sum["scope"] == "all") & (ms_sum["variant"] == var)].iloc[0]
        _check_present(tex, f"{float(row['fit_time_s_mean']):.2f}", f"eff[{var},fit]", errors, checks)
        _check_present(tex, f"{float(row['infer_ms_per_img_mean']):.2f}", f"eff[{var},infer]", errors, checks)
        _check_present(tex, f"{float(row['max_peak_gpu_mb']):.1f}", f"eff[{var},gpu]", errors, checks)

    b_row = ab_sum[(ab_sum["scope"] == "all") & (ab_sum["variant"] == "B_enhance")].iloc[0]
    _check_present(tex, f"{float(b_row['mean_fit_time_s']):.2f}", "eff[B_enhance,fit]", errors, checks)
    _check_present(tex, f"{float(b_row['mean_infer_ms_per_img']):.2f}", "eff[B_enhance,infer]", errors, checks)
    _check_present(tex, f"{float(b_row['max_peak_gpu_mb']):.1f}", "eff[B_enhance,gpu]", errors, checks)

    return checks, errors


def check_prose_tex(
    path: Path, ms_sum: pd.DataFrame, ab_sum: pd.DataFrame, stats_df: pd.DataFrame
) -> Tuple[List[str], List[str]]:
    """Check key aggregate numbers, Wilcoxon stats, and abstract length in .tex docs."""
    tex = path.read_text(encoding="utf-8")
    checks: List[str] = []
    errors: List[str] = []

    # Check aggregate 'all' means for A, C, D and B
    for var in ["A_baseline", "C_highres", "D_proposed"]:
        row = ms_sum[(ms_sum["scope"] == "all") & (ms_sum["variant"] == var)].iloc[0]
        for m in ["image_auroc", "pixel_auroc", "pro"]:
            val_str = f"{float(row[f'{m}_mean']):.4f}"
            _check_present(tex, val_str, f"{path.name}[{var},{m}]", errors, checks)

    b_all = ab_sum[(ab_sum["scope"] == "all") & (ab_sum["variant"] == "B_enhance")].iloc[0]
    for m in ["image_auroc", "pixel_auroc", "pro"]:
        _check_present(tex, f"{float(b_all[m]):.4f}", f"{path.name}[B_enhance,{m}]", errors, checks)

    # Check key Wilcoxon p-value for C vs A PRO
    c_pro_stat = stats_df[
        (stats_df["comparison"] == "C_highres vs A_baseline") & (stats_df["metric"] == "pro")
    ].iloc[0]
    _check_present(tex, f"{float(c_pro_stat['p_value']):.6f}", f"{path.name}[wilcoxon_C_pro_p]", errors, checks)

    # Check abstract word limit <= 200 if document has an abstract environment
    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    if abs_match:
        abs_clean = re.sub(r"\\[a-zA-Z]+(\{[^}]*\})?", " ", abs_match.group(1))
        word_count = len(re.findall(r"\b\w+\b", abs_clean))
        if word_count <= 200:
            checks.append(f"OK   {path.name}[abstract_words={word_count} <= 200]")
        else:
            errors.append(f"FAIL {path.name}[abstract_words={word_count} > 200]")

    return checks, errors


def main() -> None:
    """Run all consistency checks across CSVs, LaTeX tables, proposal, and paper."""
    results_dir = PROJECT_ROOT / "outputs" / "results"
    ms_sum = pd.read_csv(results_dir / "multiseed_summary.csv")
    ab_sum = pd.read_csv(results_dir / "ablation_summary.csv")
    cat_ms = pd.read_csv(results_dir / "per_category_multiseed.csv")
    stats_df = pd.read_csv(results_dir / "statistical_tests.csv")

    all_checks: List[str] = []
    all_errors: List[str] = []

    table_main = (PROJECT_ROOT / "docs/paper_tables/table_main_results.tex").read_text(encoding="utf-8")
    c, e = check_table_main_results(table_main, ms_sum, ab_sum)
    all_checks.extend(c)
    all_errors.extend(e)

    table_cat = (PROJECT_ROOT / "docs/paper_tables/table_per_category.tex").read_text(encoding="utf-8")
    c, e = check_table_per_category(table_cat, cat_ms, ms_sum)
    all_checks.extend(c)
    all_errors.extend(e)

    table_eff = (PROJECT_ROOT / "docs/paper_tables/table_efficiency.tex").read_text(encoding="utf-8")
    c, e = check_table_efficiency(table_eff, ms_sum, ab_sum)
    all_checks.extend(c)
    all_errors.extend(e)

    for doc_path in [
        PROJECT_ROOT / "docs/proposal/proposal.tex",
        PROJECT_ROOT / "docs/paper/paper.tex",
    ]:
        c, e = check_prose_tex(doc_path, ms_sum, ab_sum, stats_df)
        all_checks.extend(c)
        all_errors.extend(e)

    print("=== Paper & Proposal Number Consistency Report ===")
    print(f"Total checks passed: {len(all_checks)}")
    print(f"Total mismatches   : {len(all_errors)}")
    if all_errors:
        print("\nMismatches found:")
        for err in all_errors:
            print(" ", err)
        sys.exit(1)

    print("\nSample verified checks:")
    for line in all_checks[:15]:
        print(" ", line)
    print(f"  ... ({len(all_checks) - 15} more passed)")
    print("\nALL NUMBERS MATCH CSV OUTPUTS.")


if __name__ == "__main__":
    main()
