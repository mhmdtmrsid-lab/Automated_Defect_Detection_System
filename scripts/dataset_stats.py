"""Compute per-category dataset statistics for MVTec AD.

Saves `outputs/results/dataset_stats.csv` and prints a summary table.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import IMAGE_EXTENSIONS, get_category_type
from src.utils.config import load_config
from src.utils.results import write_csv_atomic
from src.utils.seed import set_seed
from src.utils.validation import validate_dataset


def _list_images(directory: Path) -> List[Path]:
    """Return sorted image file paths inside a directory."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def compute_category_stats(data_dir: Path, category: str) -> Dict[str, object]:
    """Collect image counts, resolution, and defect mask coverage for one category."""
    cat_dir = data_dir / category
    train_good_paths = _list_images(cat_dir / "train" / "good")
    test_good_paths = _list_images(cat_dir / "test" / "good")

    defect_dirs = sorted(
        d for d in (cat_dir / "test").iterdir() if d.is_dir() and d.name != "good"
    )

    test_defect_paths: List[Path] = []
    defect_area_ratios: List[float] = []
    resolutions = set()

    # Check resolution of train/good and test/good samples.
    for img_path in train_good_paths + test_good_paths:
        with Image.open(img_path) as im:
            resolutions.add(f"{im.width}x{im.height}")

    for d_dir in defect_dirs:
        imgs = _list_images(d_dir)
        test_defect_paths.extend(imgs)
        for img_path in imgs:
            with Image.open(img_path) as im:
                resolutions.add(f"{im.width}x{im.height}")

            mask_path = cat_dir / "ground_truth" / d_dir.name / f"{img_path.stem}_mask.png"
            with Image.open(mask_path) as m:
                mask_arr = np.asarray(m.convert("L"))
            defect_ratio_pct = float((mask_arr > 0).mean() * 100.0)
            defect_area_ratios.append(defect_ratio_pct)

    resolution_str = ", ".join(sorted(resolutions))
    mean_defect_pct = float(np.mean(defect_area_ratios)) if defect_area_ratios else 0.0

    return {
        "category": category,
        "type": get_category_type(category),
        "train_good": len(train_good_paths),
        "test_good": len(test_good_paths),
        "test_defective": len(test_defect_paths),
        "num_defect_types": len(defect_dirs),
        "resolution": resolution_str,
        "mean_defect_area_pct": mean_defect_pct,
    }


def main() -> None:
    """Load config, compute statistics across all categories, and export CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Categories to summarize (default: all 15).")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    data_dir = Path(cfg["paths"]["data_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    categories = validate_dataset(
        data_dir, categories=args.categories,
        require_all=args.categories is None)
    rows = [compute_category_stats(data_dir, cat) for cat in categories]
    df = pd.DataFrame(rows)

    output_csv = results_dir / "dataset_stats.csv"
    write_csv_atomic(output_csv, df.to_dict("records"))

    print("=== MVTec AD Dataset Summary ===")
    print(df.to_string(index=False))
    print("-" * 72)
    print(
        f"Total categories: {len(df)} | "
        f"Train good: {df['train_good'].sum()} | "
        f"Test good: {df['test_good'].sum()} | "
        f"Test defective: {df['test_defective'].sum()} | "
        f"Overall mean defect area: {df['mean_defect_area_pct'].mean():.3f}%"
    )
    print(f"Saved CSV to: {output_csv}")


if __name__ == "__main__":
    main()
