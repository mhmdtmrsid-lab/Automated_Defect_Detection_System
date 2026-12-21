"""Fit PatchCore for one MVTec AD category/variant and save a checkpoint.

The checkpoint (``memory_bank.npy`` + ``metadata.json``, no pickle) can be
loaded by ``scripts/predict.py`` for single-image inference.

With ``--calibrate``, an image-score threshold is estimated honestly from
held-out normal data: ``train/good`` is split deterministically (by seed)
into a calibration-fit split and a held-out split; a temporary model is
fitted on the calibration-fit split and scores the held-out good images;
the threshold is the configured percentile of those held-out scores. The
final model is then refitted on *all* of ``train/good`` and saved with
that threshold. Calibration therefore costs roughly one extra fit.

Examples:
    python scripts/fit_category.py --category bottle
    python scripts/fit_category.py --category bottle --variant C_highres --calibrate
    python scripts/fit_category.py --category tile --variant D_proposed \
        --seed 43 --calibrate --threshold-percentile 99.5 \
        --out-dir outputs/checkpoints/tile_D_proposed_seed43
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mvtec import MVTEC_CATEGORIES, MVTecDataset
from src.pipeline import build_image_transform, build_patchcore, get_variant_config, preprocessing_spec
from src.utils.config import load_config
from src.utils.results import run_fingerprint
from src.utils.seed import set_seed
from src.utils.validation import validate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to config YAML (default: configs/config.yaml).")
    parser.add_argument("--category", required=True,
                        help="MVTec AD category to fit, or custom product slug "
                             "with --custom.")
    parser.add_argument("--custom", action="store_true",
                        help="Fit a custom product from "
                             "<data-dir>/<category>/train/good reference "
                             "images (default data-dir: data/custom).")
    parser.add_argument("--data-dir", default=None,
                        help="Dataset root override (default: config "
                             "paths.data_dir, or data/custom with --custom).")
    parser.add_argument("--variant", default="C_highres",
                        help="Ablation variant from the config (default: C_highres, "
                             "the best recorded variant).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: config seed).")
    parser.add_argument("--out-dir", default=None,
                        help="Checkpoint directory (default: "
                             "<paths.checkpoints_dir>/<category>_<variant>_seed<seed>; "
                             "relative paths resolve from the project root).")
    parser.add_argument("--calibrate", action="store_true",
                        help="Calibrate an image-score threshold on held-out "
                             "train/good images (extra fit; see module docstring).")
    parser.add_argument("--calibration-fraction", type=float, default=0.2,
                        help="Held-out fraction of train/good for calibration "
                             "(default: 0.2).")
    parser.add_argument("--threshold-percentile", type=float, default=99.0,
                        help="Percentile of held-out good scores used as the "
                             "threshold (default: 99).")
    parser.add_argument("--device", default=None,
                        help="Compute device, e.g. cpu or cuda (default: auto).")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="DataLoader batch size (default: config data.batch_size).")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers (default: 0, safest for a CLI).")
    return parser.parse_args()


def split_calibration_indices(
    n_samples: int, *, fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Deterministic (fit_indices, held_out_indices) split of range(n)."""
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"calibration fraction must be in (0, 1), got {fraction}")
    if n_samples < 2:
        raise ValueError("Calibration needs at least 2 train/good images.")
    indices = list(range(n_samples))
    random.Random(seed).shuffle(indices)
    n_held_out = min(n_samples - 1, max(1, int(round(fraction * n_samples))))
    held_out = sorted(indices[:n_held_out])
    fit = sorted(indices[n_held_out:])
    return fit, held_out


def _loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    args = parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.num_workers < 0:
        raise SystemExit("--num-workers must be non-negative")
    if not (0.0 < args.threshold_percentile <= 100.0):
        raise SystemExit("--threshold-percentile must be in (0, 100]")

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42)) if args.seed is None else int(args.seed)
    set_seed(seed)

    variant_cfg = get_variant_config(cfg, args.variant)
    if args.custom:
        import re
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.category):
            raise SystemExit(
                "--custom category must be a slug: lowercase letters, "
                "digits, underscores or hyphens."
            )
        data_dir = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / "data" / "custom"
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        reference_dir = data_dir / args.category / "train" / "good"
        reference_images = [
            path for path in reference_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ] if reference_dir.is_dir() else []
        if len(reference_images) < 10:
            raise SystemExit(
                f"Custom product '{args.category}' needs at least 10 good "
                f"reference images in {reference_dir} "
                f"(found {len(reference_images)}); 30+ recommended."
            )
    else:
        if args.category not in MVTEC_CATEGORIES:
            raise SystemExit(
                f"Unknown MVTec AD category: {args.category!r} "
                "(use --custom for a custom product)"
            )
        data_dir = Path(args.data_dir) if args.data_dir else Path(cfg["paths"]["data_dir"])
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        validate_dataset(data_dir, categories=[args.category])

    transform = build_image_transform(cfg, variant_cfg)
    train_dataset = MVTecDataset(
        root=data_dir,
        category=args.category,
        split="train",
        image_size=int(variant_cfg["resize_size"]),
        transform=transform,
        load_mask=False,
    )
    labels = [sample[2] for sample in train_dataset.samples]
    if any(label != 0 for label in labels):
        raise SystemExit(
            "train split contains defective images; PatchCore fit expects "
            "train/good only."
        )

    batch_size = int(cfg["data"]["batch_size"]) if args.batch_size is None else args.batch_size
    device = torch.device(args.device) if args.device else None

    threshold = None
    calibration = None
    if args.calibrate:
        fit_idx, held_out_idx = split_calibration_indices(
            len(train_dataset), fraction=args.calibration_fraction, seed=seed
        )
        print(
            f"Calibrating: {len(fit_idx)} fit / {len(held_out_idx)} held-out "
            f"train/good images (seed={seed})"
        )
        calibration_model = build_patchcore(cfg, variant_cfg, seed=seed, device=device)
        calibration_model.fit(
            _loader(Subset(train_dataset, fit_idx), batch_size, args.num_workers)
        )
        held_out_scores, _ = calibration_model.predict(
            _loader(Subset(train_dataset, held_out_idx), batch_size, args.num_workers)
        )
        threshold = float(np.percentile(held_out_scores, args.threshold_percentile))
        calibration = {
            "method": "held_out_train_good_percentile",
            "fraction": float(args.calibration_fraction),
            "percentile": float(args.threshold_percentile),
            "seed": seed,
            "n_fit": len(fit_idx),
            "n_held_out": len(held_out_idx),
            "held_out_score_min": float(np.min(held_out_scores)),
            "held_out_score_mean": float(np.mean(held_out_scores)),
            "held_out_score_max": float(np.max(held_out_scores)),
            "threshold": threshold,
            "note": (
                "Threshold estimated with a bank fitted on the calibration-fit "
                "split only; final checkpoint bank is refitted on all train/good."
            ),
        }
        del calibration_model
        print(f"Calibrated threshold: {threshold:.6f}")

    print(
        f"Fitting {args.variant} on {args.category} "
        f"({len(train_dataset)} train/good images, seed={seed})"
    )
    model = build_patchcore(cfg, variant_cfg, seed=seed, device=device)
    model.fit(_loader(train_dataset, batch_size, args.num_workers))

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
    else:
        out_dir = (
            Path(cfg["paths"]["checkpoints_dir"])
            / f"{args.category}_{args.variant}_seed{seed}"
        )

    fingerprint = run_fingerprint(
        cfg,
        variant_name=args.variant,
        variant_cfg=variant_cfg,
        category=args.category,
        seed=seed,
        data_dir=data_dir,
    )
    metadata = model.save_checkpoint(
        out_dir,
        category=args.category,
        variant=args.variant,
        threshold=threshold,
        calibration=calibration,
        fingerprint=fingerprint,
        preprocessing=preprocessing_spec(cfg, variant_cfg),
    )

    print(f"Checkpoint saved to: {out_dir}")
    print(json.dumps(
        {
            "category": metadata["category"],
            "variant": metadata["variant"],
            "seed": metadata["seed"],
            "threshold": metadata["threshold"],
            "memory_bank_shape": metadata["memory_bank"]["shape"],
            "fingerprint": metadata["fingerprint"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
