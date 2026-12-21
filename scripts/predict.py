"""Run single-image PatchCore inference from a saved checkpoint.

Writes into the output directory:
    original.png    aligned (resized + center-cropped) input image
    heatmap.png     colorized anomaly map
    overlay.png     heatmap blended over the aligned input
    anomaly_map.npy raw anomaly map (float32, no pickle)
    result.json     score / threshold / decision / peak / bounding box
    demo.json       same payload, named for the holographic viewer

The decision is "defective" when score > threshold, "good" when
score <= threshold, and "unknown" when the checkpoint has no calibrated
threshold. The bounding box covers pixels >= --pixel-threshold (default:
the image threshold, or 75% of the peak score without one).

Examples:
    python scripts/predict.py \
        --checkpoint outputs/checkpoints/bottle_C_highres_seed42 \
        --image data/mvtec_ad/bottle/test/broken_large/000.png
    python scripts/predict.py --checkpoint <dir> --image <png> \
        --out-dir outputs/predictions/bottle_000 --pixel-threshold 12.5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import colorize_anomaly_map, overlay_heatmap, summarize_anomaly_map
from src.models.checkpoint import load_patchcore_checkpoint
from src.pipeline import image_to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint directory written by scripts/fit_category.py "
                             "(relative paths resolve from the project root).")
    parser.add_argument("--image", required=True,
                        help="Path to the image to inspect.")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: "
                             "outputs/predictions/<category>_<image-stem>; "
                             "relative paths resolve from the project root).")
    parser.add_argument("--pixel-threshold", type=float, default=None,
                        help="Anomaly-map value at/above which pixels enter the "
                             "bounding box (default: image threshold, else 75%% "
                             "of the peak score).")
    parser.add_argument("--device", default=None,
                        help="Compute device, e.g. cpu or cuda (default: auto).")
    return parser.parse_args()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    checkpoint_dir = _resolve(args.checkpoint)
    image_path = Path(args.image)
    if not image_path.is_file():
        # Allow project-root-relative image paths too.
        candidate = _resolve(args.image)
        if candidate.is_file():
            image_path = candidate
        else:
            raise SystemExit(f"Image not found: {args.image}")

    model, metadata = load_patchcore_checkpoint(checkpoint_dir, device=args.device)

    with Image.open(image_path) as image:
        tensor, aligned = image_to_tensor(image, metadata)

    scores, anomaly_maps = model.predict([(tensor, None, None, None)])
    anomaly_map = np.asarray(anomaly_maps[0], dtype=np.float32)

    summary = summarize_anomaly_map(
        anomaly_map,
        threshold=metadata.get("threshold"),
        pixel_threshold=args.pixel_threshold,
    )

    if args.out_dir is not None:
        out_dir = _resolve(args.out_dir)
    else:
        out_dir = (
            PROJECT_ROOT / "outputs" / "predictions"
            / f"{metadata['category']}_{image_path.stem}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    aligned.save(out_dir / "original.png")
    colorize_anomaly_map(anomaly_map).save(out_dir / "heatmap.png")
    overlay_heatmap(aligned, anomaly_map).save(out_dir / "overlay.png")
    with open(out_dir / "anomaly_map.npy", "wb") as handle:
        np.save(handle, anomaly_map, allow_pickle=False)

    result = {
        "category": metadata["category"],
        "variant": metadata["variant"],
        "image": image_path.name,
        "checkpoint": str(checkpoint_dir),
        "fingerprint": metadata.get("fingerprint"),
        **summary,
        "images": {
            "original": "original.png",
            "heatmap": "heatmap.png",
            "overlay": "overlay.png",
            "anomaly_map": "anomaly_map.npy",
        },
    }
    for filename in ("result.json", "demo.json"):
        with open(out_dir / filename, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")

    print(json.dumps(result, indent=2))
    print(f"Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
