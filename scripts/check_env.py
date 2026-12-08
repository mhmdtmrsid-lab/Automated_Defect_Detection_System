"""Environment smoke test for Automated Defect Detection.

Verifies Python, PyTorch, torchvision, CUDA/GPU availability, OpenCV,
and deterministic seed initialization.
"""

import platform
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed as `python scripts/check_env.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import torchvision

from src.utils.seed import set_seed


def main() -> None:
    """Print environment diagnostics and run a seed initialization check."""
    print(f"Python version     : {platform.python_version()}")
    print(f"PyTorch version    : {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
    print(f"OpenCV version     : {cv2.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available     : {cuda_available}")

    if cuda_available:
        device_count = torch.cuda.device_count()
        for idx in range(device_count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"GPU [{idx}]            : {props.name} ({vram_gb:.2f} GB VRAM)")
    else:
        print("GPU                : None detected (running on CPU)")

    set_seed(42)
    print("set_seed(42)       : OK")


if __name__ == "__main__":
    main()
