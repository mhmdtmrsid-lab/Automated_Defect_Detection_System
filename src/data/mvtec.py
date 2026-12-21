"""PyTorch Dataset and DataLoader builders for the MVTec AD benchmark."""

import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.validation import validate_config, validate_dataset

# Official 15 MVTec AD categories grouped by surface type.
MVTEC_TEXTURE_CATEGORIES: Tuple[str, ...] = (
    "carpet",
    "grid",
    "leather",
    "tile",
    "wood",
)

MVTEC_OBJECT_CATEGORIES: Tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "hazelnut",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
)

MVTEC_CATEGORIES: Tuple[str, ...] = tuple(
    sorted(MVTEC_TEXTURE_CATEGORIES + MVTEC_OBJECT_CATEGORIES)
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_categories(root: Optional[Union[str, Path]] = None) -> List[str]:
    """Return available MVTec AD category names.

    Args:
        root: Optional path to the MVTec AD root directory. When provided,
            only categories present as subdirectories containing ``train`` and
            ``test`` folders are returned. When ``None``, returns all 15
            standard MVTec AD categories.

    Returns:
        Sorted list of category names.

    Raises:
        FileNotFoundError: If ``root`` is given and does not exist.
    """
    if root is None:
        return list(MVTEC_CATEGORIES)

    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"MVTec AD root directory not found: {root_path}")

    found = [
        p.name
        for p in sorted(root_path.iterdir())
        if p.is_dir() and (p / "train").is_dir() and (p / "test").is_dir()
    ]
    return found


def get_category_type(category: str) -> str:
    """Return whether an MVTec AD category is ``'texture'`` or ``'object'``."""
    if category in MVTEC_TEXTURE_CATEGORIES:
        return "texture"
    if category in MVTEC_OBJECT_CATEGORIES:
        return "object"
    raise ValueError(f"Unknown MVTec AD category: {category!r}")


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically inside DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class MVTecDataset(Dataset):
    """PyTorch Dataset for a single MVTec AD category and split.

    Each item is returned as ``(image_tensor, mask_tensor, label, defect_type)``:
        - ``image_tensor``: ``torch.float32`` tensor of shape ``(3, H, W)``.
        - ``mask_tensor``: binary ``torch.float32`` tensor of shape ``(1, H, W)``
          with values in ``{0.0, 1.0}`` (all zeros for ``good`` samples or when
          ``load_mask=False``).
        - ``label``: integer ``0`` for ``good`` samples, ``1`` for defective.
        - ``defect_type``: string name of the subfolder (e.g., ``'good'``,
          ``'crack'``).
    """

    def __init__(
        self,
        root: Union[str, Path],
        category: str,
        split: str = "train",
        image_size: Union[int, Tuple[int, int]] = 256,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        load_mask: bool = True,
    ) -> None:
        """Initialize the MVTecDataset.

        Args:
            root: Path to the ``mvtec_ad`` root directory.
            category: Category name (e.g., ``'bottle'``).
            split: Dataset split, either ``'train'`` or ``'test'``.
            image_size: Target ``(H, W)`` or square integer size.
            transform: Optional callable taking a RGB ``PIL.Image`` and
                returning a ``torch.Tensor``. If ``None``, images are resized to
                ``image_size`` and converted to ``[0, 1]`` float tensors.
            load_mask: Whether to load pixel-level ground-truth masks for
                defective test samples.

        Raises:
            ValueError: If ``split`` is invalid or the category directory is
                missing.
        """
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = (
            (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        )
        self.load_mask = load_mask

        self.transform = transform or T.Compose(
            [
                T.Resize(self.image_size, interpolation=InterpolationMode.BILINEAR),
                T.ToTensor(),
            ]
        )
        self.mask_resize = T.Resize(
            self.image_size, interpolation=InterpolationMode.NEAREST
        )
        self.to_tensor = T.ToTensor()

        category_dir = self.root / category
        split_dir = category_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.samples: List[Tuple[Path, Optional[Path], int, str]] = []
        gt_dir = category_dir / "ground_truth"

        for defect_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            defect_type = defect_dir.name
            is_good = defect_type == "good"
            label = 0 if is_good else 1

            image_paths = sorted(
                p
                for p in defect_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            for img_path in image_paths:
                mask_path: Optional[Path] = None
                if not is_good and split == "test" and self.load_mask:
                    candidate = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                    if not candidate.is_file():
                        raise FileNotFoundError(f"Missing ground-truth mask: {candidate}")
                    mask_path = candidate

                self.samples.append((img_path, mask_path, label, defect_type))

        if not self.samples:
            raise RuntimeError(f"No images found in {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        img_path, mask_path, label, defect_type = self.samples[idx]

        # Convert grayscale categories (e.g., screw, grid, zipper) to 3-channel RGB.
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        image_tensor = self.transform(image)

        if mask_path is not None and self.load_mask:
            with Image.open(mask_path) as m:
                mask = m.convert("L")
            mask = self.mask_resize(mask)
            mask_tensor = (self.to_tensor(mask) > 0.5).float()
        else:
            h, w = image_tensor.shape[-2], image_tensor.shape[-1]
            mask_tensor = torch.zeros((1, h, w), dtype=torch.float32)

        return image_tensor, mask_tensor, label, defect_type


def build_dataloaders(
    category: str,
    config_path: Union[str, Path] = "configs/config.yaml",
    config: Optional[Dict[str, Any]] = None,
    train_transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    test_transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    load_mask: bool = True,
    shuffle_train: bool = True,
) -> Dict[str, DataLoader]:
    """Build reproducible train and test DataLoaders from ``configs/config.yaml``.

    Args:
        category: MVTec AD category name.
        config_path: Path to YAML config file (used if ``config`` is ``None``).
        config: Optional pre-loaded configuration dictionary.
        train_transform: Optional transform for training images.
        test_transform: Optional transform for test images.
        load_mask: Whether to load ground-truth masks in the test split.
        shuffle_train: Whether to shuffle training batches using a seeded
            ``torch.Generator``.

    Returns:
        Dictionary with ``'train'`` and ``'test'`` ``DataLoader`` instances.
    """
    cfg = config if config is not None else load_config(config_path)
    validate_config(cfg)
    validate_dataset(cfg["paths"]["data_dir"], categories=[category])

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_dir = Path(cfg["paths"]["data_dir"])
    data_cfg = cfg["data"]
    image_size = int(data_cfg["image_size"])
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])

    train_dataset = MVTecDataset(
        root=data_dir,
        category=category,
        split="train",
        image_size=image_size,
        transform=train_transform,
        load_mask=False,
    )
    test_dataset = MVTecDataset(
        root=data_dir,
        category=category,
        split="test",
        image_size=image_size,
        transform=test_transform,
        load_mask=load_mask,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )

    return {"train": train_loader, "test": test_loader}
