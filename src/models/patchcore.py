"""Own PyTorch implementation of PatchCore for industrial anomaly detection.

Reference:
    Roth et al., "Towards Total Recall in Industrial Anomaly Detection,"
    CVPR 2022.
"""

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DefaultPatchCorePreprocess(nn.Module):
    """Default preprocessing: Resize(R) -> CenterCrop(C) -> ImageNet Normalize.

    Designed as a modular callable applied to `[B, 3, H, W]` image tensors in
    `[0, 1]` before entering the frozen backbone, so DIP enhancement modules
    can run before resizing (at dataset transform time or via a custom wrapper).
    """

    def __init__(
        self,
        resize_size: Optional[int] = 256,
        crop_size: Optional[int] = 224,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.resize_size = resize_size
        self.crop_size = crop_size
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images
        if self.resize_size is not None and (
            x.shape[-2] != self.resize_size or x.shape[-1] != self.resize_size
        ):
            x = F.interpolate(
                x,
                size=(self.resize_size, self.resize_size),
                mode="bilinear",
                align_corners=False,
            )

        if self.crop_size is not None and (
            x.shape[-2] > self.crop_size or x.shape[-1] > self.crop_size
        ):
            x = center_crop_tensor(x, self.crop_size)

        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std


def center_crop_tensor(tensor: torch.Tensor, crop_size: int) -> torch.Tensor:
    """Center-crop a `(..., H, W)` tensor to `(..., crop_size, crop_size)`."""
    h, w = tensor.shape[-2], tensor.shape[-1]
    if h == crop_size and w == crop_size:
        return tensor
    if h < crop_size or w < crop_size:
        raise ValueError(
            f"Cannot center-crop spatial size {(h, w)} to larger size {crop_size}."
        )
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    return tensor[..., top : top + crop_size, left : left + crop_size]


class _FeatureExtractor(nn.Module):
    """Frozen WideResNet-50 backbone returning intermediate layer feature maps.

    Only the stages up to the deepest requested layer are kept and executed:
    with the default ``layer2`` + ``layer3`` request, ``layer4``, ``avgpool``
    and ``fc`` are dropped entirely instead of being run and discarded.
    Feature outputs are identical to running the full backbone, because the
    kept stages are the backbone's own modules executed in the same order.
    """

    _STEM_STAGES = ("conv1", "bn1", "relu", "maxpool")
    _LAYER_STAGES = ("layer1", "layer2", "layer3", "layer4")

    def __init__(
        self,
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        requested = tuple(dict.fromkeys(layers))  # dedupe, keep order
        if not requested:
            raise ValueError("At least one backbone layer must be requested.")
        unknown = [name for name in requested if name not in self._LAYER_STAGES]
        if unknown:
            raise ValueError(
                f"Unsupported backbone layer(s) {unknown}; "
                f"choose from {list(self._LAYER_STAGES)}."
            )
        self.layers = requested

        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = wide_resnet50_2(weights=weights)
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad_(False)

        deepest = max(self._LAYER_STAGES.index(name) for name in requested)
        stage_names = list(self._STEM_STAGES) + list(
            self._LAYER_STAGES[: deepest + 1]
        )
        # Move only the needed stages out of the backbone; the rest
        # (deeper layers, avgpool, fc) is discarded with `backbone`.
        self.stages = nn.ModuleDict(
            {name: getattr(backbone, name) for name in stage_names}
        )
        self.stage_names = tuple(stage_names)
        del backbone

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features: Dict[str, torch.Tensor] = {}
        for name in self.stage_names:
            x = self.stages[name](x)
            if name in self.layers:
                features[name] = x
        return [features[name] for name in self.layers]


class PatchCore:
    """PatchCore anomaly detector using WideResNet-50 features and greedy coreset."""

    def __init__(
        self,
        backbone_layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
        neighborhood_kernel: int = 3,
        target_embed_dim: int = 1024,
        coreset_ratio: float = 0.10,
        proj_dim: int = 128,
        chunk_size: int = 2048,
        gaussian_sigma: float = 4.0,
        seed: int = 42,
        preprocess: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initialize PatchCore.

        Args:
            backbone_layers: ResNet layer names to extract and fuse.
            pretrained: Whether to load ImageNet-pretrained WideResNet-50 weights.
            neighborhood_kernel: Kernel size for local average pooling.
            target_embed_dim: Output channel dimension after adaptive pooling.
            coreset_ratio: Fraction of training patch embeddings to keep.
            proj_dim: Random projection dimension for greedy coreset selection.
            chunk_size: Batch size of test patches per distance computation chunk.
            gaussian_sigma: Sigma for Gaussian smoothing of upsampled maps.
            seed: Random seed for reproducible coreset projection and selection.
            preprocess: Optional callable applied to `(B, 3, H, W)` input tensors
                before the backbone. Defaults to ``DefaultPatchCorePreprocess()``.
            device: Compute device; defaults to CUDA if available else CPU.
        """
        if int(neighborhood_kernel) <= 0:
            raise ValueError("neighborhood_kernel must be positive")
        if int(target_embed_dim) <= 0:
            raise ValueError("target_embed_dim must be positive")
        if not (0.0 < float(coreset_ratio) <= 1.0):
            raise ValueError("coreset_ratio must be in (0, 1]")
        if int(proj_dim) <= 0:
            raise ValueError("proj_dim must be positive")
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        if float(gaussian_sigma) < 0:
            raise ValueError("gaussian_sigma must be non-negative")
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.neighborhood_kernel = int(neighborhood_kernel)
        self.target_embed_dim = int(target_embed_dim)
        self.coreset_ratio = float(coreset_ratio)
        self.proj_dim = int(proj_dim)
        self.chunk_size = int(chunk_size)
        self.gaussian_sigma = float(gaussian_sigma)
        self.seed = int(seed)
        self.backbone_layers = tuple(backbone_layers)
        self.pretrained = bool(pretrained)

        self.preprocess = (
            preprocess if preprocess is not None else DefaultPatchCorePreprocess()
        )
        if isinstance(self.preprocess, nn.Module):
            self.preprocess.to(self.device)
            self.preprocess.eval()

        self.extractor = _FeatureExtractor(
            layers=backbone_layers, pretrained=pretrained
        ).to(self.device)
        self.extractor.eval()

        self.memory_bank: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _extract_patch_embeddings(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        """Extract locally aggregated patch embeddings and spatial metadata.

        Returns:
            Tuple of:
                - ``embeddings``: ``(B * H_p * W_p, target_embed_dim)`` tensor.
                - ``patch_hw``: ``(H_p, W_p)`` spatial grid size of the patches.
                - ``input_hw``: ``(H_in, W_in)`` spatial size after preprocessing.
        """
        x = images.to(self.device, non_blocking=True)
        x = self.preprocess(x)
        input_hw = (x.shape[-2], x.shape[-1])

        feats = self.extractor(x)
        pad = self.neighborhood_kernel // 2
        pooled = [
            F.avg_pool2d(f, kernel_size=self.neighborhood_kernel, stride=1, padding=pad)
            for f in feats
        ]

        target_hw = (pooled[0].shape[-2], pooled[0].shape[-1])
        upsampled = [pooled[0]]
        for f in pooled[1:]:
            upsampled.append(
                F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)
            )

        concat = torch.cat(upsampled, dim=1)  # (B, C_total, H_p, W_p)
        b, c_total, h_p, w_p = concat.shape
        # Pool along the channel dimension per patch to fixed `target_embed_dim`.
        patches = concat.permute(0, 2, 3, 1).reshape(b * h_p * w_p, 1, c_total)
        embeddings = F.adaptive_avg_pool1d(patches, self.target_embed_dim).squeeze(1)
        return embeddings, (h_p, w_p), input_hw

    @torch.no_grad()
    def _greedy_coreset_subsample(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Select a representative coreset using GPU greedy k-center sampling.

        Projects embeddings in chunks to keep peak VRAM low at higher resolutions,
        and uses the squared-norm algebraic identity ``||x - c||^2 = ||x||^2 +
        ||c||^2 - 2 x.c`` so each greedy step needs only a matrix-vector product.
        """
        n_total, dim = embeddings.shape
        if self.coreset_ratio >= 1.0:
            return embeddings.to(self.device)

        n_select = max(1, int(round(n_total * self.coreset_ratio)))
        if n_select >= n_total:
            return embeddings.to(self.device)

        # Reproducible random projection matrix generated with fixed seed.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        proj_matrix = (
            torch.randn(dim, self.proj_dim, generator=gen, dtype=torch.float32)
            / np.sqrt(self.proj_dim)
        ).to(self.device)

        # Project in chunks so full (N, 1024) tensor stays on CPU.
        projected = torch.empty((n_total, self.proj_dim), dtype=torch.float32, device=self.device)
        proj_chunk = 32768
        for start in range(0, n_total, proj_chunk):
            end = min(start + proj_chunk, n_total)
            projected[start:end] = embeddings[start:end].to(self.device) @ proj_matrix

        norm_sq = torch.sum(projected ** 2, dim=1)

        start_idx = int(torch.randint(0, n_total, (1,), generator=gen).item())
        selected_indices = torch.empty(n_select, dtype=torch.long, device=self.device)
        selected_indices[0] = start_idx

        min_sq_dists = (
            norm_sq + norm_sq[start_idx] - 2.0 * (projected @ projected[start_idx])
        ).clamp_min_(0.0)

        for i in range(1, n_select):
            next_idx = int(torch.argmax(min_sq_dists).item())
            selected_indices[i] = next_idx
            sq_dists = (
                norm_sq + norm_sq[next_idx] - 2.0 * (projected @ projected[next_idx])
            ).clamp_min_(0.0)
            min_sq_dists = torch.minimum(min_sq_dists, sq_dists)

        selected_cpu = selected_indices.cpu()
        return embeddings[selected_cpu].to(self.device).detach()

    @torch.no_grad()
    def fit(self, train_loader: Iterable) -> "PatchCore":
        """Build the coreset memory bank from ``train/good`` images."""
        all_embeddings: List[torch.Tensor] = []
        for batch in train_loader:
            images = batch[0]
            emb, _, _ = self._extract_patch_embeddings(images)
            all_embeddings.append(emb.cpu())

        full_bank = torch.cat(all_embeddings, dim=0)
        self.memory_bank = self._greedy_coreset_subsample(full_bank)
        return self

    def checkpoint_metadata(
        self,
        *,
        category: str,
        variant: str,
        threshold: Optional[float] = None,
        calibration: Optional[Dict] = None,
        fingerprint: Optional[str] = None,
        preprocessing: Optional[Dict] = None,
    ) -> Dict:
        """Metadata describing this fitted model (see checkpoint module)."""
        resize_size = getattr(self.preprocess, "resize_size", None)
        crop_size = getattr(self.preprocess, "crop_size", None)
        merged_preprocessing = {
            "resize_size": resize_size,
            "crop_size": crop_size,
            "use_clahe": False,
            "use_unsharp": False,
        }
        if preprocessing:
            merged_preprocessing.update(preprocessing)
        return {
            "category": category,
            "variant": variant,
            "seed": self.seed,
            "threshold": None if threshold is None else float(threshold),
            "calibration": calibration,
            "fingerprint": fingerprint,
            "model": {
                "name": "patchcore",
                "backbone": "wide_resnet50_2",
                "pretrained": self.pretrained,
                "layers": list(self.backbone_layers),
                "neighborhood_kernel": self.neighborhood_kernel,
                "target_embed_dim": self.target_embed_dim,
                "coreset_ratio": self.coreset_ratio,
                "proj_dim": self.proj_dim,
                "chunk_size": self.chunk_size,
                "gaussian_sigma": self.gaussian_sigma,
            },
            "preprocessing": merged_preprocessing,
        }

    def save_checkpoint(self, directory: Union[str, Path], **metadata_kwargs) -> Dict:
        """Save memory bank + metadata.json (no pickle) to ``directory``.

        Keyword arguments are forwarded to :meth:`checkpoint_metadata`
        (``category`` and ``variant`` are required). Returns the metadata
        dict that was written.
        """
        from src.models.checkpoint import save_checkpoint

        if self.memory_bank is None:
            raise RuntimeError("PatchCore must be fitted with fit() before save_checkpoint().")
        metadata = self.checkpoint_metadata(**metadata_kwargs)
        return save_checkpoint(
            directory,
            self.memory_bank.detach().cpu().numpy(),
            metadata,
        )

    @torch.no_grad()
    def predict(
        self,
        loader: Iterable,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute image-level anomaly scores and pixel-level anomaly maps.

        Args:
            loader: DataLoader yielding ``(images, masks, labels, defect_types)``.
            output_size: Optional ``(H, W)`` size to upsample anomaly maps to.
                Defaults to the spatial size produced by ``self.preprocess``.

        Returns:
            Tuple of ``(image_scores, anomaly_maps)`` as ``float32`` NumPy arrays
            of shapes ``(N,)`` and ``(N, H, W)``.
        """
        if self.memory_bank is None:
            raise RuntimeError("PatchCore must be fitted with fit() before predict().")

        bank = self.memory_bank.to(self.device)
        all_scores: List[float] = []
        all_maps: List[np.ndarray] = []

        for batch in loader:
            images = batch[0]
            batch_size = images.shape[0]
            embeddings, (h_p, w_p), input_hw = self._extract_patch_embeddings(images)
            target_hw = output_size if output_size is not None else input_hw

            # Compute nearest-neighbor L2 distance in chunks to respect 6 GB VRAM.
            n_patches = embeddings.shape[0]
            min_dists = torch.empty(n_patches, dtype=torch.float32, device=self.device)
            for start in range(0, n_patches, self.chunk_size):
                end = min(start + self.chunk_size, n_patches)
                dists = torch.cdist(embeddings[start:end], bank, p=2)
                min_dists[start:end] = dists.min(dim=1).values

            patch_maps = min_dists.view(batch_size, 1, h_p, w_p)
            upsampled = F.interpolate(
                patch_maps, size=target_hw, mode="bilinear", align_corners=False
            ).squeeze(1)

            upsampled_np = upsampled.cpu().numpy().astype(np.float32)
            for i in range(batch_size):
                smoothed = gaussian_filter(upsampled_np[i], sigma=self.gaussian_sigma)
                all_maps.append(smoothed.astype(np.float32))
                all_scores.append(float(smoothed.max()))

        return np.asarray(all_scores, dtype=np.float32), np.stack(all_maps, axis=0)
