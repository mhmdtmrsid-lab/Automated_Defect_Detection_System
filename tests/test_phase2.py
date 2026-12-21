"""Phase 2 tests: Dice/IoU, checkpoints, inference logic, backbone early exit.

Pure-logic tests run on system python (numpy/scipy/PIL only). Torch tests
skip cleanly when torch is unavailable; run them with the project venv.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import dice_score, iou_score, segmentation_metrics
from src.inference import (
    aligned_input_image,
    colorize_anomaly_map,
    overlay_heatmap,
    summarize_anomaly_map,
)
from src.models.checkpoint import load_checkpoint, save_checkpoint

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def synthetic_metadata(**overrides):
    metadata = {
        "category": "bottle",
        "variant": "C_highres",
        "seed": 42,
        "threshold": 12.5,
        "calibration": {"method": "held_out_train_good_percentile", "percentile": 99.0},
        "fingerprint": "abc123",
        "model": {
            "name": "patchcore",
            "backbone": "wide_resnet50_2",
            "pretrained": True,
            "layers": ["layer2", "layer3"],
            "neighborhood_kernel": 3,
            "target_embed_dim": 8,
            "coreset_ratio": 0.1,
            "proj_dim": 4,
            "chunk_size": 128,
            "gaussian_sigma": 4.0,
        },
        "preprocessing": {
            "resize_size": 384,
            "crop_size": 336,
            "use_clahe": False,
            "use_unsharp": False,
        },
    }
    metadata.update(overrides)
    return metadata


class TestDiceIou(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((2, 4, 4), dtype=np.float32)
        self.mask[0, 0:2, 0:2] = 1.0   # 4 defect pixels
        self.mask[1, 2:4, 2:4] = 1.0   # 4 defect pixels
        self.amap = np.zeros((2, 4, 4), dtype=np.float32)
        self.amap[0, 0:2, 0:2] = 10.0  # perfect on image 0
        self.amap[1, 2:4, 1:3] = 10.0  # 2 TP, 2 FP, 2 FN on image 1

    def test_known_values(self):
        # TP=6, FP=2, FN=2 -> Dice=12/16=0.75, IoU=6/10=0.6
        self.assertAlmostEqual(dice_score(self.mask, self.amap, 5.0), 0.75)
        self.assertAlmostEqual(iou_score(self.mask, self.amap, 5.0), 0.6)
        both = segmentation_metrics(self.mask, self.amap, 5.0)
        self.assertAlmostEqual(both["dice"], 0.75)
        self.assertAlmostEqual(both["iou"], 0.6)

    def test_perfect_and_empty(self):
        self.assertEqual(dice_score(self.mask, self.mask * 10.0, 5.0), 1.0)
        self.assertEqual(iou_score(self.mask, self.mask * 10.0, 5.0), 1.0)
        empty = np.zeros((4, 4), dtype=np.float32)
        self.assertEqual(dice_score(empty, empty, 0.5), 1.0)
        self.assertEqual(iou_score(empty, empty, 0.5), 1.0)
        self.assertEqual(dice_score(self.mask[0], np.zeros((4, 4)), 0.5), 0.0)
        self.assertEqual(iou_score(np.zeros((4, 4)), self.mask[0], 0.5), 0.0)

    def test_single_map_and_channel_dim(self):
        self.assertAlmostEqual(
            dice_score(self.mask[0], self.amap[0], 5.0), 1.0)
        self.assertAlmostEqual(
            iou_score(self.mask[:, None], self.amap[:, None], 5.0), 0.6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            dice_score(self.mask, self.amap[:, :2], 5.0)  # shape mismatch
        with self.assertRaises(ValueError):
            iou_score(self.mask, self.amap, float("nan"))
        bad = self.amap.copy()
        bad[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            dice_score(self.mask, bad, 5.0)


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        bank = rng.normal(size=(25, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            written = save_checkpoint(tmp, bank, synthetic_metadata())
            self.assertEqual(written["format_version"], 1)
            self.assertEqual(written["memory_bank"]["shape"], [25, 8])
            self.assertTrue((Path(tmp) / "memory_bank.npy").is_file())
            self.assertTrue((Path(tmp) / "metadata.json").is_file())

            loaded_bank, metadata = load_checkpoint(tmp)
            np.testing.assert_array_equal(loaded_bank, bank)
            self.assertEqual(metadata["category"], "bottle")
            self.assertEqual(metadata["threshold"], 12.5)
            self.assertEqual(metadata["fingerprint"], "abc123")
            self.assertEqual(metadata["model"]["layers"], ["layer2", "layer3"])

    def test_no_threshold_round_trip(self):
        bank = np.zeros((3, 8), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(tmp, bank, synthetic_metadata(threshold=None,
                                                         calibration=None))
            _, metadata = load_checkpoint(tmp)
            self.assertIsNone(metadata["threshold"])

    def test_validation_errors(self):
        bank = np.zeros((3, 8), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):  # wrong embedding dim
                save_checkpoint(tmp, np.zeros((3, 7), dtype=np.float32),
                                synthetic_metadata())
            with self.assertRaises(ValueError):  # non-finite bank
                bad = bank.copy()
                bad[0, 0] = np.nan
                save_checkpoint(tmp, bad, synthetic_metadata())
            save_checkpoint(tmp, bank, synthetic_metadata())
            meta_path = Path(tmp) / "metadata.json"
            metadata = json.loads(meta_path.read_text())
            metadata["format_version"] = 999
            meta_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "format_version"):
                load_checkpoint(tmp)

    def test_shape_mismatch_on_load(self):
        bank = np.zeros((3, 8), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(tmp, bank, synthetic_metadata())
            # Corrupt the bank file with a different (still valid-dim) shape.
            with open(Path(tmp) / "memory_bank.npy", "wb") as handle:
                np.save(handle, np.zeros((4, 8), dtype=np.float32),
                        allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "shape"):
                load_checkpoint(tmp)

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(tmp)


class TestInferenceSummary(unittest.TestCase):
    def setUp(self):
        self.amap = np.zeros((10, 20), dtype=np.float32)
        self.amap[2:5, 3:7] = 8.0
        self.amap[3, 5] = 20.0  # peak

    def test_defective_with_threshold(self):
        result = summarize_anomaly_map(self.amap, threshold=10.0)
        self.assertEqual(result["score"], 20.0)
        self.assertEqual(result["decision"], "defective")
        self.assertEqual(result["pixel_threshold"], 10.0)
        self.assertEqual(result["pixel_threshold_source"], "image_threshold")
        # Only the peak pixel reaches 10.
        self.assertEqual(result["bounding_box"]["pixel_count"], 1)
        self.assertEqual(result["peak"]["x"], 5)
        self.assertEqual(result["peak"]["y"], 3)
        self.assertAlmostEqual(result["peak"]["normalized"]["x"], 5.5 / 20)
        self.assertAlmostEqual(result["peak"]["normalized"]["y"], 3.5 / 10)

    def test_good_and_unknown(self):
        self.assertEqual(
            summarize_anomaly_map(self.amap, threshold=25.0)["decision"], "good")
        unknown = summarize_anomaly_map(self.amap)
        self.assertEqual(unknown["decision"], "unknown")
        self.assertIsNone(unknown["threshold"])
        self.assertEqual(unknown["pixel_threshold_source"], "peak_fraction")
        self.assertAlmostEqual(unknown["pixel_threshold"], 15.0)

    def test_explicit_pixel_threshold_bbox(self):
        result = summarize_anomaly_map(
            self.amap, threshold=10.0, pixel_threshold=5.0)
        bbox = result["bounding_box"]
        self.assertEqual(
            (bbox["x_min"], bbox["y_min"], bbox["x_max"], bbox["y_max"]),
            (3, 2, 6, 4),
        )
        self.assertEqual(bbox["pixel_count"], 12)
        self.assertAlmostEqual(bbox["normalized"]["x_max"], 7 / 20)
        self.assertAlmostEqual(bbox["normalized"]["y_max"], 5 / 10)

    def test_empty_bbox(self):
        result = summarize_anomaly_map(self.amap, pixel_threshold=100.0)
        self.assertIsNone(result["bounding_box"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            summarize_anomaly_map(np.zeros((3, 3, 3)))
        with self.assertRaises(ValueError):
            summarize_anomaly_map(np.array([[np.inf]]))
        with self.assertRaises(ValueError):
            summarize_anomaly_map(self.amap, threshold=float("nan"))

    def test_rendering(self):
        from PIL import Image

        heatmap = colorize_anomaly_map(self.amap)
        self.assertEqual(heatmap.size, (20, 10))
        self.assertEqual(heatmap.mode, "RGB")
        base = Image.new("RGB", (40, 40), (200, 200, 200))
        overlay = overlay_heatmap(base, self.amap, alpha=0.5)
        self.assertEqual(overlay.size, (20, 10))
        aligned = aligned_input_image(base, resize_size=32, crop_size=24)
        self.assertEqual(aligned.size, (24, 24))


@unittest.skipUnless(HAS_TORCH, "torch not available in this python")
class TestBackboneEarlyExit(unittest.TestCase):
    def test_stops_after_deepest_requested_layer(self):
        from src.models.patchcore import _FeatureExtractor

        extractor = _FeatureExtractor(layers=("layer2", "layer3"), pretrained=False)
        self.assertNotIn("layer4", extractor.stages)
        self.assertEqual(
            extractor.stage_names,
            ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3"),
        )
        x = torch.randn(1, 3, 64, 64)
        feats = extractor(x)
        self.assertEqual(len(feats), 2)
        self.assertEqual(feats[0].shape[1], 512)   # layer2 channels
        self.assertEqual(feats[1].shape[1], 1024)  # layer3 channels

    def test_equivalent_to_full_backbone(self):
        from torchvision.models import wide_resnet50_2

        from src.models.patchcore import _FeatureExtractor

        torch.manual_seed(0)
        full = wide_resnet50_2(weights=None).eval()
        for param in full.parameters():
            param.requires_grad_(False)
        extractor = _FeatureExtractor(layers=("layer2", "layer3"), pretrained=False)
        # Copy the full backbone's weights into the extractor's stages.
        state = {
            key: value
            for key, value in full.state_dict().items()
            if key.split(".")[0] in extractor.stages
        }
        extractor.stages.load_state_dict(
            {key: value for key, value in state.items()}, strict=False
        )

        captured = {}
        handles = [
            getattr(full, name).register_forward_hook(
                lambda _m, _i, out, name=name: captured.__setitem__(name, out)
            )
            for name in ("layer2", "layer3")
        ]
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            _ = full(x)
        for handle in handles:
            handle.remove()

        feats = extractor(x)
        for name, feat in zip(("layer2", "layer3"), feats):
            self.assertEqual(feat.shape, captured[name].shape)
            self.assertTrue(torch.allclose(feat, captured[name], atol=1e-6))

    def test_invalid_layers(self):
        from src.models.patchcore import _FeatureExtractor

        with self.assertRaises(ValueError):
            _FeatureExtractor(layers=("fc",), pretrained=False)
        with self.assertRaises(ValueError):
            _FeatureExtractor(layers=(), pretrained=False)

    def test_patchcore_checkpoint_round_trip(self):
        from src.models.checkpoint import load_patchcore_checkpoint
        from src.models.patchcore import DefaultPatchCorePreprocess, PatchCore

        model = PatchCore(
            pretrained=False,
            target_embed_dim=16,
            preprocess=DefaultPatchCorePreprocess(resize_size=64, crop_size=56),
            device="cpu",
        )
        rng = np.random.default_rng(1)
        model.memory_bank = torch.from_numpy(
            rng.normal(size=(10, 16)).astype(np.float32)
        )
        with tempfile.TemporaryDirectory() as tmp:
            model.save_checkpoint(
                tmp, category="bottle", variant="A_baseline", threshold=3.0,
                preprocessing={"resize_size": 64, "crop_size": 56,
                               "use_clahe": False, "use_unsharp": False},
            )
            loaded, metadata = load_patchcore_checkpoint(tmp, device="cpu")
            self.assertEqual(metadata["category"], "bottle")
            self.assertEqual(tuple(loaded.memory_bank.shape), (10, 16))
            scores, maps = loaded.predict(
                [(torch.rand(1, 3, 64, 64), None, None, None)]
            )
            self.assertEqual(scores.shape, (1,))
            self.assertEqual(maps.shape, (1, 56, 56))
            self.assertTrue(np.all(np.isfinite(scores)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
