"""Unit tests for anomaly detection evaluation metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    compute_all_metrics,
    image_auroc,
    pixel_auroc,
    pro_score,
)


class TestMetrics(unittest.TestCase):
    """Verify Image AUROC, Pixel AUROC, and PRO on perfect and random inputs."""

    def test_perfect_predictions(self) -> None:
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])

        masks = np.zeros((4, 32, 32), dtype=np.float32)
        masks[2, 4:10, 4:10] = 1.0
        masks[3, 12:16, 12:16] = 1.0
        masks[3, 20:24, 20:24] = 1.0

        anomaly_maps = np.zeros_like(masks)
        anomaly_maps[masks > 0.5] = 1.0

        metrics = compute_all_metrics(labels, scores, masks, anomaly_maps)
        self.assertAlmostEqual(metrics["image_auroc"], 1.0, places=5)
        self.assertAlmostEqual(metrics["pixel_auroc"], 1.0, places=5)
        self.assertAlmostEqual(metrics["pro"], 1.0, places=3)

    def test_random_predictions(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        labels = np.array([0] * 20 + [1] * 20)
        scores = rng.random(n)

        masks = np.zeros((n, 32, 32), dtype=np.float32)
        masks[20:, 8:14, 8:14] = 1.0
        anomaly_maps = rng.random((n, 32, 32)).astype(np.float32)

        metrics = compute_all_metrics(labels, scores, masks, anomaly_maps)
        self.assertTrue(0.3 <= metrics["image_auroc"] <= 0.7)
        self.assertTrue(0.45 <= metrics["pixel_auroc"] <= 0.55)
        # Random predictor has PRO ~ FPR/2 normalized by FPR => ~0.15 on [0, 0.3].
        self.assertTrue(0.10 <= metrics["pro"] <= 0.22)

    def test_4d_channel_singleton_input(self) -> None:
        masks = np.zeros((2, 1, 16, 16), dtype=np.float32)
        masks[1, 0, 2:6, 2:6] = 1.0
        maps = masks.copy()
        self.assertAlmostEqual(pixel_auroc(masks, maps), 1.0, places=5)
        self.assertAlmostEqual(pro_score(masks, maps), 1.0, places=3)
        self.assertAlmostEqual(image_auroc([0, 1], [0.0, 1.0]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
