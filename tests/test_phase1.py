"""Phase 1 tests: validation, fingerprints/reuse, merging, metric guards.

Pure-logic tests on synthetic temporary data; no torch or real dataset needed.
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import image_auroc, pixel_auroc, pro_score
from src.utils.config import load_config
from src.utils.results import (
    fingerprint_matches,
    merge_and_write_csv,
    merge_result_rows,
    read_csv_rows,
    run_fingerprint,
)
from src.utils.validation import MVTEC_CATEGORIES, validate_config, validate_dataset


def make_category(root: Path, category: str, *, mask: bool = True) -> None:
    for rel in ("train/good", "test/good", "test/crack", "ground_truth/crack"):
        (root / category / rel).mkdir(parents=True, exist_ok=True)
    (root / category / "train/good/000.png").write_bytes(b"train")
    (root / category / "test/good/000.png").write_bytes(b"good")
    (root / category / "test/crack/000.png").write_bytes(b"bad!")
    if mask:
        (root / category / "ground_truth/crack/000_mask.png").write_bytes(b"mask")


def base_config(data_dir: Path) -> dict:
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["data_dir"] = str(data_dir)
    return cfg


class TestDatasetValidation(unittest.TestCase):
    def test_valid_selected_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_category(root, "bottle")
            self.assertEqual(
                validate_dataset(root, categories=["bottle"]), ["bottle"])

    def test_missing_mask_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_category(root, "bottle", mask=False)
            with self.assertRaisesRegex(ValueError, "missing ground-truth masks"):
                validate_dataset(root, categories=["bottle"])

    def test_unknown_category_fails_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "unknown MVTec AD categories"):
                validate_dataset(Path(tmp), categories=["not_a_category"])

    def test_require_all_reports_missing_and_extra(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_category(root, "bottle")
            make_category(root, "surprise")
            with self.assertRaises(ValueError) as ctx:
                validate_dataset(root, require_all=True)
            message = str(ctx.exception)
            self.assertIn("missing categories", message)
            self.assertIn("unexpected extra", message)
            self.assertIn("surprise", message)

    def test_require_all_accepts_official_15(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category in MVTEC_CATEGORIES:
                make_category(root, category)
            self.assertEqual(
                validate_dataset(root, require_all=True), list(MVTEC_CATEGORIES))


class TestConfigValidation(unittest.TestCase):
    def setUp(self):
        self.cfg = base_config(Path("/tmp"))

    def test_repo_config_is_valid_and_paths_absolute(self):
        cfg = load_config("configs/config.yaml")
        self.assertTrue(Path(cfg["paths"]["data_dir"]).is_absolute())
        self.assertTrue(Path(cfg["paths"]["results_dir"]).is_absolute())

    def test_crop_larger_than_resize_rejected(self):
        self.cfg["experiments"]["A_baseline"]["crop_size"] = 999
        with self.assertRaisesRegex(ValueError, "must not exceed resize"):
            validate_config(self.cfg)

    def test_bad_model_values_rejected(self):
        for key, value in [("coreset_ratio", 0), ("coreset_ratio", 1.5),
                           ("chunk_size", 0), ("proj_dim", -1),
                           ("target_embed_dim", 0), ("neighborhood_kernel", 0),
                           ("gaussian_sigma", -0.1)]:
            cfg = copy.deepcopy(self.cfg)
            cfg["model"][key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    validate_config(cfg)

    def test_bad_fpr_and_variant_fields_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["evaluation"]["fpr_limit"] = 0
        with self.assertRaisesRegex(ValueError, "fpr_limit"):
            validate_config(cfg)
        cfg = copy.deepcopy(self.cfg)
        del cfg["experiments"]["B_enhance"]["use_clahe"]
        with self.assertRaisesRegex(ValueError, "use_clahe is required"):
            validate_config(cfg)


class TestFingerprintAndReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_category(self.root, "bottle")
        self.cfg = base_config(self.root)
        self.variant = self.cfg["experiments"]["A_baseline"]

    def tearDown(self):
        self.tmp.cleanup()

    def fingerprint(self, cfg=None, variant=None, seed=42):
        return run_fingerprint(
            cfg or self.cfg,
            variant_name="A_baseline",
            variant_cfg=variant or self.variant,
            category="bottle",
            seed=seed,
            data_dir=self.root,
            project_root=PROJECT_ROOT,
        )

    def test_fingerprint_stable_and_sensitive(self):
        fp = self.fingerprint()
        self.assertEqual(fp, self.fingerprint())
        changed = copy.deepcopy(self.cfg)
        changed["model"]["coreset_ratio"] = 0.2
        self.assertNotEqual(fp, self.fingerprint(cfg=changed))
        self.assertNotEqual(fp, self.fingerprint(seed=43))

    def test_dataset_manifest_change_invalidates(self):
        fp = self.fingerprint()
        (self.root / "bottle/test/good/001.png").write_bytes(b"extra")
        self.assertNotEqual(fp, self.fingerprint())

    def test_reuse_decisions(self):
        fp = self.fingerprint()
        self.assertTrue(fingerprint_matches(fp, fp))
        self.assertFalse(fingerprint_matches("deadbeef", fp))
        self.assertFalse(fingerprint_matches("", fp))
        self.assertFalse(fingerprint_matches(None, fp))
        self.assertFalse(fingerprint_matches(float("nan"), fp))
        self.assertTrue(fingerprint_matches("", fp, allow_legacy=True))
        self.assertFalse(fingerprint_matches("deadbeef", fp, allow_legacy=True))


class TestResultMerging(unittest.TestCase):
    def test_merge_preserves_and_upserts(self):
        existing = [
            {"seed": "42", "variant": "A_baseline", "category": "bottle", "pro": "0.9"},
            {"seed": "42", "variant": "A_baseline", "category": "cable", "pro": "0.8"},
        ]
        new = [{"seed": 42, "variant": "A_baseline", "category": "bottle", "pro": 0.95},
               {"seed": 43, "variant": "A_baseline", "category": "bottle", "pro": 0.91}]
        merged = merge_result_rows(existing, new, ["seed", "variant", "category"])
        self.assertEqual(len(merged), 3)
        by_key = {(str(r["seed"]), r["category"]): r["pro"] for r in merged}
        self.assertEqual(by_key[("42", "bottle")], 0.95)
        self.assertEqual(by_key[("42", "cable")], "0.8")
        self.assertEqual(by_key[("43", "bottle")], 0.91)

    def test_merge_and_write_csv_round_trip_full_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            merge_and_write_csv(path, [
                {"seed": 42, "variant": "A", "category": "bottle",
                 "pro": 0.1234567890123},
            ], ["seed", "variant", "category"])
            merge_and_write_csv(path, [
                {"seed": 42, "variant": "A", "category": "cable", "pro": 0.5},
            ], ["seed", "variant", "category"])
            rows = read_csv_rows(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["pro"], "0.1234567890123")
            self.assertFalse(list(Path(tmp).glob("*.tmp")))


class TestMetricValidation(unittest.TestCase):
    def test_image_auroc_length_and_finite(self):
        with self.assertRaisesRegex(ValueError, "matching lengths"):
            image_auroc([0, 1], [0.1])
        with self.assertRaisesRegex(ValueError, "finite"):
            image_auroc([0, 1], [0.1, float("nan")])
        self.assertAlmostEqual(image_auroc([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.9]),
                               0.875)

    def test_pixel_and_pro_shape_and_finite(self):
        masks = np.zeros((2, 4, 4), dtype=np.float32)
        masks[1, :2, :2] = 1
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            pixel_auroc(masks, np.zeros((2, 5, 5), dtype=np.float32))
        bad = masks.copy()
        bad[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            pro_score(masks, bad)
        with self.assertRaisesRegex(ValueError, "num_thresholds"):
            pro_score(masks, masks, num_thresholds=1)
        self.assertAlmostEqual(pixel_auroc(masks, masks), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
