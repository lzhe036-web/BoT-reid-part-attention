import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import package_g2_e_dynamic_ablation as pkg


class PackagingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.result = self.root / "result"
        self.result.mkdir()
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"fixture checkpoint")
        self.checkpoint_sha = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.patcher = patch.object(pkg, "SEED123_SHA", self.checkpoint_sha)
        self.patcher.start()
        self.manifest = {
            "status": "complete", "baseline_commit": pkg.BASE,
            "experiment_code_sha": "a" * 40, "seed": 123,
            "checkpoint_path": str(self.checkpoint), "checkpoint_sha256": self.checkpoint_sha,
            "selected_epoch": 120,
            "reference_metrics": {"rank1_percent": 94.62589025497437,
                                  "map_percent": 87.5462583934686},
            "dynamic_tolerance_pp": 0.01, "calibration_sample_count": 2,
            "calibration_split": "market1501_train_test_transform_no_random_augmentation",
            "evaluation_query_count": 1, "evaluation_gallery_count": 1,
        }
        self.save_manifest()
        for name in ("README.md", "config_source.yml", "config_resolved.yml",
                     "code_diff.patch", "test_results.txt"):
            (self.result / name).write_text("evidence\n", encoding="utf-8")
        (self.result / "validation_report.json").write_text(json.dumps({
            "dynamic_equivalence": True, "same_eval_samples": True,
            "identity_verified": True, "full_evaluation": True}), encoding="utf-8")
        (self.result / "retrieval_metrics.csv").write_text(
            "mode,rank1_percent,rank5_percent,rank10_percent,map_percent\n"
            "dynamic,94.62589025497437,98,99,87.5462583934686\n"
            "fixed_mean,94,98,99,87\n"
            "equal,93,98,99,86\n", encoding="utf-8")
        (self.result / "calibration_per_sample.tsv").write_text(
            "sample_key\tw2\tw4\tw6\none\t1\t1\t1\ntwo\t1.2\t0.8\t1\n", encoding="utf-8")
        (self.result / "fixed_mean_weights.csv").write_text("w2,w4,w6\n1.1,0.9,1\n", encoding="utf-8")
        (self.result / "evaluation_samples.tsv").write_text("sample_key\nq1\ng1\n", encoding="utf-8")
        self.manifest["calibration_sample_sha256"] = pkg.digest(self.result / "calibration_per_sample.tsv")
        self.manifest["evaluation_sample_sha256"] = pkg.digest(self.result / "evaluation_samples.tsv")
        self.save_manifest()

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def save_manifest(self):
        (self.result / "run_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_complete_package_is_deterministic_and_does_not_overwrite(self):
        first = self.root / "one.tar.gz"
        second = self.root / "two.tar.gz"
        pkg.package(self.result, first)
        pkg.package(self.result, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertIn("  one.tar.gz", Path(str(first) + ".sha256").read_text())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            pkg.package(self.result, first)

    def test_rejects_incomplete_and_wrong_checkpoint(self):
        self.manifest["status"] = "incomplete"
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pkg.validate(self.result)
        self.manifest["status"] = "complete"
        self.manifest["checkpoint_sha256"] = "0" * 64
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            pkg.validate(self.result)

    def test_rejects_mean_and_dynamic_reference_mismatch(self):
        (self.result / "fixed_mean_weights.csv").write_text("w2,w4,w6\n1,1,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "recomputed"):
            pkg.validate(self.result)
        (self.result / "fixed_mean_weights.csv").write_text("w2,w4,w6\n1.1,0.9,1\n", encoding="utf-8")
        p = self.result / "retrieval_metrics.csv"
        p.write_text(p.read_text().replace("94.62589025497437", "90.0"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            pkg.validate(self.result)

    def test_rejects_duplicate_calibration_and_missing_validation(self):
        p = self.result / "calibration_per_sample.tsv"
        p.write_text(p.read_text().replace("two", "one"), encoding="utf-8")
        self.manifest["calibration_sample_sha256"] = pkg.digest(p)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "duplicated"):
            pkg.validate(self.result)
        p.write_text(p.read_text().replace("one\t1.2", "two\t1.2"), encoding="utf-8")
        (self.result / "validation_report.json").write_text('{}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "validation flags"):
            pkg.validate(self.result)

    def test_seed42_requires_historical_identity_and_reference(self):
        self.manifest.update({
            "seed": 42,
            "training_code_sha": pkg.SEED42_TRAINING_SHA,
            "reference_metrics": {"rank1_percent": 94.95249390602112,
                                  "map_percent": 87.81679071397187},
        })
        metrics = self.result / "retrieval_metrics.csv"
        metrics.write_text(
            "mode,rank1_percent,rank5_percent,rank10_percent,map_percent\n"
            "dynamic,94.95249390602112,98,99,87.81679071397187\n"
            "fixed_mean,94,98,99,87\n"
            "equal,93,98,99,86\n", encoding="utf-8")
        self.save_manifest()
        with patch.object(pkg, "SEED42_SHA", self.checkpoint_sha):
            pkg.validate(self.result)
            for key, value in (("selected_epoch", 80), ("training_code_sha", "f" * 40)):
                original = self.manifest[key]
                self.manifest[key] = value
                self.save_manifest()
                with self.assertRaisesRegex(ValueError, "seed=42 checkpoint or training identity"):
                    pkg.validate(self.result)
                self.manifest[key] = original
            self.manifest["reference_metrics"]["map_percent"] = 87.0
            metrics.write_text(metrics.read_text().replace("87.81679071397187", "87.0"), encoding="utf-8")
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "seed=42 historical reference"):
                pkg.validate(self.result)
        self.manifest["reference_metrics"]["map_percent"] = 87.81679071397187
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "seed=42 checkpoint or training identity"):
            pkg.validate(self.result)


if __name__ == "__main__":
    unittest.main()
