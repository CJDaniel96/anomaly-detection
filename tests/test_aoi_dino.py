import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from examples import aoi_dino


class FakeModel(torch.nn.Module):
    encoder_name = "test"

    def __init__(self, encoder_name="test"):
        super().__init__()
        self.feature_encoder = torch.nn.Identity()
        self.samples = []

    def forward(self, x):
        if self.training:
            self.samples.append(x.mean())
        else:
            return SimpleNamespace(pred_score=x.mean(), anomaly_map=x[:, :1].abs())

    def fit(self):
        self.memory_bank = torch.stack(self.samples)


@patch.object(aoi_dino, "AnomalyDINOModel", FakeModel)
@patch.object(torch.cuda, "is_available", return_value=False)
class TrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / "data"
        self.out = root / "batch"
        for part, base in [("A", 10), ("B", 100)]:
            for i, group in enumerate(["train_ok", "cal_ok", "val_ok", "test_ok"]):
                folder = self.data / part / group
                folder.mkdir(parents=True)
                Image.new("RGB", (28, 28), (base + i,) * 3).save(folder / "1.png")
        self.args = [str(self.data), "--multi-component", "--out", str(self.out), "--size", "28"]

    def test_independent_models(self, _cuda):
        aoi_dino.main(self.args)
        single = self.out.parent / "single"
        aoi_dino.main([str(self.data / "B"), "--out", str(single), "--size", "28"])
        summary = json.loads((self.out / "batch_summary.json").read_text())
        self.assertEqual(summary["errors"], {})
        parts = summary["components"]
        self.assertLess(parts["A"]["threshold"], parts["B"]["threshold"])
        for part in parts:
            model = torch.load(self.out / part / "bank.pt", weights_only=True)
            self.assertEqual(model.numel(), 1)
            with (self.out / part / "scores.csv").open(encoding="utf-8-sig") as f:
                scores = {row["split"]: float(row["raw_score"]) for row in csv.DictReader(f)}
            self.assertEqual(scores["cal_ok"], parts[part]["threshold"])
            self.assertIn("val_ok", scores)
        for name in ["config.json", "metrics.json", "scores.csv"]:
            self.assertEqual((single / name).read_bytes(), (self.out / "B" / name).read_bytes())

    def test_predict(self, _cuda):
        aoi_dino.main(self.args)
        replay = self.out.parent / "replay"
        aoi_dino.main([str(self.data), "--multi-component", "--model-dir", str(self.out),
                       "--replay", "--out", str(replay)])
        for name in ("A", "B"):
            metrics = json.loads((replay / name / "metrics.json").read_text())
            self.assertEqual(metrics["counts"], {"test_ok": 1, "val_ok": 1})
            self.assertEqual(len(list((replay / name / "classified").rglob("1.png"))), 2)
            with Image.open(replay / name / "score_histogram.png") as chart:
                chart.verify()
            with (self.out / name / "scores.csv").open(encoding="utf-8-sig") as f:
                expected = [row["raw_score"] for row in csv.DictReader(f) if row["split"] != "cal_ok"]
            with (replay / name / "scores.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([row["raw_score"] for row in csv.DictReader(f)], expected)
        new = self.out.parent / "new"
        for label, value in [("OK", 0), ("NG", 255)]:
            (new / label).mkdir(parents=True)
            Image.new("RGB", (300, 200), (value,) * 3).save(new / label / "1.png")
        pred = self.out.parent / "pred"
        aoi_dino.main([str(new), "--model-dir", str(self.out / "B"), "--out", str(pred)])
        stats = json.loads((pred / "metrics.json").read_text())
        self.assertEqual(stats["flagged"], {"test_ng": 1, "test_ok": 0})

        with (pred / "scores.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                original = new / row["path"]
                copied = pred / row["classified_path"]
                self.assertEqual(copied.relative_to(pred).parts[1], row["prediction"])
                self.assertEqual(original.read_bytes(), copied.read_bytes())
                for field in ("heatmap_path", "overlay_path"):
                    with Image.open(pred / row[field]) as rendered:
                        self.assertEqual(rendered.size, (300, 200))

    def test_pad_alignment(self, _cuda):
        for size in [(300, 150), (150, 300)]:
            original = Image.new("RGB", size, "black")
            values = torch.ones(1, 1, 28, 28)
            if size[0] > size[1]:
                values[:, :, 7:21, :] = 0
            else:
                values[:, :, :, 7:21] = 0
            _, overlay = aoi_dino.render_maps(original, values, 28, 1.0)
            self.assertIsNone(overlay.getbbox())

    def test_failed_component(self, _cuda):
        (self.data / "A/cal_ok/1.png").unlink()
        with self.assertRaises(SystemExit) as error:
            aoi_dino.main(self.args)
        self.assertEqual(error.exception.code, 1)
        summary = json.loads((self.out / "batch_summary.json").read_text())
        self.assertIn("A", summary["errors"])
        self.assertFalse((self.out / "A").exists())
        self.assertTrue((self.out / "B/bank.pt").exists())


class RegroupTest(unittest.TestCase):
    def test_augmented_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, prefix in [("train_ok", "00115"), ("cal_ok", "00065"), ("test_ok", "00073")]:
                (root / split).mkdir()
                for i in range(10):
                    path = root / split / f"aug_{prefix}_crop{i}.jpg"
                    path.write_bytes(bytes([i, int(split == "test_ok")]))
            with self.assertRaisesRegex(ValueError, "Duplicate across splits"):
                aoi_dino.load_groups(root)
            groups, report = aoi_dino.load_groups(root, 42)
            self.assertEqual(report["duplicates_removed"], 10)
            self.assertEqual((groups, report), aoi_dino.load_groups(root, 42))
            ownership = {}
            for split, paths in groups.items():
                for path in paths:
                    crop = path.name.split("_", 2)[2]
                    self.assertEqual(ownership.setdefault(crop, split), split)
            self.assertEqual(len(ownership), 10)
            (root / "test_ng").mkdir()
            (root / "test_ng/bad.jpg").write_bytes(bytes([1, 1]))
            with self.assertRaisesRegex(ValueError, "Conflicting OK/NG"):
                aoi_dino.load_groups(root, 42)
