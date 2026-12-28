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

    def __init__(self):
        super().__init__()
        self.feature_encoder = torch.nn.Identity()
        self.samples = []

    def forward(self, x):
        if self.training:
            self.samples.append(x.mean())
        else:
            return SimpleNamespace(pred_score=x.mean())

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

    def test_failed_component(self, _cuda):
        (self.data / "A/cal_ok/1.png").unlink()
        with self.assertRaises(SystemExit) as error:
            aoi_dino.main(self.args)
        self.assertEqual(error.exception.code, 1)
        summary = json.loads((self.out / "batch_summary.json").read_text())
        self.assertIn("A", summary["errors"])
        self.assertFalse((self.out / "A").exists())
        self.assertTrue((self.out / "B/bank.pt").exists())
