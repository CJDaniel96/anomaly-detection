import csv
import json
import tempfile
import unittest
from pathlib import Path

from typer.testing import CliRunner

from anomaly_cli.cli import app


class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "OK"
        self.out = self.root / "out"
        for lot, count in enumerate([2, 2, 3, 5]):
            folder = self.source / f"LOT{lot}"
            folder.mkdir(parents=True)
            for i in range(count):
                (folder / f"{i}.PNG").write_bytes(f"{lot}-{i}".encode())

    def invoke(self, *args, error=False):
        result = CliRunner().invoke(app, ["split", "--source", str(self.source),
                                          "--output", str(self.out), *args])
        self.assertEqual(result.exit_code, 2 if error else 0, (result.output, result.exception))
        if error:
            self.assertFalse(self.out.exists())
        return result.output

    def rows(self):
        with (self.out / "manifest.csv").open(encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    def test_random(self):
        args = ("--train-count", "3", "--cal-count", "2", "--val-count", "1",
                "--test-count", "4", "--seed", "1")
        summary = json.loads(self.invoke(*args, "--dry-run"))
        self.assertFalse(self.out.exists())
        self.assertEqual(summary["unused_ok"], 2)
        self.invoke(*args)
        rows = self.rows()
        self.assertEqual(len(set(r["source"] for r in rows)), 10)
        for k, n in zip(("train_ok", "cal_ok", "val_ok", "test_ok"), (3, 2, 1, 4)):
            self.assertEqual(len(list((self.out / k).rglob("*.PNG"))), n)
        self.out = self.root / "rerun"
        self.invoke(*args)
        self.assertEqual(rows, self.rows())

    def test_group(self):
        self.invoke("--strategy", "group", "--train-count", "5", "--test-count", "3",
                    "--val-count", "2", "--cal-count", "2")
        rows = self.rows()
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({(r["group"], r["split"]) for r in rows}), 4)
        self.assertEqual(sum(r["split"] == "train_ok" for r in rows), 5)
        for row in rows:
            self.assertEqual((self.out / row["destination"]).read_bytes(), Path(row["source"]).read_bytes())

    def test_regex_and_ng(self):
        ng = self.root / "NG"
        ng.mkdir()
        (ng / "bad.png").touch()
        self.invoke("--strategy", "group", "--group-regex", r"(\d+)\.PNG",
                    "--train-count", "4", "--test-count", "4", "--ng-source", str(ng),
                    "--mode", "symlink")
        rows = [r for r in self.rows() if r["group"]]
        self.assertEqual(len(rows), 8)
        for key in {r["group"] for r in rows}:
            actual = {Path(r["source"]) for r in rows if r["group"] == key}
            self.assertEqual(actual, set(self.source.rglob(f"{key}.PNG")))
            self.assertEqual(len({r["split"] for r in rows if r["group"] == key}), 1)
        self.assertTrue((self.out / "test_ng/bad.png").is_symlink())

    def test_percentages(self):
        summary = json.loads(self.invoke("--train-count", "40%", "--cal-count", "20%",
                                         "--val-count", "20%", "--test-count", "20%", "--dry-run"))
        self.assertEqual(summary["counts"], dict(train_ok=5, cal_ok=3, val_ok=2, test_ok=2, test_ng=0))
        self.assertEqual(summary["unused_ok"], 0)

    def test_mixed(self):
        summary = json.loads(self.invoke("--train-count", "3", "--cal-count", "12.5%", "--dry-run"))
        self.assertEqual(summary["counts"]["cal_ok"], 2)
        self.assertEqual(summary["unused_ok"], 7)

    def test_group_percent(self):
        self.invoke("--strategy", "group", "--train-count", "75%", "--test-count", "25%")
        self.assertEqual({r["group"] for r in self.rows() if r["split"] == "test_ok"}, {"LOT2"})

    def test_invalid_percent(self):
        for value in ("-1%", "0.5", "abc%", "100.01%", "0.01%"):
            self.invoke("--train-count", value, error=True)
        self.invoke("--train-count", "60%", "--test-count", "41%", error=True)
        self.invoke("--train-count", "10", "--test-count", "25%", error=True)

    def test_invalid(self):
        self.invoke("--train-count", "13", error=True)
        self.invoke("--train-count", "-1", error=True)
        self.invoke("--strategy", "group", "--train-count", "1", error=True)
        self.invoke("--strategy", "group", "--train-count", "5", "--group-regex", "(LOT)", error=True)
        self.out = self.source / "nested"
        self.invoke("--train-count", "3", error=True)
