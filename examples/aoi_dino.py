"""Anomalib 2.5.0. Run with uv run examples/aoi_dino.py datasets/R0603."""
import argparse
import csv
import hashlib
import json
import math
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel


def files(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file()
                  and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def prepare(path, size):
    with Image.open(path) as im:
        rgb = ImageOps.pad(im.convert("RGB"), (size, size), color=(124, 116, 104))
        x = F.to_tensor(rgb)
    return F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0)


def load_groups(root):
    groups = {k: files(root / k) for k in ("train_ok", "cal_ok", "val_ok", "test_ok", "test_ng")}
    seen = {}
    for group, paths in groups.items():
        if not paths and group in ("train_ok", "cal_ok", "test_ok"):
            raise ValueError(f"No images in {root / group}")
        for path in paths:
            key = hashlib.sha256(path.read_bytes()).digest()
            if key in seen and seen[key][0] != group:
                raise ValueError(f"Duplicate across splits: {seen[key][1]} and {path}")
            seen[key] = (group, path)
    return groups


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def train_component(root, out, size, quantile, device):
    groups = load_groups(root)
    # A fresh model keeps the memory bank and embedding store local to this part.
    model = AnomalyDINOModel().to(device)
    model.train()
    model.feature_encoder.eval()
    print(f"Building bank from {len(groups['train_ok'])} images on {device}", flush=True)
    for path in groups["train_ok"]:
        model(prepare(path, size).to(device))
    model.fit()
    model.eval()
    rows = []
    for group in ("cal_ok", "val_ok", "test_ok", "test_ng"):
        for path in groups[group]:
            score = model(prepare(path, size).to(device)).pred_score.item()
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for {path}")
            rows.append((group, str(path.relative_to(root)), score))
    cal = torch.tensor([s for g, _, s in rows if g == "cal_ok"])
    threshold = torch.quantile(cal, quantile).item()
    print(f"Threshold {threshold:.6f} from {len(cal)} calibration images")
    meta = dict(component=root.name, size=size, quantile=quantile, threshold=threshold,
                encoder=model.encoder_name, train_ok=[str(p.relative_to(root)) for p in groups["train_ok"]])
    metrics = dict(component=root.name, threshold=threshold, counts={k: len(v) for k, v in groups.items()},
                   flagged={}, flagged_rate={})
    for group in ("val_ok", "test_ok", "test_ng"):
        flags = [s > threshold for g, _, s in rows if g == group]
        if flags:
            metrics["flagged"][group] = sum(flags)
            metrics["flagged_rate"][group] = sum(flags) / len(flags)
            print(f"{group} flagged: {sum(flags)}/{len(flags)} ({sum(flags)/len(flags):.2%})")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        torch.save(model.memory_bank.cpu(), stage / "bank.pt")
        save_json(stage / "config.json", meta)
        save_json(stage / "metrics.json", metrics)
        with (stage / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "path", "raw_score", "flagged"])
            for g, p, s in sorted(rows, key=lambda r: -r[2]):
                writer.writerow([g, p, s, int(s > threshold)])
        stage.rename(out)
    print(out)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Component directory or parent of component directories")
    parser.add_argument("--multi-component", action="store_true",
                        help="Train each direct component subdirectory independently")
    parser.add_argument("--size", type=int, default=252)
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.size < 28 or args.size % 14 or not 0 < args.quantile < 1:
        parser.error("Use size >= 28 divisible by 14 and quantile between 0 and 1.")
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Dataset directory not found: {root}")
    out = args.out or Path("results") / root.name / f"dino_{args.size}"
    if out.exists() or out.is_symlink():
        parser.error(f"{out} already exists. Choose a new --out directory.")
    if out.resolve().is_relative_to(root):
        parser.error("Choose --out outside the dataset directory.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.multi_component:
        try:
            train_component(root, out, args.size, args.quantile, device)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return

    parts = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not parts or (root / "train_ok").is_dir():
        parser.error("--multi-component expects a parent directory containing component folders.")
    out.mkdir(parents=True)
    summary = {"source": str(root), "size": args.size, "quantile": args.quantile,
               "device": device, "components": {}, "errors": {}}
    for index, part in enumerate(parts, 1):
        print(f"[{index}/{len(parts)}] {part.name}", flush=True)
        try:
            result = train_component(part, out / part.name, args.size, args.quantile, device)
        except (OSError, RuntimeError, ValueError) as exc:
            summary["errors"][part.name] = str(exc)
            print(f"{part.name} failed: {exc}", file=sys.stderr)
        else:
            summary["components"][part.name] = result
        save_json(out / "batch_summary.json", summary)
    print(f"Completed {len(summary['components'])}/{len(parts)}. See {out / 'batch_summary.json'}")
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
