"""Anomalib 2.5.0. Run with uv run examples/aoi_dino.py datasets/R0603."""
import argparse
import csv
import hashlib
import json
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--size", type=int, default=252)
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.size < 28 or args.size % 14 or not 0 < args.quantile < 1:
        parser.error("Use size >= 28 divisible by 14 and quantile between 0 and 1.")
    groups = {k: files(args.root / k) for k in ("train_ok", "cal_ok", "test_ok", "test_ng")}
    seen = {}
    for group, paths in groups.items():
        if not paths and group != "test_ng":
            parser.error(f"No images in {args.root / group}")
        for path in paths:
            key = hashlib.sha256(path.read_bytes()).digest()
            if key in seen and seen[key][0] != group:
                parser.error(f"Duplicate across splits: {seen[key][1]} and {path}")
            seen[key] = (group, path)
    out = args.out or Path("results") / args.root.name / f"dino_{args.size}"
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --out directory.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AnomalyDINOModel().to(device)
    model.train()
    model.feature_encoder.eval()
    print(f"Building bank from {len(groups['train_ok'])} images on {device}")
    for path in groups["train_ok"]:
        model(prepare(path, args.size).to(device))
    model.fit()
    model.eval()
    rows = []
    for group in ("cal_ok", "test_ok", "test_ng"):
        for path in groups[group]:
            score = model(prepare(path, args.size).to(device)).pred_score.item()
            rows.append((group, str(path.relative_to(args.root)), score))
    cal = torch.tensor([s for g, _, s in rows if g == "cal_ok"])
    threshold = torch.quantile(cal, args.quantile).item()
    print(f"Threshold {threshold:.6f} from {len(cal)} calibration images")
    out.mkdir(parents=True)
    torch.save(model.memory_bank.cpu(), out / "bank.pt")
    meta = dict(size=args.size, quantile=args.quantile, threshold=threshold,
                encoder=model.encoder_name, train_ok=[str(p.relative_to(args.root)) for p in groups["train_ok"]])
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (out / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "path", "raw_score", "flagged"])
        for g, p, s in sorted(rows, key=lambda r: -r[2]):
            writer.writerow([g, p, s, int(s > threshold)])
    for group in ("test_ok", "test_ng"):
        flags = [s > threshold for g, _, s in rows if g == group]
        if flags:
            print(f"{group} flagged: {sum(flags)}/{len(flags)} ({sum(flags)/len(flags):.2%})")
    print(out)


if __name__ == "__main__":
    main()
