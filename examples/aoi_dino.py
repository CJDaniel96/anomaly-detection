"""Anomalib 2.5.0. Run with uv run examples/aoi_dino.py datasets/R0603."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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


AUG_PREFIX = re.compile(r"^(?:aug_[0-9]+_)+", re.IGNORECASE)


def regroup_ok(groups, seed):
    """Keep derivatives of a crop together, including byte-identical aliases."""
    weights = {k: len(v) for k, v in groups.items() if k != "test_ng" and v}
    parents = {}
    digests = {}
    unique = {}

    def find(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    # Prefer an original over an identical augmented copy.
    paths = sorted((p for k in weights for p in groups[k]),
                   key=lambda p: (bool(AUG_PREFIX.match(p.name)), p))
    augmented_names = {AUG_PREFIX.sub("", p.name) for p in paths if AUG_PREFIX.match(p.name)}
    for path in paths:
        key = AUG_PREFIX.sub("", path.name)
        # Ordinary filenames such as 001.png can repeat across LOT folders.
        if not AUG_PREFIX.match(path.name) and key not in augmented_names:
            key = path
        digest = hashlib.sha256(path.read_bytes()).digest()
        first = digests.setdefault(digest, key)
        parents[find(key)] = find(first)
        unique.setdefault(digest, path)

    for path in groups["test_ng"]:
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in unique:
            raise ValueError(f"Conflicting OK/NG labels: {unique[digest]} and {path}")

    families = {}
    for digest, path in unique.items():
        families.setdefault(find(digests[digest]), []).append(path)
    batches = list(families.values())
    if len(batches) < len(weights):
        raise ValueError(f"Only {len(batches)} independent OK crops for {len(weights)} splits. "
                         "Collect more originals or reduce the number of splits.")
    random.Random(seed).shuffle(batches)
    # Preserve the original proportions at crop level with at least one per split.
    quotas = {k: len(batches) * w / len(paths) for k, w in weights.items()}
    counts = {k: 1 for k in weights}
    for _ in range(len(batches) - len(weights)):
        key = max(weights, key=lambda k: quotas[k] - counts[k])
        counts[key] += 1

    result = {k: [] for k in groups}
    result["test_ng"] = groups["test_ng"]
    for key, count in counts.items():
        for _ in range(count):
            family = batches.pop()
            result[key].extend(family if key == "train_ok" else family[:1])
    print(f"Regrouped {len(paths)} OK files into {len(families)} independent groups: {counts}")
    return result, dict(seed=seed, input_ok=weights, source_groups=counts,
                        duplicates_removed=len(paths) - len(unique))


def load_groups(root, regroup_seed=None):
    groups = {k: files(root / k) for k in ("train_ok", "cal_ok", "val_ok", "test_ok", "test_ng")}
    report = None
    if regroup_seed is not None:
        groups, report = regroup_ok(groups, regroup_seed)
    seen = {}
    for group, paths in groups.items():
        if not paths and group in ("train_ok", "cal_ok", "test_ok"):
            raise ValueError(f"No images in {root / group}")
        if report is not None:
            continue  # OK files already deduplicated and checked against NG.
        for path in paths:
            key = hashlib.sha256(path.read_bytes()).digest()
            if key in seen and seen[key][0] != group:
                raise ValueError(f"Duplicate across splits: {seen[key][1]} and {path}")
            seen[key] = (group, path)
    return groups, report


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def train_component(root, out, size, quantile, device, regroup_seed=None):
    groups, report = load_groups(root, regroup_seed)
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
    if report:
        metrics["regroup"] = report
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


def inference_inputs(root, model_dir, replay):
    """Use saved assignments after regrouping, or new labeled/unlabeled crops."""
    if replay:
        with (model_dir / "scores.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["split"] in ("val_ok", "test_ok", "test_ng"):
                    path = root / row["path"].replace("\\", "/")
                    if not path.is_relative_to(root) or ".." in path.parts:
                        raise ValueError(f"Invalid saved path: {path}")
                    yield row["split"], path
        return
    if (root / "train_ok").is_dir() or (root / "cal_ok").is_dir():
        raise ValueError("Use --replay for the training dataset, or provide a separate image folder.")
    labels = {"ok": "test_ok", "ng": "test_ng", "test_ok": "test_ok", "test_ng": "test_ng",
              "val_ok": "val_ok"}
    labeled = any(p.is_dir() and p.name.lower() in labels for p in root.iterdir())
    for path in files(root):
        label = labels.get(path.relative_to(root).parts[0].lower())
        if labeled and not label:
            raise ValueError(f"Image outside labeled folders: {path}")
        yield label or "unlabeled", path


def render_maps(original, anomaly_map, size, scale):
    """Undo the same Pillow padding as prepare before applying the color map."""
    from matplotlib import colormaps

    values = anomaly_map.detach().float().cpu().squeeze().numpy()
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite 2D anomaly map.")
    mask = ImageOps.pad(Image.new("L", original.size, 255), (size, size), color=0)
    plane = Image.fromarray(values).resize((size, size), Image.Resampling.BILINEAR)
    plane = plane.crop(mask.getbbox()).resize(original.size, Image.Resampling.BILINEAR)
    intensity = np.clip(np.asarray(plane) / scale, 0, 1)
    colors = colormaps["turbo"](intensity, bytes=True)[..., :3]
    heat = Image.fromarray(colors)
    alpha = Image.fromarray((intensity * 180).astype(np.uint8))
    return heat, Image.composite(heat, original, alpha)


def save_visuals(stage, path, relative, prediction, anomaly_map, size, scale, index):
    classified = Path("classified") / prediction / relative
    destination = stage / classified
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, destination)
    with Image.open(path) as im:
        heat, overlay = render_maps(im.convert("RGB"), anomaly_map, size, scale)
    # Short IDs avoid duplicating long AOI filenames in the derived PNG paths.
    name = f"{index:06d}.png"
    heat_path = Path("heatmaps") / name
    overlay_path = Path("overlays") / name
    heat.save(stage / heat_path)
    overlay.save(stage / overlay_path)
    return classified, heat_path, overlay_path


@torch.inference_mode()
def predict_component(root, out, model_dir, device, replay):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    threshold = float(config["threshold"])
    if not math.isfinite(threshold):
        raise ValueError("Invalid saved threshold")
    samples = list(inference_inputs(root, model_dir, replay))
    if not samples:
        raise ValueError(f"No evaluation images in {root}")
    model = AnomalyDINOModel(encoder_name=config["encoder"])
    model.memory_bank = torch.load(model_dir / "bank.pt", map_location="cpu", weights_only=True)
    model.to(device).eval()
    from anomaly_cli.charts import plot_score_histogram

    rows = []
    scale = 1.5 * threshold if threshold > 0 else 1.0
    component = config.get("component", model_dir.name)
    metrics = dict(component=component, threshold=threshold, heatmap_max=scale,
                   model_dir=str(model_dir), replay=replay, counts={}, flagged={}, flagged_rate={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "predictions"
        for folder in ("classified/OK", "classified/NG", "heatmaps", "overlays"):
            (stage / folder).mkdir(parents=True)
        for index, (group, path) in enumerate(samples, 1):
            result = model(prepare(path, config["size"]).to(device))
            score = result.pred_score.item()
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for {path}")
            flag = int(score > threshold)
            prediction = "NG" if flag else "OK"
            relative = path.relative_to(root)
            outputs = save_visuals(stage, path, relative, prediction, result.anomaly_map,
                                   config["size"], scale, index)
            rows.append((group, str(relative), score, flag, prediction, *outputs))
        for group in sorted({row[0] for row in rows}):
            flags = [row[3] for row in rows if row[0] == group]
            metrics["counts"][group] = len(flags)
            metrics["flagged"][group] = sum(flags)
            metrics["flagged_rate"][group] = sum(flags) / len(flags)
            print(f"{group} flagged: {sum(flags)}/{len(flags)} ({sum(flags)/len(flags):.2%})")
        labels = {"test_ng": 1, "val_ok": 0, "test_ok": 0, "unlabeled": -1}
        plot_score_histogram(np.array([row[2] for row in rows]),
                             np.array([labels[row[0]] for row in rows]), threshold,
                             stage / "score_histogram.png", component=component)
        save_json(stage / "metrics.json", metrics)
        with (stage / "scores.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "path", "raw_score", "flagged", "prediction",
                             "classified_path", "heatmap_path", "overlay_path"])
            writer.writerows(sorted(rows, key=lambda r: -r[2]))
        stage.rename(out)
    print(out)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Component directory or parent of component directories")
    parser.add_argument("--multi-component", action="store_true",
                        help="Process each direct component subdirectory independently")
    parser.add_argument("--regroup-augmented", action="store_true",
                        help="Reassign OK images by original crop, stripping aug_NUMBER_ prefixes")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --regroup-augmented")
    parser.add_argument("--size", type=int, default=252)
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--model-dir", type=Path, help="Predict using saved bank(s), size and threshold")
    parser.add_argument("--replay", action="store_true", help="Evaluate original validation/test assignments from scores.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.size < 28 or args.size % 14 or not 0 < args.quantile < 1:
        parser.error("Use size >= 28 divisible by 14 and quantile between 0 and 1.")
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Dataset directory not found: {root}")
    if args.replay and not args.model_dir:
        parser.error("--replay requires --model-dir")
    if args.model_dir:
        if not args.model_dir.is_dir() or args.regroup_augmented:
            parser.error("Provide an existing model directory without --regroup-augmented.")
        if not args.out:
            parser.error("Set --out to a new directory for predictions.")
    out = args.out or Path("results") / root.name / f"dino_{args.size}"
    if out.exists() or out.is_symlink():
        parser.error(f"{out} already exists. Choose a new --out directory.")
    if out.resolve().is_relative_to(root):
        parser.error("Choose --out outside the dataset directory.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    regroup_seed = args.seed if args.regroup_augmented else None
    def run(part, destination):
        if args.model_dir:
            model_dir = args.model_dir / part.name if args.multi_component else args.model_dir
            return predict_component(part, destination, model_dir, device, args.replay)
        return train_component(part, destination, args.size, args.quantile, device, regroup_seed)

    if not args.multi_component:
        try:
            run(root, out)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return

    parts = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not parts or (root / "train_ok").is_dir():
        parser.error("--multi-component expects a parent directory containing component folders.")
    out.mkdir(parents=True)
    summary = {"source": str(root), "size": args.size, "quantile": args.quantile,
               "device": device, "components": {}, "errors": {}}
    if args.model_dir:
        summary.pop("size")
        summary.pop("quantile")
        summary.update(model_dir=str(args.model_dir), replay=args.replay)
    for index, part in enumerate(parts, 1):
        print(f"[{index}/{len(parts)}] {part.name}", flush=True)
        try:
            result = run(part, out / part.name)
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
