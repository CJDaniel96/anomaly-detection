"""Reproducible AOI dataset splits, independent of the training stack."""
from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import typer

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def images(root: Path) -> list[Path]:
    return sorted(p.relative_to(root) for p in root.rglob("*")
                  if p.suffix.lower() in EXTENSIONS and p.is_file() and not p.name.startswith("._"))


def allocate(groups: dict[str, list[Path]], counts: dict[str, int], rng: random.Random):
    """Solve for how many whole groups of each size go into each split."""
    import numpy as np
    from scipy.optimize import LinearConstraint, milp

    buckets = defaultdict(list)
    for key, paths in groups.items():
        buckets[len(paths)].append(key)
    sizes = sorted(buckets)
    for keys in buckets.values():
        rng.shuffle(keys)

    # One integer per (split, size), even for many thousands of PCB IDs.
    targets = list(counts.values())
    demand = np.kron(np.eye(len(targets)), sizes)
    supply = np.tile(np.eye(len(sizes)), (1, len(targets)))
    result = milp(
        c=np.zeros(demand.shape[1]), integrality=1,
        constraints=[
            LinearConstraint(demand, targets, targets),
            LinearConstraint(supply, 0, [len(buckets[s]) for s in sizes]),
        ],
        options={"time_limit": 30},
    )
    if result.status == 2:
        raise ValueError(f"Cannot meet exact counts with whole groups. Group sizes: {sizes[:20]}")
    if not result.success:
        raise ValueError(f"Group allocation failed: {result.message}")
    plan = result.x.round().astype(int).reshape(len(targets), -1)
    for split, row in zip(counts, plan):
        for size, amount in zip(sizes, row):
            for _ in range(amount):
                key = buckets[size].pop()
                for path in groups[key]:
                    yield split, path, key


def resolve_counts(requested: dict[str, str], available: int) -> dict[str, int]:
    """Round the combined quota half up, then assign the largest remainders."""
    quotas = {}
    percent = Fraction(0)
    for name, value in requested.items():
        if re.fullmatch(r"[0-9]+", value):
            quotas[name] = Fraction(value)
        elif re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", value):
            rate = Fraction(value[:-1])
            percent += rate
            quotas[name] = available * rate / 100
        else:
            raise typer.BadParameter("Expected a count or percentage, e.g. 500 or 2.5%.",
                                     param_hint=f"--{name.removesuffix('_ok')}-count")
    if percent > 100:
        raise typer.BadParameter("Combined percentages cannot exceed 100%.")
    total = sum(quotas.values())
    if total > available:
        raise typer.BadParameter(f"Requested {float(total):g} OK images, found {available}.")
    counts = {name: int(q) for name, q in quotas.items()}
    extra = int(total + Fraction(1, 2)) - sum(counts.values())
    ranked = sorted(quotas, key=lambda name: quotas[name] - counts[name], reverse=True)
    for name in ranked[:extra]:
        counts[name] += 1
    if not any(counts.values()):
        raise typer.BadParameter("Request at least one OK image after rounding.")
    return counts


def split(
    source: Path = typer.Option(..., exists=True, file_okay=False, help="OK image directory, scanned recursively."),
    output: Path = typer.Option(..., help="New dataset directory."),
    train_count: str = typer.Option(..., help="OK image count or percentage, e.g. 500 or 2.5%."),
    cal_count: str = typer.Option("0", help="OK image count or percentage, e.g. 500 or 2.5%."),
    val_count: str = typer.Option("0", help="OK image count or percentage, e.g. 500 or 2.5%."),
    test_count: str = typer.Option("0", help="OK image count or percentage, e.g. 500 or 2.5%."),
    strategy: str = typer.Option("random", "--strategy", "--method", help="random or group"),
    group_regex: str | None = typer.Option(None, help="Capture group ID from filename, e.g. '(LOT[0-9]+)'."),
    ng_source: Path | None = typer.Option(None, exists=True, file_okay=False, help="Copy all NG images to test_ng."),
    seed: int = 42,
    mode: str = typer.Option("copy", help="copy or symlink"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Check allocation without writing files."),
):
    """Split OK images by count or percent. Group keeps each top-level folder together."""
    strategy = strategy.lower()
    requested = dict(train_ok=train_count, cal_ok=cal_count, val_ok=val_count, test_ok=test_count)
    source, output = source.resolve(), output.absolute()
    roots = [source]
    if ng_source:
        ng_source = ng_source.resolve()
        roots.append(ng_source)
    if strategy not in ("random", "group") or mode not in ("copy", "symlink"):
        raise typer.BadParameter("Use --strategy random|group and --mode copy|symlink.")
    if group_regex is not None and strategy != "group":
        raise typer.BadParameter("--group-regex requires --strategy group.")
    if output.exists() or output.is_symlink():
        raise typer.BadParameter("Output already exists. Choose a new directory.")
    if any(output.resolve().is_relative_to(root) for root in roots):
        raise typer.BadParameter("Output must be outside the source directories.")
    if ng_source and (ng_source.is_relative_to(source) or source.is_relative_to(ng_source)):
        raise typer.BadParameter("OK and NG directories must be disjoint.")

    paths = images(source)
    counts = resolve_counts(requested, len(paths))
    unused = len(paths) - sum(counts.values())
    rng = random.Random(seed)
    rows = []
    if strategy == "random":
        rng.shuffle(paths)
        for name, count in counts.items():
            rows.extend((name, paths.pop(), "") for _ in range(count))
    else:
        try:
            pattern = re.compile(group_regex) if group_regex is not None else None
        except re.error as exc:
            raise typer.BadParameter(str(exc), param_hint="--group-regex") from exc
        if pattern and pattern.groups != 1:
            raise typer.BadParameter("--group-regex needs exactly one capture group.")
        groups = defaultdict(list)
        for path in paths:
            if pattern:
                match = pattern.search(path.name)
                key = match.group(1) if match else None
            else:
                key = path.parts[0] if len(path.parts) > 1 else None
            if not key:
                raise typer.BadParameter(f"No group for {path}. Use subfolders or --group-regex.")
            groups[key].append(path)
        try:
            rows = list(allocate(groups, counts, rng))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    ng = images(ng_source) if ng_source else []
    rows.extend(("test_ng", p, "") for p in ng)
    counts["test_ng"] = len(ng)
    summary = dict(strategy=strategy, seed=seed, mode=mode, group_regex=group_regex,
                   source=str(source), ng_source=str(ng_source) if ng_source else None,
                   requested=requested, counts=counts, unused_ok=unused)
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))
    if dry_run:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for name in counts:
            (stage / name).mkdir(parents=True)
        with (stage / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "group", "source", "destination"])
            for name, path, key in rows:
                src = (ng_source if name == "test_ng" else source) / path
                dst = stage / name / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                if mode == "copy":
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src)
                writer.writerow([name, key, src, dst.relative_to(stage)])
        (stage / "split_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        stage.rename(output)
    typer.echo(f"Dataset written to {output}")
