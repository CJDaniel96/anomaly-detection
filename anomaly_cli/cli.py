"""``anomaly-detect`` command line interface.

Three sub-commands mirror the workflow asked for:

    anomaly-detect train      # train a detector and write a checkpoint
    anomaly-detect validate   # evaluate a checkpoint -> metrics
    anomaly-detect visualize  # evaluate a checkpoint -> validation charts

Run ``anomaly-detect <command> --help`` for the full option list.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import DataConfig, RunConfig
from .models import MODEL_NAMES

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
    help="Train, validate and visualise anomalib defect detectors "
    "([bold]patchcore[/], [bold]anomaly_dino[/], [bold]dinomaly[/]).",
)
console = Console()


# --------------------------------------------------------------------------- #
# Reusable option annotations (shared across the sub-commands)
# --------------------------------------------------------------------------- #
ModelOpt = Annotated[str, typer.Option(
    "--model", "-m", help=f"Detector: {', '.join(MODEL_NAMES)}.")]
DatasetOpt = Annotated[str, typer.Option(
    "--dataset", help="Dataset back-end: 'folder' (custom) or 'mvtec'.")]

# folder back-end
NameOpt = Annotated[str, typer.Option("--name", help="Dataset name (folder back-end).")]
RootOpt = Annotated[Optional[str], typer.Option(
    "--data-root", help="Dataset root directory (folder back-end).")]
NormalOpt = Annotated[str, typer.Option(
    "--normal-dir", help="Sub-dir of normal/good training images.")]
AbnormalOpt = Annotated[Optional[str], typer.Option(
    "--abnormal-dir", help="Sub-dir of defective images (used for the test split).")]
NormalTestOpt = Annotated[Optional[str], typer.Option(
    "--normal-test-dir", help="Optional sub-dir of normal images reserved for testing.")]
MaskOpt = Annotated[Optional[str], typer.Option(
    "--mask-dir", help="Optional sub-dir of ground-truth masks (enables pixel metrics).")]

# mvtec back-end
MvtecRootOpt = Annotated[str, typer.Option("--mvtec-root", help="MVTec AD root (mvtec back-end).")]
CategoryOpt = Annotated[Optional[str], typer.Option(
    "--category", help="MVTec category, e.g. 'bottle' (mvtec back-end).")]

# loader / engine
ImageSizeOpt = Annotated[Optional[str], typer.Option(
    "--image-size", help="Input size: '256' or '256x256'. Default: per-model.")]
BatchSizeOpt = Annotated[int, typer.Option("--batch-size", "-b", help="Train/eval batch size.")]
WorkersOpt = Annotated[int, typer.Option("--num-workers", help="DataLoader worker processes.")]
EpochsOpt = Annotated[Optional[int], typer.Option(
    "--max-epochs", help="Override epochs (default: 1 for PatchCore/AnomalyDINO, 50 for Dinomaly).")]
AcceleratorOpt = Annotated[str, typer.Option(
    "--accelerator", help="Lightning accelerator: auto | cpu | gpu | mps.")]
DevicesOpt = Annotated[str, typer.Option("--devices", help="Devices: 'auto', an int, or '0,1'.")]
ResultsOpt = Annotated[str, typer.Option("--results-dir", help="Root directory for outputs.")]
SeedOpt = Annotated[Optional[int], typer.Option("--seed", help="Random seed for reproducibility.")]

# validate / visualize
CkptOpt = Annotated[Optional[str], typer.Option("--ckpt", help="Path to a trained .ckpt file.")]
OutputOpt = Annotated[Optional[str], typer.Option(
    "--output-dir", "-o", help="Where charts are written (default: <results-dir>/charts).")]
SamplesOpt = Annotated[int, typer.Option(
    "--num-samples", "-n", help="Number of images in the qualitative gallery.")]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _parse_image_size(text: Optional[str]) -> Optional[tuple[int, int]]:
    if not text:
        return None
    cleaned = text.lower().replace(" ", "")
    for sep in ("x", ",", "*"):
        if sep in cleaned:
            h, w = cleaned.split(sep, 1)
            return int(h), int(w)
    side = int(cleaned)
    return side, side


def _make_config(**kwargs) -> RunConfig:
    data = DataConfig(
        dataset=kwargs["dataset"],
        name=kwargs["name"],
        root=kwargs["data_root"],
        normal_dir=kwargs["normal_dir"],
        abnormal_dir=kwargs["abnormal_dir"],
        normal_test_dir=kwargs["normal_test_dir"],
        mask_dir=kwargs["mask_dir"],
        mvtec_root=kwargs["mvtec_root"],
        category=kwargs["category"],
        batch_size=kwargs["batch_size"],
        num_workers=kwargs["num_workers"],
    )
    return RunConfig(
        model=kwargs["model"],
        data=data,
        image_size=_parse_image_size(kwargs.get("image_size")),
        max_epochs=kwargs.get("max_epochs"),
        accelerator=kwargs["accelerator"],
        devices=kwargs["devices"],
        results_dir=kwargs["results_dir"],
        seed=kwargs.get("seed"),
        ckpt=kwargs.get("ckpt"),
        output_dir=kwargs.get("output_dir"),
        num_samples=kwargs.get("num_samples", 12),
    )


def _normalise_metrics(metrics) -> dict:
    """anomalib returns a list-of-dicts from test/train; flatten to one dict."""
    if isinstance(metrics, list):
        merged: dict = {}
        for entry in metrics:
            if isinstance(entry, dict):
                merged.update(entry)
        return merged
    return metrics if isinstance(metrics, dict) else {"result": metrics}


def _print_metrics(metrics: dict, title: str) -> None:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key, value in sorted(metrics.items()):
        try:
            table.add_row(key, f"{float(value):.4f}")
        except (TypeError, ValueError):
            table.add_row(key, str(value))
    console.print(table)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def _fail(message: str) -> None:
    console.print(f"[bold red]Error:[/] {message}")
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
@app.command()
def train(
    model: ModelOpt = "patchcore",
    dataset: DatasetOpt = "folder",
    name: NameOpt = "defect",
    data_root: RootOpt = None,
    normal_dir: NormalOpt = "normal",
    abnormal_dir: AbnormalOpt = "abnormal",
    normal_test_dir: NormalTestOpt = None,
    mask_dir: MaskOpt = None,
    mvtec_root: MvtecRootOpt = "datasets/MVTecAD",
    category: CategoryOpt = None,
    image_size: ImageSizeOpt = None,
    batch_size: BatchSizeOpt = 32,
    num_workers: WorkersOpt = 8,
    max_epochs: EpochsOpt = None,
    accelerator: AcceleratorOpt = "auto",
    devices: DevicesOpt = "auto",
    results_dir: ResultsOpt = "results",
    seed: SeedOpt = None,
    visualize_after: Annotated[bool, typer.Option(
        "--visualize/--no-visualize",
        help="Also render validation charts once training finishes.")] = True,
    num_samples: SamplesOpt = 12,
) -> None:
    """Train a detector, run the test split and write a checkpoint."""
    from . import runner

    cfg = _make_config(**locals())
    console.print(f"[bold green]Training[/] [cyan]{cfg.model}[/] on dataset "
                  f"[cyan]{cfg.data.dataset}[/] ...")
    try:
        result = runner.run_train(cfg)
    except Exception as exc:  # surface a clean message, not a stack trace
        _fail(str(exc))

    metrics = _normalise_metrics(result["metrics"])
    _print_metrics(metrics, "Test metrics")

    ckpt = result["ckpt"]
    if ckpt:
        console.print(f"[bold]Checkpoint:[/] {ckpt}")
    _save_json(Path(cfg.results_dir) / "train_metrics.json",
               {"model": cfg.model, "checkpoint": str(ckpt), "metrics": metrics})

    if visualize_after and ckpt:
        out_dir = cfg.output_dir or str(Path(cfg.results_dir) / "charts")
        _render_charts(
            cfg=cfg,
            engine=result["engine"],
            model=result["model"],
            datamodule=result["datamodule"],
            output_dir=out_dir,
        )


@app.command()
def validate(
    model: ModelOpt = "patchcore",
    ckpt: CkptOpt = None,
    dataset: DatasetOpt = "folder",
    name: NameOpt = "defect",
    data_root: RootOpt = None,
    normal_dir: NormalOpt = "normal",
    abnormal_dir: AbnormalOpt = "abnormal",
    normal_test_dir: NormalTestOpt = None,
    mask_dir: MaskOpt = None,
    mvtec_root: MvtecRootOpt = "datasets/MVTecAD",
    category: CategoryOpt = None,
    image_size: ImageSizeOpt = None,
    batch_size: BatchSizeOpt = 32,
    num_workers: WorkersOpt = 8,
    accelerator: AcceleratorOpt = "auto",
    devices: DevicesOpt = "auto",
    results_dir: ResultsOpt = "results",
    seed: SeedOpt = None,
) -> None:
    """Evaluate a trained checkpoint on the test split and report metrics."""
    from . import runner

    if not ckpt:
        _fail("--ckpt is required for validation.")

    cfg = _make_config(**locals())
    console.print(f"[bold green]Validating[/] [cyan]{cfg.model}[/] "
                  f"from [cyan]{ckpt}[/] ...")
    try:
        result = runner.run_validate(cfg)
    except Exception as exc:
        _fail(str(exc))

    metrics = _normalise_metrics(result["metrics"])
    _print_metrics(metrics, "Validation metrics")
    _save_json(Path(cfg.results_dir) / "validation_metrics.json",
               {"model": cfg.model, "checkpoint": ckpt, "metrics": metrics})


@app.command()
def visualize(
    model: ModelOpt = "patchcore",
    ckpt: CkptOpt = None,
    dataset: DatasetOpt = "folder",
    name: NameOpt = "defect",
    data_root: RootOpt = None,
    normal_dir: NormalOpt = "normal",
    abnormal_dir: AbnormalOpt = "abnormal",
    normal_test_dir: NormalTestOpt = None,
    mask_dir: MaskOpt = None,
    mvtec_root: MvtecRootOpt = "datasets/MVTecAD",
    category: CategoryOpt = None,
    image_size: ImageSizeOpt = None,
    batch_size: BatchSizeOpt = 32,
    num_workers: WorkersOpt = 8,
    accelerator: AcceleratorOpt = "auto",
    devices: DevicesOpt = "auto",
    results_dir: ResultsOpt = "results",
    seed: SeedOpt = None,
    output_dir: OutputOpt = None,
    num_samples: SamplesOpt = 12,
) -> None:
    """Generate validation charts (ROC, PR, histogram, confusion, gallery)."""
    from . import runner

    if not ckpt:
        _fail("--ckpt is required for visualisation.")

    cfg = _make_config(**locals())
    console.print(f"[bold green]Visualising[/] [cyan]{cfg.model}[/] "
                  f"from [cyan]{ckpt}[/] ...")
    try:
        result = runner.run_predict(cfg)
    except Exception as exc:
        _fail(str(exc))

    out_dir = cfg.output_dir or str(Path(cfg.results_dir) / "charts")
    _render_charts_from_predictions(
        predictions=result["predictions"],
        threshold=result["threshold"],
        model_name=cfg.model,
        output_dir=out_dir,
        num_samples=cfg.num_samples,
    )


# --------------------------------------------------------------------------- #
# Chart rendering helpers (shared by train --visualize and visualize)
# --------------------------------------------------------------------------- #
def _render_charts(*, cfg, engine, model, datamodule, output_dir: str) -> None:
    predictions = engine.predict(model=model, datamodule=datamodule)
    from .runner import get_image_threshold

    _render_charts_from_predictions(
        predictions=predictions,
        threshold=get_image_threshold(model),
        model_name=cfg.model,
        output_dir=output_dir,
        num_samples=cfg.num_samples,
    )


def _render_charts_from_predictions(
    *, predictions, threshold, model_name, output_dir: str, num_samples: int
) -> None:
    from . import charts

    summary = charts.generate_all(
        predictions,
        output_dir,
        threshold=threshold,
        num_samples=num_samples,
        model_name=model_name,
    )

    table = Table(title="Validation charts", header_style="bold cyan")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key in ("image_AUROC", "image_AP", "pixel_AUROC", "image_threshold",
                "num_images", "num_normal", "num_anomalous"):
        value = summary.get(key)
        if value is None:
            continue
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    console.print(table)
    console.print(f"[bold green]Charts written to[/] {output_dir}")


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
