"""Typed configuration objects shared by the CLI commands.

Keeping the runtime configuration in dataclasses decouples the Typer layer
(argument parsing / presentation) from the orchestration layer
(:mod:`anomaly_cli.runner`).  The CLI builds one of these from the parsed
options and hands it to the runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DataConfig:
    """Where the images live and how to load them.

    Two dataset back-ends are supported:

    * ``folder`` – a custom defect-detection dataset organised on disk
      (``normal`` / ``abnormal`` / optional ground-truth ``masks``).  This is
      the common case for real projects.
    * ``mvtec`` – the MVTec AD benchmark, handy for smoke-testing the whole
      pipeline end-to-end (anomalib can download it automatically).
    """

    dataset: str = "folder"

    # --- folder back-end -------------------------------------------------
    name: str = "defect"
    root: Optional[str] = None
    normal_dir: str = "normal"
    abnormal_dir: Optional[str] = "abnormal"
    normal_test_dir: Optional[str] = None
    mask_dir: Optional[str] = None

    # --- mvtec back-end --------------------------------------------------
    mvtec_root: str = "datasets/MVTecAD"
    category: Optional[str] = None

    # --- loader ----------------------------------------------------------
    batch_size: int = 32
    num_workers: int = 8


@dataclass
class RunConfig:
    """A complete description of a single CLI invocation."""

    model: str
    data: DataConfig
    image_size: Optional[tuple[int, int]] = None
    max_epochs: Optional[int] = None  # ``None`` -> per-model default
    accelerator: str = "auto"
    devices: str = "auto"
    results_dir: str = "results"
    seed: Optional[int] = None

    # validation / visualisation only
    ckpt: Optional[str] = None
    output_dir: Optional[str] = None
    num_samples: int = 12
