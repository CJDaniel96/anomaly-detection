"""Anomaly / defect detection CLI built on top of anomalib.

Supported detectors: PatchCore, AnomalyDINO, Dinomaly.

The public surface is intentionally tiny – everything is driven through the
:mod:`anomaly_cli.cli` Typer application (``anomaly-detect`` / ``python -m
anomaly_cli``).  Heavy third-party imports (torch, anomalib, matplotlib) are
deferred into the functions that need them so that ``--help`` stays fast and
does not require the full stack to be installed.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
