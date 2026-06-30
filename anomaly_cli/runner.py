"""Orchestration layer: turn a :class:`RunConfig` into anomalib calls.

This module owns the lifecycle of the anomalib ``Engine`` and is the single
place that knows how the three high-level operations map onto anomalib's API:

* :func:`run_train`    -> ``Engine.train`` (fit + test, writes a checkpoint)
* :func:`run_validate` -> ``Engine.test``  (metrics for an existing checkpoint)
* :func:`run_predict`  -> ``Engine.predict`` (per-image outputs for charts)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .config import RunConfig
from .datamodules import build_datamodule
from .models import build_model, default_max_epochs


# --------------------------------------------------------------------------- #
# Engine helpers
# --------------------------------------------------------------------------- #
def _maybe_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    try:
        from lightning.pytorch import seed_everything
    except Exception:  # pragma: no cover - older lightning layout
        try:
            from pytorch_lightning import seed_everything
        except Exception:
            return
    seed_everything(seed, workers=True)


def _coerce_devices(devices: str | int):
    """Lightning accepts ``"auto"``, an int, or a list; normalise the string."""
    if isinstance(devices, int):
        return devices
    value = str(devices).strip()
    if value.lower() == "auto":
        return "auto"
    if "," in value:
        return [int(p) for p in value.split(",") if p.strip()]
    try:
        return int(value)
    except ValueError:
        return value


def build_engine(
    *,
    results_dir: str | Path,
    max_epochs: int,
    accelerator: str = "auto",
    devices: str | int = "auto",
    seed: Optional[int] = None,
    extra_trainer_kwargs: Optional[dict[str, Any]] = None,
):
    from anomalib.engine import Engine

    _maybe_seed(seed)

    trainer_kwargs: dict[str, Any] = {
        "accelerator": accelerator,
        "devices": _coerce_devices(devices),
        "max_epochs": max_epochs,
    }
    if extra_trainer_kwargs:
        trainer_kwargs.update(extra_trainer_kwargs)

    return Engine(default_root_dir=str(results_dir), **trainer_kwargs)


def find_checkpoint(engine, results_dir: str | Path) -> Optional[Path]:
    """Best-effort recovery of the checkpoint anomalib just wrote."""
    try:
        cb = engine.trainer.checkpoint_callback
        if cb is not None and getattr(cb, "best_model_path", ""):
            return Path(cb.best_model_path)
    except Exception:
        pass
    candidates = sorted(
        Path(results_dir).rglob("*.ckpt"), key=lambda p: p.stat().st_mtime
    )
    return candidates[-1] if candidates else None


def get_image_threshold(model) -> Optional[float]:
    """Read the adaptive image-level threshold learned during fit, if exposed."""
    pp = getattr(model, "post_processor", None)
    if pp is None:
        return None
    for attr in ("image_threshold", "_image_threshold"):
        value = getattr(pp, attr, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            for inner in ("value", "threshold"):
                got = getattr(value, inner, None)
                if got is not None:
                    try:
                        return float(got)
                    except (TypeError, ValueError):
                        pass
    return None


# --------------------------------------------------------------------------- #
# High-level operations
# --------------------------------------------------------------------------- #
def _resolved_epochs(cfg: RunConfig) -> int:
    return cfg.max_epochs if cfg.max_epochs is not None else default_max_epochs(cfg.model)


def run_train(cfg: RunConfig) -> dict[str, Any]:
    """Fit the model, run the test split and return artefacts + metrics."""
    datamodule = build_datamodule(cfg.data, seed=cfg.seed)
    model = build_model(cfg.model, image_size=cfg.image_size)
    engine = build_engine(
        results_dir=cfg.results_dir,
        max_epochs=_resolved_epochs(cfg),
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        seed=cfg.seed,
    )

    # ``Engine.train`` runs fit followed by test and returns the test metrics.
    metrics = engine.train(model=model, datamodule=datamodule)
    ckpt = find_checkpoint(engine, cfg.results_dir)

    return {
        "metrics": metrics,
        "ckpt": ckpt,
        "model": model,
        "engine": engine,
        "datamodule": datamodule,
    }


def run_validate(cfg: RunConfig) -> dict[str, Any]:
    """Evaluate an existing checkpoint on the test split."""
    if not cfg.ckpt:
        raise ValueError("A checkpoint (--ckpt) is required for validation.")

    datamodule = build_datamodule(cfg.data, seed=cfg.seed)
    model = build_model(cfg.model, image_size=cfg.image_size)
    engine = build_engine(
        results_dir=cfg.results_dir,
        max_epochs=1,
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        seed=cfg.seed,
    )

    metrics = engine.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt)
    return {
        "metrics": metrics,
        "model": model,
        "engine": engine,
        "datamodule": datamodule,
    }


def run_predict(cfg: RunConfig) -> dict[str, Any]:
    """Produce per-image predictions (scores, anomaly maps, masks)."""
    if not cfg.ckpt:
        raise ValueError("A checkpoint (--ckpt) is required for visualisation.")

    datamodule = build_datamodule(cfg.data, seed=cfg.seed)
    model = build_model(cfg.model, image_size=cfg.image_size)
    engine = build_engine(
        results_dir=cfg.results_dir,
        max_epochs=1,
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        seed=cfg.seed,
    )

    predictions = engine.predict(
        model=model, datamodule=datamodule, ckpt_path=cfg.ckpt
    )
    return {
        "predictions": predictions,
        "model": model,
        "engine": engine,
        "datamodule": datamodule,
        "threshold": get_image_threshold(model),
    }
