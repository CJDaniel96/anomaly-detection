"""Factory for the supported anomalib detectors.

Only three models are exposed by design (PatchCore, AnomalyDINO, Dinomaly) but
adding another anomalib model is a one-line change in ``_MODELS``.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

# user-facing name -> anomalib class name (as exported by ``anomalib.models``)
_MODELS: dict[str, str] = {
    "patchcore": "Patchcore",
    "anomaly_dino": "AnomalyDINO",
    "dinomaly": "Dinomaly",
}

# friendly aliases so the CLI is forgiving about spelling / separators
_ALIASES: dict[str, str] = {
    "patch_core": "patchcore",
    "patch-core": "patchcore",
    "anomalydino": "anomaly_dino",
    "anomaly-dino": "anomaly_dino",
    "dino": "anomaly_dino",
    "dianomaly": "dinomaly",  # common typo of the CVPR'25 model name
}

MODEL_NAMES: tuple[str, ...] = tuple(_MODELS.keys())

# Memory-bank / feature-matching models converge in a single pass, whereas
# Dinomaly is trained by reconstruction and needs several epochs.
_DEFAULT_MAX_EPOCHS: dict[str, int] = {
    "patchcore": 1,
    "anomaly_dino": 1,
    "dinomaly": 50,
}

# Models that rely on a DINOv2 backbone require input sizes divisible by 14.
_DINO_BASED = {"anomaly_dino", "dinomaly"}


def normalize_model_name(name: str) -> str:
    """Map a user supplied name to a canonical key, raising on unknown input."""
    key = name.strip().lower().replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in _MODELS:
        raise ValueError(
            f"Unknown model {name!r}. Choose one of: {', '.join(MODEL_NAMES)}."
        )
    return key


def default_max_epochs(name: str) -> int:
    """The sensible default number of epochs for ``name``."""
    return _DEFAULT_MAX_EPOCHS[normalize_model_name(name)]


def build_model(
    name: str,
    image_size: Optional[tuple[int, int]] = None,
    **kwargs: Any,
):
    """Instantiate an anomalib ``AnomalibModule`` for ``name``.

    Parameters
    ----------
    name:
        ``patchcore`` | ``anomaly_dino`` | ``dinomaly`` (aliases accepted).
    image_size:
        Optional ``(height, width)``.  When given we build the model's
        pre-processor explicitly so every image is resized to that size; when
        omitted each model uses its own documented default (256x256 for
        PatchCore, the DINOv2-native size for the others).
    kwargs:
        Forwarded verbatim to the model constructor (e.g. ``backbone=...`` or
        ``coreset_sampling_ratio=...`` for PatchCore).
    """
    key = normalize_model_name(name)

    import anomalib.models as models  # deferred: pulls torch

    model_cls = getattr(models, _MODELS[key])

    model_kwargs: dict[str, Any] = {}
    if image_size is not None:
        if key in _DINO_BASED and (image_size[0] % 14 or image_size[1] % 14):
            warnings.warn(
                f"{key!r} uses a DINOv2 backbone which expects an input size "
                f"divisible by 14; got {image_size}. anomalib may pad/resize, "
                "but for best results pick a multiple of 14 (e.g. 224, 252, 448).",
                stacklevel=2,
            )
        # ``configure_pre_processor`` is a classmethod on every AnomalibModule.
        model_kwargs["pre_processor"] = model_cls.configure_pre_processor(
            image_size=image_size,
        )

    model_kwargs.update(kwargs)
    return model_cls(**model_kwargs)
