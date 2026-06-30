"""Build anomalib datamodules from a :class:`~anomaly_cli.config.DataConfig`."""

from __future__ import annotations

from .config import DataConfig


def build_datamodule(data: DataConfig, seed: int | None = None):
    """Return a configured (but not yet ``setup``) anomalib datamodule."""
    if data.dataset.lower() == "mvtec":
        return _build_mvtec(data)
    if data.dataset.lower() == "folder":
        return _build_folder(data, seed=seed)
    raise ValueError(
        f"Unknown dataset back-end {data.dataset!r}; expected 'folder' or 'mvtec'."
    )


def _build_folder(data: DataConfig, seed: int | None = None):
    from anomalib.data import Folder

    if data.root is None:
        raise ValueError("--data-root is required for the 'folder' dataset.")

    return Folder(
        name=data.name,
        root=data.root,
        normal_dir=data.normal_dir,
        abnormal_dir=data.abnormal_dir,
        normal_test_dir=data.normal_test_dir,
        mask_dir=data.mask_dir,
        normal_split_ratio=data.normal_split_ratio,
        train_batch_size=data.batch_size,
        eval_batch_size=data.batch_size,
        num_workers=data.num_workers,
        test_split_mode=data.test_split_mode,
        test_split_ratio=data.test_split_ratio,
        val_split_mode=data.val_split_mode,
        val_split_ratio=data.val_split_ratio,
        seed=seed,
    )


def _build_mvtec(data: DataConfig):
    # MVTec was renamed ``MVTecAD`` in anomalib 2.x; fall back for older installs.
    try:
        from anomalib.data import MVTecAD as _Dataset
    except ImportError:  # pragma: no cover - depends on anomalib version
        from anomalib.data import MVTec as _Dataset

    if not data.category:
        raise ValueError("--category is required for the 'mvtec' dataset (e.g. 'bottle').")

    return _Dataset(
        root=data.mvtec_root,
        category=data.category,
        train_batch_size=data.batch_size,
        eval_batch_size=data.batch_size,
        num_workers=data.num_workers,
    )
