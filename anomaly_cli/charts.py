"""Validation visualisations built from anomalib prediction batches.

``anomalib`` already renders per-image heatmaps during ``test``; this module
adds the *quantitative* charts a reviewer usually wants when judging a defect
detector, plus a compact qualitative gallery:

* ``roc_curve.png``          – image-level ROC + AUROC
* ``pr_curve.png``           – image-level precision/recall + average precision
* ``score_histogram.png``    – anomaly-score distribution (normal vs defect)
* ``confusion_matrix.png``   – at the model's operating threshold
* ``pixel_roc_curve.png``    – pixel-level ROC (only if masks are available)
* ``qualitative_samples.png``– input | heatmap | predicted mask | GT mask
* ``summary.json``           – machine-readable headline metrics

Everything is derived from the :class:`ImageRecord`s collected from the
prediction batches, so it works identically for every model.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "anomaly-cli-matplotlib"))

import matplotlib

matplotlib.use("Agg")  # headless: never try to open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_NORMAL, _ANOMALY = 0, 1


# --------------------------------------------------------------------------- #
# Collecting predictions into a flat, numpy-friendly representation
# --------------------------------------------------------------------------- #
@dataclass
class ImageRecord:
    path: Optional[str]
    score: float
    gt_label: Optional[int]
    pred_label: Optional[int]
    anomaly_map: Optional[np.ndarray]  # (H, W) float
    pred_mask: Optional[np.ndarray]    # (H, W) bool/uint
    gt_mask: Optional[np.ndarray]      # (H, W) {0, 1}


def _to_numpy(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().float().numpy()
    except Exception:
        pass
    return np.asarray(value)


def _slice_map(arr: Optional[np.ndarray], i: int) -> Optional[np.ndarray]:
    """Pull image ``i`` out of a (B, [C,] H, W) array and squeeze to (H, W)."""
    if arr is None:
        return None
    item = arr[i] if arr.ndim >= 3 else arr
    return np.squeeze(item)


def _scalar(arr: Optional[np.ndarray], i: int) -> Optional[float]:
    if arr is None:
        return None
    flat = np.ravel(arr)
    return float(flat[i]) if i < flat.size else None


def collect_records(predictions) -> list[ImageRecord]:
    """Flatten a list of anomalib ``ImageBatch`` objects into per-image records."""
    records: list[ImageRecord] = []
    if not predictions:
        return records

    for batch in predictions:
        scores = _to_numpy(getattr(batch, "pred_score", None))
        gt_labels = _to_numpy(getattr(batch, "gt_label", None))
        pred_labels = _to_numpy(getattr(batch, "pred_label", None))
        anomaly_maps = _to_numpy(getattr(batch, "anomaly_map", None))
        pred_masks = _to_numpy(getattr(batch, "pred_mask", None))
        gt_masks = _to_numpy(getattr(batch, "gt_mask", None))
        paths = getattr(batch, "image_path", None)

        if scores is not None:
            n = max(1, np.ravel(scores).size)
        elif isinstance(paths, (list, tuple)):
            n = len(paths)
        else:
            n = 1

        for i in range(n):
            if isinstance(paths, (list, tuple)):
                path = paths[i] if i < len(paths) else None
            else:
                path = paths if isinstance(paths, str) else None

            gt = _scalar(gt_labels, i)
            pred = _scalar(pred_labels, i)
            records.append(
                ImageRecord(
                    path=path,
                    score=_scalar(scores, i) or 0.0,
                    gt_label=int(gt) if gt is not None else None,
                    pred_label=int(pred) if pred is not None else None,
                    anomaly_map=_slice_map(anomaly_maps, i),
                    pred_mask=_slice_map(pred_masks, i),
                    gt_mask=_slice_map(gt_masks, i),
                )
            )
    return records


def _label_arrays(records: list[ImageRecord]):
    scores = np.array([r.score for r in records], dtype=float)
    gt = np.array([r.gt_label if r.gt_label is not None else -1 for r in records])
    pred = np.array([r.pred_label if r.pred_label is not None else -1 for r in records])
    return scores, gt, pred


# --------------------------------------------------------------------------- #
# Individual charts (each returns the headline metric or ``None`` when skipped)
# --------------------------------------------------------------------------- #
def plot_roc(scores, gt, out: Path) -> Optional[float]:
    from sklearn.metrics import auc, roc_curve

    mask = gt >= 0
    y, x = gt[mask], scores[mask]
    if np.unique(y).size < 2:
        return None

    fpr, tpr, _ = roc_curve(y, x)
    score = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"AUROC = {score:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="Image-level ROC", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return score


def plot_pr(scores, gt, out: Path) -> Optional[float]:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    mask = gt >= 0
    y, x = gt[mask], scores[mask]
    if np.unique(y).size < 2:
        return None

    precision, recall, _ = precision_recall_curve(y, x)
    ap = float(average_precision_score(y, x))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, color="#d62728", lw=2, label=f"AP = {ap:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Image-level Precision-Recall", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return ap


def plot_score_histogram(scores, gt, threshold: Optional[float], out: Path, *, component: str = '') -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    lo, hi = float(scores.min()), float(scores.max())
    if lo == hi:
        margin = max(0.001, abs(lo) * 0.05)
        lo, hi = lo - margin, hi + margin
    bins = np.linspace(lo, hi, min(40, max(5, int(np.sqrt(scores.size)))) + 1)
    has_labels = np.unique(gt[gt >= 0]).size >= 1

    if has_labels:
        normal = scores[gt == _NORMAL]
        anomaly = scores[gt == _ANOMALY]
        if normal.size:
            ax.hist(normal, bins=bins, alpha=0.6, color="#2ca02c", label="normal")
        if anomaly.size:
            ax.hist(anomaly, bins=bins, alpha=0.6, color="#d62728", label="defect")
    else:
        ax.hist(scores, bins=bins, alpha=0.7, color="#1f77b4", label="all images")

    if threshold is not None:
        ax.axvline(threshold, color="black", ls="--", lw=1.5,
                   label=f"threshold = {threshold:.5g}")

    title = f"{component}  |  " if component else ""
    ax.set(xlabel="Anomaly score", ylabel="Image count",
           title=f"{title}Anomaly score distribution  (n={scores.size})")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(gt, pred, out: Path) -> Optional[dict]:
    from sklearn.metrics import confusion_matrix

    mask = (gt >= 0) & (pred >= 0)
    if not mask.any() or np.unique(gt[mask]).size < 2:
        return None

    cm = confusion_matrix(gt[mask], pred[mask], labels=[_NORMAL, _ANOMALY])
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["normal", "defect"], yticklabels=["normal", "defect"],
        xlabel="predicted", ylabel="ground truth", title="Confusion matrix",
    )
    thresh = cm.max() / 2.0
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f"{cm[r, c]}", ha="center", va="center",
                    color="white" if cm[r, c] > thresh else "black", fontsize=14)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

    tn, fp, fn, tp = cm.ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _resize_map(amap: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Min-max normalise to [0, 1] and resize to ``(H, W)`` with PIL."""
    from PIL import Image

    a = amap.astype(float)
    span = a.max() - a.min()
    a = (a - a.min()) / (span + 1e-8)
    h, w = hw
    if a.shape != (h, w):
        a = np.asarray(
            Image.fromarray((a * 255).astype("uint8")).resize((w, h))
        ).astype(float) / 255.0
    return a


def _load_record_image(rec: ImageRecord) -> np.ndarray:
    from PIL import Image

    if rec.path and Path(rec.path).exists():
        return np.asarray(Image.open(rec.path).convert("RGB"))
    if rec.anomaly_map is not None:
        return np.squeeze(rec.anomaly_map)
    return np.zeros((64, 64))


def _safe_filename(text: str) -> str:
    safe = [
        char if char.isascii() and (char.isalnum() or char in "._-") else "_"
        for char in text
    ]
    return "".join(safe).strip("._") or "image"


def plot_pixel_roc(records, out: Path, max_pixels: int = 3_000_000) -> Optional[float]:
    from sklearn.metrics import auc, roc_curve

    y_parts, x_parts = [], []
    for r in records:
        if r.gt_mask is None or r.anomaly_map is None:
            continue
        gt = (np.squeeze(r.gt_mask) > 0).astype(np.uint8)
        amap = _resize_map(r.anomaly_map, gt.shape)
        y_parts.append(gt.ravel())
        x_parts.append(amap.ravel())

    if not y_parts:
        return None

    y = np.concatenate(y_parts)
    x = np.concatenate(x_parts)
    if np.unique(y).size < 2:
        return None

    # subsample for tractability on large test sets
    if y.size > max_pixels:
        rng = np.random.default_rng(0)
        idx = rng.choice(y.size, size=max_pixels, replace=False)
        y, x = y[idx], x[idx]

    fpr, tpr, _ = roc_curve(y, x)
    score = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#9467bd", lw=2, label=f"pixel AUROC = {score:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="Pixel-level ROC", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return score


def _select_samples(records: list[ImageRecord], n: int) -> list[ImageRecord]:
    labelled = [r for r in records if r.gt_label is not None]
    if labelled:
        anomalies = sorted(
            (r for r in records if r.gt_label == _ANOMALY),
            key=lambda r: r.score, reverse=True,
        )
        normals = sorted(
            (r for r in records if r.gt_label == _NORMAL), key=lambda r: r.score
        )
        if not normals:
            return anomalies[:n]
        if not anomalies:
            return normals[:n]
        half = max(1, n // 2)
        chosen = anomalies[:half] + normals[: n - len(anomalies[:half])]
        return chosen[:n]
    # unlabelled: show the most anomalous images
    return sorted(records, key=lambda r: r.score, reverse=True)[:n]


def plot_qualitative(records: list[ImageRecord], out: Path, n: int = 12) -> int:
    samples = _select_samples(records, n)
    if not samples:
        return 0

    has_gt_mask = any(r.gt_mask is not None for r in samples)
    cols = 4 if has_gt_mask else 3  # input | heatmap | pred mask [| gt mask]
    rows = len(samples)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = np.atleast_2d(axes)

    col_titles = ["input", "anomaly map", "pred mask"] + (["gt mask"] if has_gt_mask else [])

    for row, rec in enumerate(samples):
        # --- load the original image (fall back to the anomaly map) -------
        image = _load_record_image(rec)
        hw = image.shape[:2]

        tag = {None: "?", _NORMAL: "normal", _ANOMALY: "defect"}.get(rec.gt_label, "?")
        pred_tag = {None: "?", _NORMAL: "normal", _ANOMALY: "defect"}.get(rec.pred_label, "?")

        axes[row, 0].imshow(image, cmap="gray" if image.ndim == 2 else None)
        axes[row, 0].set_ylabel(f"gt={tag}\npred={pred_tag}\nscore={rec.score:.3f}",
                                fontsize=9, rotation=0, ha="right", va="center", labelpad=40)

        # --- anomaly heatmap overlaid on the input ------------------------
        axes[row, 1].imshow(image, cmap="gray" if image.ndim == 2 else None)
        if rec.anomaly_map is not None:
            heat = _resize_map(rec.anomaly_map, hw)
            axes[row, 1].imshow(heat, cmap="jet", alpha=0.5)

        # --- predicted mask ----------------------------------------------
        if rec.pred_mask is not None:
            axes[row, 2].imshow(np.squeeze(rec.pred_mask) > 0, cmap="gray")
        else:
            axes[row, 2].imshow(np.zeros(hw), cmap="gray")

        # --- ground-truth mask -------------------------------------------
        if has_gt_mask:
            if rec.gt_mask is not None:
                axes[row, 3].imshow(np.squeeze(rec.gt_mask) > 0, cmap="gray")
            else:
                axes[row, 3].imshow(np.zeros(hw), cmap="gray")

        for col in range(cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11)

    fig.suptitle("Qualitative samples (sorted by anomaly score)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return len(samples)


def export_abnormal_results(records: list[ImageRecord], output_dir: Path) -> int:
    """Write one compact result image per ground-truth abnormal sample."""
    abnormal = [record for record in records if record.gt_label == _ANOMALY]
    if not abnormal:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    has_gt_mask = any(record.gt_mask is not None for record in abnormal)
    cols = 4 if has_gt_mask else 3
    col_titles = ["input", "anomaly map", "pred mask"] + (["gt mask"] if has_gt_mask else [])
    index = []

    for idx, rec in enumerate(abnormal, start=1):
        image = _load_record_image(rec)
        hw = image.shape[:2]
        pred_tag = {None: "?", _NORMAL: "normal", _ANOMALY: "defect"}.get(rec.pred_label, "?")

        fig, axes = plt.subplots(1, cols, figsize=(cols * 3.0, 3.2))
        axes = np.atleast_1d(axes)

        axes[0].imshow(image, cmap="gray" if image.ndim == 2 else None)
        axes[0].set_ylabel(f"pred={pred_tag}\nscore={rec.score:.3f}",
                           fontsize=9, rotation=0, ha="right", va="center", labelpad=38)

        axes[1].imshow(image, cmap="gray" if image.ndim == 2 else None)
        if rec.anomaly_map is not None:
            axes[1].imshow(_resize_map(rec.anomaly_map, hw), cmap="jet", alpha=0.5)

        if rec.pred_mask is not None:
            axes[2].imshow(np.squeeze(rec.pred_mask) > 0, cmap="gray")
        else:
            axes[2].imshow(np.zeros(hw), cmap="gray")

        if has_gt_mask:
            if rec.gt_mask is not None:
                axes[3].imshow(np.squeeze(rec.gt_mask) > 0, cmap="gray")
            else:
                axes[3].imshow(np.zeros(hw), cmap="gray")

        for col, title in enumerate(col_titles):
            axes[col].set_title(title, fontsize=11)
            axes[col].set_xticks([])
            axes[col].set_yticks([])

        path = Path(rec.path) if rec.path else None
        base = "_".join(part for part in ((path.parent.name if path else ""), (path.stem if path else "")) if part)
        file_name = f"{idx:05d}_{_safe_filename(base)}.png"
        fig.suptitle(path.name if path else file_name, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(output_dir / file_name, dpi=130)
        plt.close(fig)

        index.append({
            "file": file_name,
            "image_path": rec.path,
            "score": rec.score,
            "pred_label": rec.pred_label,
        })

    (output_dir / "index.json").write_text(json.dumps(index, indent=2, default=str))
    return len(abnormal)


# --------------------------------------------------------------------------- #
# Top-level entry point
# --------------------------------------------------------------------------- #
def generate_all(
    predictions,
    output_dir: str | Path,
    *,
    threshold: Optional[float] = None,
    num_samples: int = 12,
    model_name: str = "",
    save_all_abnormal: bool = False,
) -> dict:
    """Render every chart into ``output_dir`` and return a summary dict."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = collect_records(predictions)
    scores, gt, pred = _label_arrays(records)

    summary: dict = {
        "model": model_name,
        "num_images": len(records),
        "num_normal": int((gt == _NORMAL).sum()),
        "num_anomalous": int((gt == _ANOMALY).sum()),
        "num_abnormal_saved": 0,
        "image_threshold": threshold,
        "charts": {},
    }
    if not records:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    summary["image_AUROC"] = plot_roc(scores, gt, out / "roc_curve.png")
    summary["image_AP"] = plot_pr(scores, gt, out / "pr_curve.png")
    plot_score_histogram(scores, gt, threshold, out / "score_histogram.png")
    summary["confusion_matrix"] = plot_confusion_matrix(gt, pred, out / "confusion_matrix.png")
    summary["pixel_AUROC"] = plot_pixel_roc(records, out / "pixel_roc_curve.png")
    n_drawn = plot_qualitative(records, out / "qualitative_samples.png", num_samples)
    if save_all_abnormal:
        summary["num_abnormal_saved"] = export_abnormal_results(records, out / "abnormal_results")

    summary["charts"] = {
        "roc_curve": "roc_curve.png" if summary.get("image_AUROC") is not None else None,
        "pr_curve": "pr_curve.png" if summary.get("image_AP") is not None else None,
        "score_histogram": "score_histogram.png",
        "confusion_matrix": "confusion_matrix.png" if summary.get("confusion_matrix") else None,
        "pixel_roc_curve": "pixel_roc_curve.png" if summary.get("pixel_AUROC") is not None else None,
        "qualitative_samples": "qualitative_samples.png" if n_drawn else None,
        "abnormal_results": "abnormal_results" if summary["num_abnormal_saved"] else None,
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
