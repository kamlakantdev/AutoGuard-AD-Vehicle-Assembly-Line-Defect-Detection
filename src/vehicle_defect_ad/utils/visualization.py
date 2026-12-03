"""Visualization utilities for industrial anomaly heatmaps, overlays, and benchmark plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from sklearn.metrics import precision_recall_curve, roc_curve


def normalize_anomaly_map(
    amap: np.ndarray, low: float | None = None, high: float | None = None
) -> np.ndarray:
    """Normalize anomaly map to [0, 1] float32 for heatmap visualization."""
    lo = float(np.min(amap)) if low is None else low
    hi = float(np.max(amap)) if high is None else high
    if hi <= lo + 1e-8:
        return np.zeros_like(amap, dtype=np.float32)
    return np.clip((amap - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _resize_map(amap: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(amap.astype(np.float32)).resize(
        (width, height), resample=Image.Resampling.BILINEAR
    )
    return np.asarray(pil, dtype=np.float32)


def _otsu_threshold(values_uint8: np.ndarray) -> int:
    hist = np.bincount(values_uint8.ravel(), minlength=256).astype(np.float64)
    total = values_uint8.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    thresh = 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = t
    return thresh


def render_heatmap_overlay(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    threshold: float | None = None,
    alpha: float = 0.45,
    norm_low: float | None = None,
    norm_high: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Produce (heatmap_rgb, overlay_rgb, binary_mask_uint8) from RGB image and anomaly map."""
    h, w = image_rgb.shape[:2]
    resized_map = _resize_map(anomaly_map, w, h)
    norm_map = normalize_anomaly_map(resized_map, low=norm_low, high=norm_high)
    cmap = plt.get_cmap("jet")
    heatmap_rgb = np.uint8(cmap(norm_map)[..., :3] * 255.0)

    overlay = np.clip(
        (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    if threshold is not None:
        bool_mask = resized_map >= threshold
    else:
        hm_u8 = np.uint8(norm_map * 255.0)
        otsu_val = _otsu_threshold(hm_u8)
        bool_mask = hm_u8 >= max(int(otsu_val), 120)

    mask = bool_mask.astype(np.uint8) * 255
    if bool_mask.any():
        # Highlight boundary pixels in bright yellow
        border = bool_mask & ~binary_erosion(bool_mask, iterations=2)
        overlay[border] = (255, 255, 0)
    return heatmap_rgb, overlay, mask


def save_inspection_panel(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    gt_mask: np.ndarray | None,
    title: str,
    out_path: str | Path,
    pixel_threshold: float | None = None,
    norm_low: float | None = None,
    norm_high: float | None = None,
) -> Path:
    """Save a 4-panel (or 3-panel) inspection figure for reports."""
    heatmap_rgb, overlay_rgb, _ = render_heatmap_overlay(
        image_rgb,
        anomaly_map,
        threshold=pixel_threshold,
        norm_low=norm_low,
        norm_high=norm_high,
    )
    n_cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4), dpi=140)
    axes[0].imshow(image_rgb)
    axes[0].set_title("Input Image")
    axes[1].imshow(heatmap_rgb)
    axes[1].set_title("Anomaly Heatmap")
    axes[2].imshow(overlay_rgb)
    axes[2].set_title("Defect Overlay & Contours")
    if gt_mask is not None:
        gt_disp = _resize_map(gt_mask, image_rgb.shape[1], image_rgb.shape[0])
        axes[3].imshow(gt_disp, cmap="gray")
        axes[3].set_title("Ground Truth Mask")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def save_qualitative_grid(
    samples: list[dict[str, Any]],
    category: str,
    model_name: str,
    out_path: str | Path,
    pixel_threshold: float | None = None,
) -> Path:
    """Save a grid of normal and anomalous inspection results (Input | GT | Heatmap | Overlay)."""
    rows = len(samples)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.1 * rows), dpi=140)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    global_low = min(float(np.min(s["anomaly_map"])) for s in samples)
    global_high = max(float(np.max(s["anomaly_map"])) for s in samples)

    col_titles = ["Assembly Image", "Ground Truth Mask", "Anomaly Heatmap", "Defect Localization"]
    for c_idx, c_title in enumerate(col_titles):
        axes[0, c_idx].set_title(c_title, fontsize=10, fontweight="bold")

    for r_idx, item in enumerate(samples):
        img = item["image_rgb"]
        gt = item["gt_mask"]
        amap = item["anomaly_map"]
        heatmap_rgb, overlay_rgb, _ = render_heatmap_overlay(
            img,
            amap,
            threshold=pixel_threshold,
            norm_low=global_low,
            norm_high=global_high,
        )

        axes[r_idx, 0].imshow(img)
        axes[r_idx, 0].set_ylabel(
            f"{item['defect_type']}\nscore={item['score']:.2f}",
            fontsize=9,
            fontweight="bold",
        )
        axes[r_idx, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[r_idx, 2].imshow(heatmap_rgb)
        axes[r_idx, 3].imshow(overlay_rgb)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        f"Qualitative Defect Localization — {category.upper()} ({model_name})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def save_roc_pr_curves(
    curves_data: dict[str, tuple[np.ndarray, np.ndarray, float, float]],
    category: str,
    out_path: str | Path,
) -> Path:
    """Plot ROC and Precision-Recall curves comparing models on a category."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    for model_name, (y_true, y_score, auroc, ap) in curves_data.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ax1.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC={auroc:.3f})")
        ax2.plot(rec, prec, lw=2, label=f"{model_name} (AP={ap:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax1.set_title(f"{category.upper()} — Image ROC Curve")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    ax2.set_title(f"{category.upper()} — Precision-Recall Curve")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def save_benchmark_summary_chart(
    records: list[dict[str, Any]], out_path: str | Path
) -> Path:
    """Plot grouped bar chart comparing Image AUROC, Pixel AUROC, and PRO across models & categories."""
    categories = sorted({r["category"] for r in records})
    models = sorted({r["model"] for r in records})
    metrics = [("image_auroc", "Image ROC-AUC"), ("pixel_auroc", "Pixel ROC-AUC"), ("pro_score", "PRO-Score")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(models))

    for ax, (m_key, m_title) in zip(axes, metrics):
        for m_idx, model in enumerate(models):
            vals = []
            for cat in categories:
                match = [r[m_key] for r in records if r["category"] == cat and r["model"] == model]
                vals.append(match[0] if match else 0.0)
            offset = (m_idx - (len(models) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=model)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        ax.set_title(m_title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in categories])
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Vehicle Assembly Line Defect Detection — Model Benchmark", fontsize=12, fontweight="bold")
    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target
