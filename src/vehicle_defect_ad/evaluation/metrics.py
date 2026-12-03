"""Evaluation metrics for industrial anomaly detection and localization."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_optimal_f1(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Find threshold maximizing F1 score; returns (best_f1, best_threshold)."""
    if len(np.unique(y_true)) < 2:
        return 0.0, float(np.median(y_scores))
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1s = (2.0 * precision * recall) / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.argmax(f1s[:-1])) if len(thresholds) > 0 else 0
    best_thresh = float(thresholds[best_idx]) if len(thresholds) > 0 else float(np.median(y_scores))
    return float(f1s[best_idx]), best_thresh


def compute_pro_score(
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.30,
    num_thresholds: int = 100,
) -> float:
    """Compute Per-Region Overlap (PRO) AUC up to a maximum false positive rate.

    Standard MVTec AD pixel localization metric weighting every defect region equally
    regardless of its pixel area.
    """
    gt_bin = (gt_masks > 0.5).astype(np.uint8)
    if gt_bin.sum() == 0:
        return 0.0

    # Precompute connected components per anomalous image
    regions: list[tuple[int, np.ndarray]] = []
    for idx in range(gt_bin.shape[0]):
        if gt_bin[idx].sum() == 0:
            continue
        labeled, n_comp = connected_components(gt_bin[idx])
        for comp_id in range(1, n_comp + 1):
            comp_mask = labeled == comp_id
            regions.append((idx, comp_mask))

    if not regions:
        return 0.0

    bg_mask = gt_bin == 0
    total_bg = int(bg_mask.sum())
    if total_bg == 0:
        return 0.0

    lo = float(anomaly_maps.min())
    hi = float(anomaly_maps.max())
    if hi <= lo:
        return 0.0

    thresholds = np.linspace(lo, hi, num_thresholds)
    all_points: list[tuple[float, float]] = []

    for thr in thresholds:
        pred = anomaly_maps >= thr
        fpr = float(np.logical_and(pred, bg_mask).sum()) / float(total_bg)
        overlaps = [
            float(np.logical_and(pred[img_idx], comp_mask).sum()) / float(comp_mask.sum())
            for img_idx, comp_mask in regions
        ]
        all_points.append((fpr, float(np.mean(overlaps))))

    # Sort ascending by FPR and evaluate curve up to fpr_limit with linear interpolation
    all_points.sort(key=lambda pt: pt[0])
    fpr_vals = np.array([p[0] for p in all_points], dtype=np.float64)
    pro_vals = np.array([p[1] for p in all_points], dtype=np.float64)

    mask = fpr_vals <= fpr_limit
    fpr_sub = fpr_vals[mask]
    pro_sub = pro_vals[mask]
    if len(fpr_sub) == 0:
        return 0.0

    # Interpolate value right at fpr_limit so step functions integrate properly
    if fpr_sub[-1] < fpr_limit:
        above = np.where(fpr_vals > fpr_limit)[0]
        if len(above) > 0:
            idx_hi = int(above[0])
            f0, p0 = fpr_sub[-1], pro_sub[-1]
            f1, p1 = fpr_vals[idx_hi], pro_vals[idx_hi]
            if f1 > f0:
                pro_at_limit = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
            else:
                pro_at_limit = p0
        else:
            pro_at_limit = pro_sub[-1]
        fpr_sub = np.append(fpr_sub, fpr_limit)
        pro_sub = np.append(pro_sub, pro_at_limit)

    if fpr_sub[0] > 0.0:
        fpr_sub = np.insert(fpr_sub, 0, 0.0)
        pro_sub = np.insert(pro_sub, 0, 0.0)

    area = float(auc(fpr_sub, pro_sub))
    return float(np.clip(area / max(fpr_limit, 1e-8), 0.0, 1.0))


def evaluate_predictions(
    image_labels: np.ndarray,
    image_scores: np.ndarray,
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    defect_types: list[str] | None = None,
    calibrated_threshold: float | None = None,
    pro_fpr_limit: float = 0.30,
    num_thresholds: int = 80,
) -> dict[str, Any]:
    """Compute comprehensive image-level, pixel-level, and per-defect metrics."""
    y_img = np.asarray(image_labels, dtype=np.int64)
    s_img = np.asarray(image_scores, dtype=np.float64)
    y_pix = (np.asarray(gt_masks) > 0.5).astype(np.int64).ravel()
    s_pix = np.asarray(anomaly_maps, dtype=np.float64).ravel()

    has_both_img = len(np.unique(y_img)) >= 2
    has_both_pix = len(np.unique(y_pix)) >= 2

    img_auroc = float(roc_auc_score(y_img, s_img)) if has_both_img else 0.0
    img_ap = float(average_precision_score(y_img, s_img)) if has_both_img else 0.0
    img_opt_f1, img_opt_thresh = compute_optimal_f1(y_img, s_img)

    eval_thresh = calibrated_threshold if calibrated_threshold is not None else img_opt_thresh
    y_pred_cal = (s_img >= eval_thresh).astype(np.int64)
    y_pred_opt = (s_img >= img_opt_thresh).astype(np.int64)

    cm = confusion_matrix(y_img, y_pred_opt, labels=[0, 1])

    pix_auroc = float(roc_auc_score(y_pix, s_pix)) if has_both_pix else 0.0
    pix_ap = float(average_precision_score(y_pix, s_pix)) if has_both_pix else 0.0
    pix_opt_f1, pix_opt_thresh = compute_optimal_f1(y_pix, s_pix)
    pro_score = (
        compute_pro_score(gt_masks, anomaly_maps, fpr_limit=pro_fpr_limit, num_thresholds=num_thresholds)
        if has_both_pix
        else 0.0
    )

    per_defect: dict[str, dict[str, float]] = {}
    if defect_types is not None:
        unique_types = sorted(set(defect_types))
        for dtype in unique_types:
            if dtype == "good":
                continue
            mask_idx = np.array([d == dtype or d == "good" for d in defect_types])
            sub_y = y_img[mask_idx]
            sub_s = s_img[mask_idx]
            sub_auroc = float(roc_auc_score(sub_y, sub_s)) if len(np.unique(sub_y)) >= 2 else 0.0
            defect_only_idx = np.array([d == dtype for d in defect_types])
            recall_at_opt = float(np.mean(s_img[defect_only_idx] >= img_opt_thresh))
            per_defect[dtype] = {
                "count": int(defect_only_idx.sum()),
                "auroc": round(sub_auroc, 4),
                "recall_at_opt_thresh": round(recall_at_opt, 4),
                "mean_score": round(float(np.mean(s_img[defect_only_idx])), 4),
            }

    return {
        "image_auroc": round(img_auroc, 4),
        "image_ap": round(img_ap, 4),
        "image_opt_f1": round(img_opt_f1, 4),
        "image_opt_threshold": round(img_opt_thresh, 4),
        "calibrated_threshold": round(float(eval_thresh), 4),
        "calibrated_f1": round(float(f1_score(y_img, y_pred_cal, zero_division=0)), 4),
        "calibrated_precision": round(float(precision_score(y_img, y_pred_cal, zero_division=0)), 4),
        "calibrated_recall": round(float(recall_score(y_img, y_pred_cal, zero_division=0)), 4),
        "optimal_precision": round(float(precision_score(y_img, y_pred_opt, zero_division=0)), 4),
        "optimal_recall": round(float(recall_score(y_img, y_pred_opt, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "pixel_auroc": round(pix_auroc, 4),
        "pixel_ap": round(pix_ap, 4),
        "pixel_opt_f1": round(pix_opt_f1, 4),
        "pixel_opt_threshold": round(pix_opt_thresh, 4),
        "pro_score": round(pro_score, 4),
        "per_defect": per_defect,
    }
