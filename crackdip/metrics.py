"""Segmentation metrics against a ground-truth mask.

Strict metrics compare pixel by pixel. The tolerant ones accept a predicted pixel
within `tol` px of the annotation (and vice versa): cracks are only a few pixels
wide, so a 1-2 px annotation offset otherwise counts as a miss twice, once as a
false positive and once as a false negative."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def resize_to(mask: np.ndarray, shape) -> np.ndarray:
    if mask.shape == tuple(shape):
        return mask.astype(bool)
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> dict:
    pred = pred.astype(bool)
    gt = resize_to(gt, pred.shape)
    tp = int((pred & gt).sum())
    n_pred, n_gt, union = int(pred.sum()), int(gt.sum()), int((pred | gt).sum())
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    pt = float((distance_transform_edt(~gt)[pred] <= tol).mean()) if n_pred and n_gt else 0.0
    rt = float((distance_transform_edt(~pred)[gt] <= tol).mean()) if n_pred and n_gt else 0.0
    return {"IoU": tp / union if union else 0.0, "Precision": p, "Recall": r, "F1": _f1(p, r),
            "Precision_tol": pt, "Recall_tol": rt, "F1_tol": _f1(pt, rt)}
