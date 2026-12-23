"""End-to-end pipeline: image -> normalization -> Frangi + step-edge test ->
segmentation -> skeleton/graph -> pattern label (+ metrics if a mask is given)."""
from __future__ import annotations

import cv2
import numpy as np

from . import frangi as fr
from . import metrics as met
from . import preprocessing as pp
from . import segmentation as seg
from . import skeleton_graph as sg

DEFAULTS = dict(
    max_side=480,                       # working size = size of the CFD photos
    # stages 1-2: color and shading
    win=31, sigma_min=3.0, l_clamp_pct=90.0, chroma_k=8.0, shade_win=61, median_ksize=3,
    # stages 3-4: ridge filter and step-edge test
    scales=(1.8, 2.5), beta=0.5, step_d_sigmas=6.0, step_gamma=1.6,
    # stage 5: segmentation
    t_low_pct=78.0, t_high_pct=95.0, close_ksize=3,
    min_eccentricity=0.90, max_solidity=0.35, min_area=70,
    # stages 6-7: skeleton and label
    min_spur=14, min_hole=30, min_crack_len=45, web_length_ratio=2.15,
)


def fit_to(img: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink so the longer side is max_side. All filter sizes are in pixels and
    were set for 480 px photos, so larger photos are brought to the same scale
    (this also keeps phone photos fast). Smaller photos are left untouched."""
    s = max_side / max(img.shape[:2])
    if s >= 1:
        return img
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def run(img_bgr: np.ndarray, gt_mask: np.ndarray | None = None,
        params: dict | None = None) -> dict:
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown pipeline parameters: {sorted(unknown)}")
    p = {**DEFAULTS, **(params or {})}
    img = fit_to(img_bgr, p["max_side"])

    norm = pp.normalize_frame(img, win=p["win"], sigma_min=p["sigma_min"],
                              l_clamp_pct=p["l_clamp_pct"], chroma_k=p["chroma_k"],
                              shade_win=p["shade_win"],
                              median_ksize=p["median_ksize"])
    I = norm["I_shaded"]
    V, vx, vy, sigma = fr.frangi_with_normals(I, scales=p["scales"], beta=p["beta"])
    keep = fr.step_edge_suppress(I, vx, vy, d=p["step_d_sigmas"] * sigma, gamma=p["step_gamma"])
    V_suppressed = np.where(keep, V, 0.0)

    seg_out = seg.segment(V_suppressed, p["t_low_pct"], p["t_high_pct"], p["close_ksize"],
                          p["min_eccentricity"], p["max_solidity"], p["min_area"])
    final, args = seg_out["final"], (p["min_spur"], p["min_hole"], p["web_length_ratio"])
    skeleton = sg.analyze_skeleton(final, *args)
    if skeleton["longest_px"] < p["min_crack_len"]:
        # Percentile thresholds always keep something, so bare asphalt leaves a few
        # short fragments. Without one continuous piece we report no crack.
        final = np.zeros_like(final)
        skeleton = sg.analyze_skeleton(final, *args)
    result = {
        "params": p,
        "image": img,
        "normalize": norm,
        "frangi_V": V,
        "frangi_V_suppressed": V_suppressed,
        "segmentation": seg_out,
        "final_mask": final,
        "skeleton": skeleton,
    }
    if gt_mask is not None:
        result["metrics"] = met.evaluate(final, gt_mask)
    return result


def load_cfd_gt(mat_path: str) -> np.ndarray:
    """CFD annotation (.mat) -> boolean mask; label 2 marks crack pixels."""
    import scipy.io as sio
    return sio.loadmat(mat_path)["groundTruth"][0, 0]["Segmentation"] == 2
