"""
Stage II.4: Hysteresis thresholding + morphology to get the final binary crack mask.
"""
from __future__ import annotations
import numpy as np
import cv2
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops


def hysteresis(V: np.ndarray, t_low_pct: float = 78.0, t_high_pct: float = 95.0) -> np.ndarray:
    """Dual threshold (T_low, T_high) chosen from the response-value percentiles
    of the Frangi map, connected by BFS flood fill (skimage's hysteresis)."""
    nz = V[V > 0]
    if nz.size == 0:
        return np.zeros_like(V, dtype=bool)
    t_low = np.percentile(nz, t_low_pct)
    t_high = np.percentile(nz, t_high_pct)
    if t_high <= t_low:
        t_high = t_low + 1e-6
    return apply_hysteresis_threshold(V, t_low, t_high)


def morph_close(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)


def filter_by_shape(mask: np.ndarray, min_eccentricity: float = 0.90,
                    max_solidity: float = 0.35, min_area: int = 70,
                    border_guard: int = 3) -> np.ndarray:
    """Connected-component filter. A component is kept when it is large enough and
    looks like a crack in one of two ways:

    - elongated: eccentricity >= min_eccentricity (a single linear crack), or
    - sparse:    solidity <= max_solidity (area / convex-hull area). A branching
      network spreads in every direction, so its eccentricity is low, but it
      fills little of its convex hull. Compact aggregate specks fail both tests.

    Small components touching the image border are treated as cropping artifacts.
    """
    lbl = label(mask, connectivity=2)
    keep = np.zeros(lbl.max() + 1, dtype=bool)
    h, w = mask.shape
    for r in regionprops(lbl):
        if r.area < min_area:
            continue
        if r.eccentricity < min_eccentricity and r.solidity > max_solidity:
            continue
        minr, minc, maxr, maxc = r.bbox
        touches_border = (minr <= border_guard or minc <= border_guard or
                          maxr >= h - border_guard or maxc >= w - border_guard)
        if touches_border and r.area < min_area * 1.5:
            continue
        keep[r.label] = True
    return keep[lbl]


def segment(V: np.ndarray, t_low_pct: float = 78.0, t_high_pct: float = 95.0,
            close_ksize: int = 3, min_eccentricity: float = 0.90,
            max_solidity: float = 0.35, min_area: int = 70) -> dict:
    hyst = hysteresis(V, t_low_pct, t_high_pct)
    closed = morph_close(hyst, close_ksize)
    final = filter_by_shape(closed, min_eccentricity, max_solidity, min_area)
    return {"hysteresis": hyst, "closed": closed, "final": final}
