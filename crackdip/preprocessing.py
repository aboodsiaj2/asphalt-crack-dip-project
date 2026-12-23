"""
Stage I: Color normalization.

1. CIELAB chroma masking  - isolates saturated ("foreign object") pixels using
   chroma distance from the image's mean chroma, so the pipeline can down-weight
   anything that isn't the gray/neutral asphalt surface.
2. L* clamping at the 90th percentile - suppresses blown-out highlights/glare.
3. Shading correction (subtract a 61x61 local mean) + 3x3 median filter - removes
   broad illumination gradients while keeping crack contrast. This map feeds the
   ridge filter.
4. Clamped local Z-score (31x31 window) - diagnostic map only, shown in the UI.
"""
from __future__ import annotations
import numpy as np
import cv2


def to_cielab(img_bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR uint8 -> CIELAB float32 (L in [0,100], a*,b* roughly [-127,127])."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def chroma_map(lab: np.ndarray) -> np.ndarray:
    """C*(x,y) = sqrt((a*-abar)^2 + (b*-bbar)^2), chroma distance from the mean
    chroma of the frame. High values => saturated / foreign-object pixels that
    don't belong to the (near-neutral gray) asphalt."""
    a, b = lab[..., 1], lab[..., 2]
    abar, bbar = float(np.mean(a)), float(np.mean(b))
    return np.sqrt((a - abar) ** 2 + (b - bbar) ** 2)


def clamp_L(lab: np.ndarray, pct: float = 90.0) -> np.ndarray:
    """Clamp L* at its pct-th percentile to suppress glare/highlights."""
    L = lab[..., 0].copy()
    thr = np.percentile(L, pct)
    L[L > thr] = thr
    return L


def foreign_object_mask(chroma: np.ndarray, k: float = 8.0) -> np.ndarray:
    """Binary mask (True = likely foreign/non-pavement) via chroma outliers.

    k is deliberately high. Rust and soil make real cracks slightly brown, so a
    low k (2.5 was used at first) erases crack pixels together with the debris."""
    mu, sigma = float(np.mean(chroma)), float(np.std(chroma)) + 1e-6
    return chroma > (mu + k * sigma)


def local_mean_std(img: np.ndarray, win: int = 31) -> tuple[np.ndarray, np.ndarray]:
    """Local mean/std over a win x win window with reflect padding, via box filter."""
    img = img.astype(np.float32)
    mean = cv2.boxFilter(img, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(img * img, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REFLECT)
    var = np.clip(mean_sq - mean * mean, 0, None)
    std = np.sqrt(var)
    return mean, std


def clamped_local_zscore(img: np.ndarray, win: int = 31, sigma_min: float = 3.0) -> np.ndarray:
    """I_norm(x,y) = (I - mu_W) / max(sigma_W, sigma_min).

    Removes broad shadows/illumination trends; sigma_min floors the denominator
    so flat, low-texture regions (e.g. clean asphalt) don't get amplified into
    noise. Used as a *diagnostic / shadow-visualization* map: it is intentionally
    a strong whitening operator, which is exactly why it is reported separately
    from `shading_corrected`, the map that actually feeds the ridge filter
    (full per-pixel whitening would equalize the aggregate's own grain noise up
    to the same contrast as the crack signal, which is the wrong input for a
    ridge/vesselness filter).
    """
    mu_w, sigma_w = local_mean_std(img, win)
    denom = np.maximum(sigma_w, sigma_min)
    return (img - mu_w) / denom


def shading_corrected(img: np.ndarray, win: int = 61, median_ksize: int = 3) -> np.ndarray:
    """Subtract the local mean of a large window (the illumination), then remove
    single-pixel grain with a small median filter. L* is divided by its range of
    100, and everything stays in float32, so faint cracks are not rounded away.
    OpenCV's median filter accepts float32 for kernel sizes 3 and 5 only."""
    if median_ksize not in (3, 5):
        raise ValueError("median_ksize must be 3 or 5")
    mu_w, _ = local_mean_std(img, win)
    return cv2.medianBlur(((img - mu_w) / 100.0).astype(np.float32), median_ksize)


def for_display(shaded: np.ndarray) -> np.ndarray:
    """Shading-corrected map stretched to [0, 1] between its 0.5 and 99.5 percentiles.
    For viewing only: one extreme pixel would otherwise make the picture look flat."""
    lo, hi = np.percentile(shaded, (0.5, 99.5))
    return np.clip((shaded - lo) / (hi - lo + 1e-9), 0, 1)


def normalize_frame(img_bgr: np.ndarray, win: int = 31, sigma_min: float = 3.0,
                     l_clamp_pct: float = 90.0, chroma_k: float = 8.0, shade_win: int = 61, median_ksize: int = 3):
    """Full Stage-I pipeline. Returns dict of intermediates for inspection/plots."""
    lab = to_cielab(img_bgr)
    chroma = chroma_map(lab)
    fo_mask = foreign_object_mask(chroma, chroma_k)
    L_clamped = clamp_L(lab, l_clamp_pct)
    # mask out foreign-object pixels before normalization by pulling them to the
    # local mean (so they don't pollute the statistics).
    L_masked = L_clamped.copy()
    if fo_mask.any():
        mu_w, _ = local_mean_std(L_clamped, win)
        L_masked[fo_mask] = mu_w[fo_mask]
    I_norm = clamped_local_zscore(L_masked, win, sigma_min)          # diagnostic view
    I_shaded = shading_corrected(L_masked, shade_win, median_ksize)  # filter input
    return {
        "lab": lab,
        "chroma": chroma,
        "foreign_mask": fo_mask,
        "L_clamped": L_clamped,
        "I_norm": I_norm,
        "I_shaded": I_shaded,
    }
