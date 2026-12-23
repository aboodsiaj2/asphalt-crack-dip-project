"""
Stage II.3: Multi-scale Frangi vesselness + step-edge (shadow) suppression.

Vsigma(x,y) = exp(-(l1/l2)^2 / (2*beta^2)) * (1 - exp(-(l1^2+l2^2)/(2*c^2)))   (l2 > 0)

evaluated at sigma in {1.8, 2.5} and combined by taking the max response,
which enhances thin tubular (crack-like) structures while suppressing the
near-circular aggregate specks in the asphalt texture.

Step-edge suppression samples I+ = I(p + d*v) and I- = I(p - d*v), where v is
the unit normal across the dark ridge (eigenvector of the largest Hessian
eigenvalue). A crack is a *valley*: brighter on both sides, so |I+ - I-| is small
relative to its depth. A shadow boundary is a *step*: dark on one side only, so
|I+ - I-| dominates. d grows with the scale that won at that pixel, because a wide
crack needs a longer reach before both samples leave it.
"""
from __future__ import annotations
import numpy as np
from skimage.feature import hessian_matrix
from skimage.filters import frangi as sk_frangi


SCALES = (1.8, 2.5)


def frangi_with_normals(img: np.ndarray, scales=SCALES, beta: float = 0.5,
                        c: float | None = None):
    """Multi-scale Frangi vesselness of dark ridges, with the geometry of the scale
    that won at each pixel. Returns (V, vx, vy, sigma).

    V is scikit-image's implementation of the formula above, maximum over scales.
    When `c` is None it is set to half the maximum Hessian norm, as Frangi et al.
    recommend. (vx, vy) is the unit normal across the ridge: the intensity there is
    a valley, so it is the eigenvector of the largest Hessian eigenvalue."""
    V = np.full(img.shape, -1.0, dtype=np.float32)
    vx = np.zeros(img.shape, dtype=np.float32)
    vy = np.zeros(img.shape, dtype=np.float32)
    win_sigma = np.zeros(img.shape, dtype=np.float32)
    for sigma in scales:
        response = sk_frangi(img, sigmas=[sigma], beta=beta, gamma=c, black_ridges=True)
        Hxx, Hxy, Hyy = hessian_matrix(img, sigma=sigma, order="xy",
                                       use_gaussian_derivatives=True)
        theta = 0.5 * np.arctan2(2 * Hxy, Hxx - Hyy)
        better = response > V
        V = np.where(better, response, V).astype(np.float32)
        vx = np.where(better, np.cos(theta), vx).astype(np.float32)
        vy = np.where(better, np.sin(theta), vy).astype(np.float32)
        win_sigma = np.where(better, sigma, win_sigma).astype(np.float32)
    return V, vx, vy, win_sigma


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img.shape
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    x0 = np.floor(xs).astype(int); x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.floor(ys).astype(int); y1 = np.clip(y0 + 1, 0, h - 1)
    wx = xs - x0; wy = ys - y0
    v00, v01 = img[y0, x0], img[y0, x1]
    v10, v11 = img[y1, x0], img[y1, x1]
    return (v00 * (1 - wx) * (1 - wy) + v01 * wx * (1 - wy) +
            v10 * (1 - wx) * wy + v11 * wx * wy)


def step_edge_suppress(img: np.ndarray, vx: np.ndarray, vy: np.ndarray,
                       d: float | np.ndarray, gamma: float = 1.6) -> np.ndarray:
    """Boolean 'keep' mask: True where the pixel is a valley, darker than the mean of
    its two sides, and the two sides are similar. `d` is a distance or a map of them."""
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    Ip = _bilinear_sample(img, xs + d * vx, ys + d * vy)
    Im = _bilinear_sample(img, xs - d * vx, ys - d * vy)
    step = np.abs(Ip - Im)
    valley = 0.5 * (Ip + Im) - img
    return (valley > 0) & (step <= gamma * (valley + 1e-3))
