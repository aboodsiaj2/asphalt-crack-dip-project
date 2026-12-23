"""Sanity checks on images whose answer is known.   python -m pytest"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crackdip import dataset, metrics, pipeline as pl, skeleton_graph as sg  # noqa: E402


def draw(*lines, closed=False, size=(320, 480)):
    m = np.zeros(size, np.uint8)
    for pts in lines:
        cv2.polylines(m, [np.array(pts, np.int32)], closed, 1, 3)
    return m.astype(bool)


def test_blank_and_noise_have_no_crack():
    rng = np.random.default_rng(0)
    noise = np.clip(rng.normal(128, 12, (320, 480, 3)), 0, 255).astype(np.uint8)
    for img in (np.full((320, 480, 3), 128, np.uint8), noise):
        sk = pl.run(img)["skeleton"]
        assert sk["classification"] == sg.NO_CRACK
        assert sk["cycles"] == 0


@pytest.mark.parametrize("pts, expected", [
    ([(20, 160), (460, 170)], "transverse"),
    ([(240, 10), (250, 310)], "longitudinal"),
    ([(80, 10), (380, 310)], "diagonal"),
])
def test_single_line(pts, expected):
    sk = sg.analyze_skeleton(draw(pts))
    assert sk["cycles"] == 0
    assert sk["classification"] == expected


def test_junctions_are_not_loops():
    # A T, a Y and an X: many touching junction pixels, no closed loop.
    m = draw([(20, 60), (460, 60)], [(200, 60), (200, 200)],
             [(300, 60), (380, 200)], [(60, 20), (140, 140)])
    sk = sg.analyze_skeleton(m)
    assert len(sk["branch_nodes"]) > 0
    assert sk["cycles"] == 0


def test_loops_are_counted():
    ring = [(100, 80), (300, 80), (300, 240), (100, 240)]
    assert sg.analyze_skeleton(draw(ring, closed=True))["cycles"] == 1
    grid = draw([(60, 60), (420, 60), (420, 260), (60, 260), (60, 60)],
                [(60, 160), (420, 160)], [(240, 60), (240, 260)])
    sk = sg.analyze_skeleton(grid)
    assert sk["cycles"] == 4
    assert sk["classification"] == sg.WEB


def test_cycles_match_enclosed_regions_on_real_annotations():
    from skimage.measure import label
    for name in ("012", "035", "097", "101"):
        gt = dataset.load(name)[1]
        sk = sg.analyze_skeleton(gt, min_hole=100)
        bg = ~np.pad(sk["skeleton_pruned"], 1)
        assert sk["cycles"] == label(bg, connectivity=1).max() - 1


def test_large_photo_matches_small_one():
    img = dataset.load("001")[0]
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    a, b = pl.run(img), pl.run(big)
    assert b["final_mask"].shape == a["final_mask"].shape
    assert a["skeleton"]["classification"] == b["skeleton"]["classification"]


def test_metrics():
    gt = draw([(20, 160), (460, 160)])
    assert metrics.evaluate(gt, gt)["F1"] == 1
    shifted = metrics.evaluate(np.roll(gt, 2, axis=0), gt)
    assert shifted["F1"] < 0.7 and shifted["F1_tol"] == 1
    assert metrics.evaluate(np.zeros_like(gt), gt)["F1"] == 0


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError):
        pl.run(np.zeros((50, 50, 3), np.uint8), params={"typo": 1})


def test_step_edge_keeps_valley_and_drops_shadow_border_and_bright_line():
    from crackdip import frangi as fr
    x = np.arange(60, dtype=np.float32)
    valley = 0.5 - 0.3 * np.exp(-((x - 30) ** 2) / 8)
    shadow = np.where(x < 30, 0.2, 0.6).astype(np.float32)
    ones, zeros = np.ones((20, 60), np.float32), np.zeros((20, 60), np.float32)
    keep = [fr.step_edge_suppress(np.tile(row, (20, 1)).astype(np.float32), ones, zeros, d=11)[10, 30 - (i == 1)]
            for i, row in enumerate((valley, shadow, 1 - valley))]
    assert keep == [True, False, False]


def test_faint_crack_survives_one_extreme_pixel():
    # Contrast must not depend on the brightest or darkest pixel of the photo.
    from crackdip.preprocessing import shading_corrected
    img = np.full((100, 100), 50, np.float32)
    img[50] = 49.5
    flat = shading_corrected(img)
    img[5, 5] = 0
    assert np.allclose(shading_corrected(img)[50, 60:], flat[50, 60:], atol=1e-6)


def test_spur_length_does_not_depend_on_its_direction():
    # Both spurs are about 17 px long; counted in pixels, the slanted one has only 12.
    for tip in ((240, 143), (252, 148)):
        m = np.zeros((320, 480), np.uint8)
        cv2.line(m, (100, 160), (380, 160), 1, 1)
        cv2.line(m, (240, 160), tip, 1, 1)
        assert sg.prune_spurs(m.astype(bool), 14)[tip[1], tip[0]]


def test_display_map_is_not_flattened_by_one_pixel():
    from crackdip.preprocessing import for_display
    img = np.tile(np.linspace(-0.05, 0.05, 100, dtype=np.float32), (100, 1))
    img[0, 0] = -5
    assert for_display(img).std() > 0.25
