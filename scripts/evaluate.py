"""Run the pipeline on all 118 annotated CFD photos.   python scripts/evaluate.py

Writes outputs/data/scan.json (one row per photo) and outputs/data/summary.json
(means, web-detection counts, ablation). Figures and slides read these files."""
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crackdip import dataset, pipeline as pl, skeleton_graph as sg  # noqa: E402

METRICS = ("IoU", "Precision", "Recall", "F1", "Precision_tol", "Recall_tol", "F1_tol")
ABLATION = {
    "Full pipeline": {},
    "Without step-edge test": {"step_gamma": 1e9},
    "Median filter 5 x 5 instead of 3 x 3": {"median_ksize": 5},
    "Without shape filter": {"min_area": 0, "min_eccentricity": 0.0},
    "Low color-mask limit (k = 2.5)": {"chroma_k": 2.5},
    "Elongation rule only": {"max_solidity": 0.0},
}


def crack_free_strip(img, gt, min_height=120):
    """Tallest full-width strip at least 7 px away from any annotated crack."""
    free = ~cv2.dilate(gt.astype(np.uint8), np.ones((15, 15), np.uint8)).any(axis=1)
    best, start = (0, 0), None
    for y, ok in enumerate([*free, False]):
        if ok and start is None:
            start = y
        elif not ok and start is not None:
            best = max(best, (y - start, start))
            start = None
    h, y = best
    return img[y:y + h] if h >= min_height else None


def job(name):
    img, gt = dataset.load(name)
    t0 = time.perf_counter()
    res = pl.run(img, gt)
    seconds = time.perf_counter() - t0
    sk = res["skeleton"]
    ref = sg.analyze_skeleton(gt, min_hole=100)
    row = {"name": name, **{m: res["metrics"][m] for m in METRICS},
           "classification": sk["classification"], "cycles": sk["cycles"],
           "length_ratio": sk["length_ratio"], "orientation_deg": sk["orientation_deg"],
           "mean_tortuosity": sk["mean_tortuosity"], "n_components": sk["n_components"],
           # Reference for "web": regions of >= 100 px enclosed by the annotation.
           "gt_loops": ref["cycles"],
           # Reference direction: the same rule applied to the human annotation.
           "gt_direction": sg.classify_pattern(ref["length_ratio"], ref["orientation_deg"],
                                               web_length_ratio=np.inf)}
    abl = {}
    for label, params in ABLATION.items():
        m = pl.run(img, gt, params)["metrics"] if params else res["metrics"]
        abl[label] = (m["F1"], m["F1_tol"])
    strip = crack_free_strip(img, gt)
    clean = None if strip is None else pl.run(strip)["skeleton"]["classification"] == sg.NO_CRACK
    return row, abl, seconds, clean


def summarize(rows):
    return {m: {"mean": float(np.mean([r[m] for r in rows])),
                "std": float(np.std([r[m] for r in rows]))} for m in METRICS}


def web_counts(rows):
    pred = np.array([r["classification"] == sg.WEB for r in rows])
    ref = np.array([r["gt_loops"] >= 2 for r in rows])
    return {"tp": int((pred & ref).sum()), "fp": int((pred & ~ref).sum()),
            "fn": int((~pred & ref).sum()), "tn": int((~pred & ~ref).sum())}


def direction_table(rows):
    """Reference direction -> {predicted label: photos}, networks left out."""
    out = {}
    for r in rows:
        if r["gt_loops"] < 2:
            out.setdefault(r["gt_direction"], Counter())[r["classification"]] += 1
    return {k: dict(v) for k, v in out.items()}


if __name__ == "__main__":
    names = dataset.names()
    with Pool() as pool:
        out = pool.map(job, names, chunksize=4)
    rows = [o[0] for o in out]
    dev_names, _ = dataset.split(names)
    dev = [r for r in rows if r["name"] in set(dev_names)]
    test = [r for r in rows if r["name"] not in set(dev_names)]
    summary = {
        "n_images": len(rows),
        "all": summarize(rows), "dev": summarize(dev), "test": summarize(test),
        "classes": dict(Counter(r["classification"] for r in rows)),
        "web": {"all": web_counts(rows), "dev": web_counts(dev), "test": web_counts(test)},
        "no_crack": {"cracked_photos_missed": sum(r["classification"] == sg.NO_CRACK for r in rows),
                     "clean_strips": sum(o[3] is not None for o in out),
                     "clean_strips_correct": sum(bool(o[3]) for o in out)},
        "direction": direction_table(rows),
        "ablation": {k: {"F1": float(np.mean([o[1][k][0] for o in out])),
                         "F1_tol": float(np.mean([o[1][k][1] for o in out]))} for k in ABLATION},
        "seconds_per_image": float(np.mean([o[2] for o in out])),
    }
    d = ROOT / "outputs" / "data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scan.json").write_text(json.dumps(rows, indent=1))
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
