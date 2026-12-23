"""Choose parameters on the development half only, then report the same settings
on the test half.   python scripts/tune.py

1. Frangi scales, step-edge distance and hysteresis thresholds, by mean F1. The script
   prints the winner and, next to it, the setting the pipeline uses.
2. web_length_ratio: best F1 for finding photos whose annotation encloses at
   least two regions."""
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crackdip import dataset, pipeline as pl, skeleton_graph as sg  # noqa: E402

SCALES = ((1.0, 1.8, 3.0), (1.8, 2.5), (1.8, 3.0))
DISTANCES = (3, 5, 6, 7)  # in units of the winning scale
LOW_HIGH = ((70, 95), (78, 95), (85, 95))
GRID = [{"scales": s, "step_d_sigmas": d, "t_low_pct": lo, "t_high_pct": hi}
        for s, d, (lo, hi) in itertools.product(SCALES, DISTANCES, LOW_HIGH)]
THRESHOLDS = np.arange(1.0, 3.01, 0.1)


def job(name):
    img, gt = dataset.load(name)
    out = [pl.run(img, gt, params) for params in GRID]
    return ([r["metrics"]["F1"] for r in out],
            [r["skeleton"]["length_ratio"] for r in out],
            sg.analyze_skeleton(gt, min_hole=100)["cycles"])


def web_f1(ratio, web, t):
    p = ratio >= t
    tp, fp, fn = int((p & web).sum()), int((p & ~web).sum()), int((~p & web).sum())
    return 2 * tp / max(1, 2 * tp + fp + fn), (tp, fp, fn)


if __name__ == "__main__":
    names = dataset.names()
    with Pool() as pool:
        rows = pool.map(job, names, chunksize=2)
    f1, ratios = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    web = np.array([r[2] for r in rows]) >= 2
    dev = np.isin(names, dataset.split(names)[0])

    print("F1 dev  F1 test  parameters (best 15)")
    for i in np.argsort(-f1[dev].mean(axis=0))[:15]:
        print(f"{f1[dev, i].mean():.3f}   {f1[~dev, i].mean():.3f}    {GRID[i]}")
    winner = int(f1[dev].mean(axis=0).argmax())
    used = GRID.index({k: pl.DEFAULTS[k] for k in GRID[0]})
    for title, i in (("Highest F1 on the development half", winner), ("Used in the pipeline", used)):
        found = web_f1(ratios[dev, i], web[dev], pl.DEFAULTS["web_length_ratio"])[1]
        print(f"\n{title}: {GRID[i]}\n  F1 dev {f1[dev, i].mean():.3f}, networks on dev (tp, fp, fn) {found}")
    ratio = ratios[:, used]

    print(f"\nPhotos whose annotation encloses >= 2 regions:",
          [n for n, w in zip(names, web) if w])
    print("web_length_ratio   F1 dev (tp,fp,fn)     F1 test (tp,fp,fn)")
    for t in THRESHOLDS:
        a, b = web_f1(ratio[dev], web[dev], t), web_f1(ratio[~dev], web[~dev], t)
        print(f"{t:>8.1f}           {a[0]:.2f} {a[1]}      {b[0]:.2f} {b[1]}")
    auc = np.mean([(p > q) + 0.5 * (p == q) for p in ratio[web] for q in ratio[~web]])
    print(f"AUC of length_ratio, all photos: {auc:.2f}")
