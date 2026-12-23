"""Figures and demo video from the real photos.   python scripts/make_figures.py
Run scripts/evaluate.py first."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from crackdip import dataset, metrics as met, pipeline as pl, preprocessing as pp  # noqa: E402

OUT = ROOT / "outputs" / "figs"
SHOWCASE = ("001", "101", "093", "068")  # single crack, network, network, failure


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay(bgr, mask, color):
    out = bgr.copy()
    out[mask] = (0.3 * out[mask] + 0.7 * np.array(color)).astype(np.uint8)
    return rgb(out)


def stage_panel(name, img, gt, res):
    n, sk, m = res["normalize"], res["skeleton"], res["metrics"]
    skel = cv2.dilate(sk["skeleton_pruned"].astype(np.uint8), np.ones((2, 2), np.uint8))
    panels = [("1. Input", rgb(img), None), ("2. Shading-corrected", pp.for_display(n["I_shaded"]), "gray"),
              ("3. Frangi response", np.sqrt(res["frangi_V"]), "inferno"),
              ("4. After step-edge test", np.sqrt(res["frangi_V_suppressed"]), "inferno"),
              ("5. Segmentation", res["final_mask"], "gray"), ("6. Skeleton", skel, "gray"),
              ("7. Detected (red)", overlay(img, res["final_mask"], (0, 0, 255)), None),
              ("8. Annotation (green)", overlay(img, met.resize_to(gt, res["final_mask"].shape), (0, 200, 0)), None)]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.8))
    for ax, (title, data, cmap) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    fig.suptitle(f"CFD #{name}: {sk['classification']}   |   length {sk['length_ratio']:.2f} × diagonal   |   "
                 f"F1 {m['F1']:.2f}, with 2 px tolerance {m['F1_tol']:.2f}", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"stages_{name}.png", dpi=100)
    plt.close(fig)


def graph_figure(name, img, res):
    sk = res["skeleton"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.imshow(rgb(img))
    ys, xs = np.nonzero(sk["skeleton_pruned"])
    ax.scatter(xs, ys, s=3, c="cyan", linewidths=0, label="skeleton")
    for nodes, c, lab in ((sk["branch_nodes"], "yellow", "branch point"), (sk["end_nodes"], "red", "end point")):
        if nodes:
            y, x = zip(*nodes)
            ax.scatter(x, y, s=24, c=c, edgecolors="k", linewidths=0.6, label=lab, zorder=5)
    ax.axis("off")
    ax.legend(loc="lower right", fontsize=8)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / f"graph_{name}.png", dpi=130)
    plt.close(fig)


def triptych(path, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.4))
    for ax, (title, data) in zip(axes, panels):
        ax.imshow(data)
        ax.set_title(title, fontsize=16)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def charts():
    rows = json.loads((ROOT / "outputs/data/scan.json").read_text())
    s = json.loads((ROOT / "outputs/data/summary.json").read_text())

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    for key, color, lab in (("F1", "#1a365d", "strict"), ("F1_tol", "#dd6b20", "2 px tolerance")):
        v = [r[key] for r in rows]
        ax.hist(v, bins=bins, color=color, alpha=0.6, label=f"{lab}, mean {np.mean(v):.2f}")
    ax.set(xlabel="F1 per photo", ylabel="photos", title=f"F1 on {len(rows)} CFD photos")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "f1_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    items = sorted(s["classes"].items(), key=lambda kv: kv[1])
    bars = ax.barh([k for k, _ in items], [v for _, v in items], color="#1a365d")
    ax.bar_label(bars, padding=4)
    ax.set(title="Pattern labels given by the pipeline", xlabel="photos")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "pattern_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    items = list(s["ablation"].items())[::-1]
    bars = ax.barh([k for k, _ in items], [v["F1"] for _, v in items],
                   color=["#1a365d" if k == "Full pipeline" else "#a0aec0" for k, _ in items])
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(title="What each stage contributes (mean strict F1)", xlim=(0, 0.7))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=150)
    plt.close(fig)


def video():
    frames = [cv2.imread(str(OUT / f"stages_{n}.png")) for n in SHOWCASE]
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(OUT / "pipeline_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (w, h))
    for f in frames:
        for _ in range(8):  # 4 s each
            vw.write(f)
    vw.release()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SHOWCASE:
        img, gt = dataset.load(name)
        res = pl.run(img, gt)
        stage_panel(name, img, gt, res)
        graph_figure(name, img, res)
        det = overlay(img, res["final_mask"], (0, 0, 255))
        ann = overlay(img, met.resize_to(gt, res["final_mask"].shape), (0, 200, 0))
        if name == "101":
            triptych(OUT / "example_101.png", [("Photo", rgb(img)), ("Detected", det), ("Human annotation", ann)])
        if name == "068":
            triptych(OUT / "failure_068.png", [("Detected", det), ("Annotated", ann)])
    charts()
    video()
    print("figures written to", OUT)
