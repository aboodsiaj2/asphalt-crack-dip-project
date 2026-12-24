"""Five-slide deck: slides/presentation.pdf (+ PNG pages).   python scripts/make_slides.py
Every number is read from outputs/data/, so the deck always matches the results."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG, OUT = ROOT / "outputs" / "figs", ROOT / "slides"
S = json.loads((ROOT / "outputs/data/summary.json").read_text())
ROWS = {r["name"]: r for r in json.loads((ROOT / "outputs/data/scan.json").read_text())}
NAVY, RED, GREY = "#1a365d", "#c53030", "#4a5568"
plt.rcParams["font.family"] = ["DejaVu Sans"]


def slide(num, title, subtitle):
    fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
    fig.text(0.04, 0.955, title, fontsize=25, fontweight="bold", color=NAVY, va="top")
    fig.text(0.04, 0.875, subtitle, fontsize=14, color=GREY, va="top")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.825, 0.825], color=RED, linewidth=2))
    fig.text(0.96, 0.03, f"{num}/5", fontsize=11, color=GREY, ha="right")
    return fig


def picture(fig, box, path, title=None):
    ax = fig.add_axes(box)
    ax.imshow(mpimg.imread(path))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13, color=GREY)
    return ax


def block(fig, x, y, head, lines, size=14, gap=0.043):
    fig.text(x, y, head, fontsize=size + 1, fontweight="bold", color=NAVY, va="top")
    for i, t in enumerate(lines):
        fig.text(x, y - 0.05 - i * gap, t, fontsize=size, color="#1a202c", va="top")


def slide1():
    fig = slide(1, "Crack Pattern Analysis in Asphalt Pavements",
                "Classical image processing: from a photo to a crack map and a pattern label")
    picture(fig, [0.04, 0.13, 0.5, 0.64], ROOT / "data/images/101.jpg", "Alligator cracking, CFD photo #101")
    block(fig, 0.58, 0.77, "Problem", ["Manual inspection is slow and subjective.",
                                       "Uncalibrated photos cannot give width in mm."])
    block(fig, 0.58, 0.58, "Why the pattern matters", ["Single crack: seal it.",
                                                      "Alligator network: often a failing base,",
                                                      "so it may need structural repair."])
    block(fig, 0.58, 0.345, "Goal", ["Find the crack and name its pattern from", "one ordinary photo, without deep learning."])
    fig.text(0.04, 0.05, "Digital Image Processing   |   Ibrahim Abdalmajed (220212332)   ·   Abdalrhman Siag (220218356)",
             fontsize=12, color=GREY)
    return fig


def slide2():
    fig = slide(2, "Pipeline", "Seven classical stages, each one can be inspected in the interface")
    steps = [("1. Color", "CIELAB: clamp\nglare, mask strong\ncolor outliers"),
             ("2. Shading", "Subtract local\nmean, then\nmedian filter"),
             ("3. Frangi", "Hessian ridge\nfilter at scales\n" + "σ = 1.8 and 2.5"),
             ("4. Step edge", "Compare both\nsides of the ridge,\ndrop shadows"),
             ("5. Segment", "Hysteresis,\nclosing,\nshape filter"),
             ("6. Skeleton", "Thin to 1 px,\nprune short\nspurs"),
             ("7. Classify", "Length and\nPCA direction\ngive the label")]
    w, gap = 0.119, 0.0145
    for i, (t, d) in enumerate(steps):
        x = 0.04 + i * (w + gap)
        fig.add_artist(plt.Rectangle((x, 0.52), w, 0.25, facecolor=NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.735, t, ha="center", va="top", fontsize=13, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.67, d, ha="center", va="top", fontsize=11, color="white", linespacing=1.45)
        if i < 6:
            fig.text(x + w + gap / 2, 0.645, "›", ha="center", va="center", fontsize=20, color=RED)
    simple = ["", "Fixes the lighting\nusing the average\nof the area around\neach pixel.",
              "Thin dark lines\nbecome bright,\nand dots become\nweak.",
              "A crack is like\na valley: both sides\nare brighter.",
              "Keep strong pixels,\nand medium pixels\nthat touch strong\nones.",
              "The crack is now\none pixel wide.\nYellow: branches.\nRed: end points.", ""]
    for i, t in enumerate(simple):
        fig.text(0.04 + i * (w + gap) + w / 2, 0.495, t, ha="center", va="top", fontsize=12, color="#1a202c", linespacing=1.4)
    fig.text(0.04, 0.31, "Ridge filter", fontsize=14, fontweight="bold", color=NAVY, va="top")
    fig.text(0.04, 0.225, r"$V_\sigma=\exp\left(-\frac{(\lambda_1/\lambda_2)^2}{2\beta^2}\right)"
                         r"\left(1-\exp\left(-\frac{\lambda_1^2+\lambda_2^2}{2c^2}\right)\right),\ \lambda_2>0$",
             fontsize=17, va="center")
    fig.text(0.58, 0.31, "Closed loops in the skeleton graph", fontsize=14, fontweight="bold", color=NAVY, va="top")
    fig.text(0.58, 0.225, r"$\mathrm{Loops}=|E|-|V|+C$", fontsize=17, va="center")
    fig.text(0.04, 0.145, "Two shapes pass the filter in stage 5: elongated components (single cracks) and sparse ones "
                         "(networks).\nThe graph uses m-adjacency, so touching pixels at a junction are not counted as loops.",
             fontsize=12, color=GREY, va="top", linespacing=1.5)
    return fig


def slide3():
    r = ROWS["101"]
    fig = slide(3, "Real Example: an Alligator Network", "CFD photo #101, direct pipeline output")
    picture(fig, [0.04, 0.1, 0.92, 0.70], FIG / "example_101.png")
    fig.text(0.5, 0.085, f"Label: {r['classification']}      Crack length: {r['length_ratio']:.1f} × image diagonal      "
                         f"F1: {r['F1']:.2f} strict, {r['F1_tol']:.2f} with 2 px tolerance",
             fontsize=14, fontweight="bold", color=NAVY, ha="center")
    return fig


def slide4():
    a, t = S["all"], S["test"]
    fig = slide(4, "Results", f"{S['n_images']} annotated photos, one parameter set for all of them")
    picture(fig, [0.03, 0.33, 0.45, 0.47], FIG / "f1_distribution.png")
    picture(fig, [0.51, 0.33, 0.46, 0.47], FIG / "ablation.png")
    cols = ["", "IoU", "Precision", "Recall", "F1", "F1, 2 px tolerance"]
    keys = ("IoU", "Precision", "Recall", "F1", "F1_tol")
    body = [["All 118 photos", *(f"{a[k]['mean']:.2f}" for k in keys)],
            ["Test half only", *(f"{t[k]['mean']:.2f}" for k in keys)]]
    xs = [0.05, 0.38, 0.49, 0.60, 0.70, 0.84]
    for j, c in enumerate(cols):
        fig.text(xs[j], 0.27, c, fontsize=13, fontweight="bold", color=NAVY, ha="left" if j == 0 else "center")
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.255, 0.255], color="#cbd5e0", linewidth=1))
    for i, row in enumerate(body):
        for j, c in enumerate(row):
            fig.text(xs[j], 0.215 - i * 0.05, c, fontsize=13, ha="left" if j == 0 else "center")
    fig.text(0.05, 0.085, "Most cracks are 1–5 px wide, so an annotation offset of 1–2 px counts as an error in the strict score.",
             fontsize=12, color=GREY)
    return fig


def slide5():
    w, t = S["web"]["all"], S["web"]["test"]
    fig = slide(5, "Limitations and Conclusion", "Where it fails, and what we can claim")
    picture(fig, [0.04, 0.36, 0.44, 0.42], FIG / "failure_068.png")
    fig.text(0.26, 0.335, "Failure: faint network #068. Red: detected. Green: annotated.", fontsize=12, color=GREY, ha="center")
    block(fig, 0.53, 0.77, "Limitations", [
        "Faint hairline cracks break into fragments.",
        "Gaps open the loops, so we classify networks",
        "by total crack length, not by loop count.",
        f"Networks found: {w['tp']} of {w['tp'] + w['fn']}, false alarms: {w['fp']}.",
        f"In the test half: {t['tp']} of {t['tp'] + t['fn']}, so this is a first estimate.",
        "No width in mm, because there is no calibration."])
    block(fig, 0.53, 0.42, "Conclusion", [
        f"Mean F1 {S['all']['F1']['mean']:.2f} strict, {S['all']['F1_tol']['mean']:.2f} with 2 px tolerance,",
        "with no training and every stage explainable."])
    block(fig, 0.04, 0.25, "Next step", ["Link crack fragments across small gaps, then test the loop count again."])
    fig.text(0.04, 0.05, "Photos and annotations: CFD (Crack Forest Dataset)", fontsize=12, color=GREY)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT / "presentation.pdf") as pdf:
        for i, make in enumerate((slide1, slide2, slide3, slide4, slide5), 1):
            fig = make()
            fig.savefig(OUT / f"slide_{i}.png", dpi=110)
            pdf.savefig(fig)
            plt.close(fig)
    print("slides written to", OUT)
