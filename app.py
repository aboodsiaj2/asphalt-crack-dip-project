"""Web interface for the crack pipeline.   streamlit run app.py"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from crackdip import dataset, metrics as met, pipeline as pl, preprocessing as pp, skeleton_graph as sg

ROOT = Path(__file__).resolve().parent
UPLOAD = "Upload my own photo"

st.set_page_config(page_title="Asphalt Crack Pattern Analyzer", layout="wide")
st.title("Asphalt Crack Pattern Analyzer")
st.caption("Classical image processing, no deep learning: CIELAB normalization, Frangi ridge "
           "filter, hysteresis segmentation, skeleton graph analysis.")


@st.cache_data(show_spinner="Running the pipeline...")
def analyze(img, params):
    return pl.run(img, params=params)


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def norm01(a):
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def overlay(bgr, mask, color):
    out = bgr.copy()
    out[mask] = (0.35 * out[mask] + 0.65 * np.array(color)).astype(np.uint8)
    return rgb(out)


def skeleton_view(bgr, sk):
    """Skeleton with branch points (yellow) and end points (red), drawn at 2x."""
    k = 2
    out = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    line = cv2.resize(sk["skeleton_pruned"].astype(np.uint8), None, fx=k, fy=k,
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    out[line] = (255, 255, 0)
    for nodes, color in ((sk["branch_nodes"], (0, 220, 255)), (sk["end_nodes"], (0, 0, 255))):
        for y, x in nodes:
            cv2.circle(out, (k * x, k * y), 5, color, -1, cv2.LINE_AA)
    return rgb(out)


def png(img_rgb):
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


ABOUT = {
    "Pattern": "The detected crack type. Alligator means a network of cracks.",
    "Length ÷ diagonal": "Total crack length relative to the image diagonal.",
    "Orientation": "The main angle (direction) of the crack.",
    "Closed loops": "Number of completely closed loops formed by the cracks.",
    "Branch points": "Number of points where a crack splits into multiple paths.",
    "IoU": "Overall overlap between our result and the human drawing.",
    "Precision": "How much of what we marked in red is a real crack.",
    "Recall": "How much of the real crack our program found.",
    "F1": "One accuracy score combining Precision and Recall.",
    "F1 (2 px tolerance)": "F1 score allowing a 2-pixel margin of error.",
}


def number(col, label, value):
    """One result: its name, what it means, then the value."""
    col.markdown(f"<div style='min-height:5.4rem;line-height:1.35'><b>{label}</b><br>"
                 f"<span style='font-size:0.85rem;opacity:0.75'>{ABOUT[label]}</span></div>",
                 unsafe_allow_html=True)
    col.metric(label, value, label_visibility="collapsed")


with st.sidebar:
    st.header("Photo")
    extra = sorted((ROOT / "data" / "extra").glob("*.jpg"))
    options = [UPLOAD] + [f"CFD #{n}" for n in dataset.names()] + [f"Extra {p.stem} (no annotation)" for p in extra]
    choice = st.selectbox("Pavement photo", options, index=1)
    uploaded = st.file_uploader("Photo file", type=["jpg", "jpeg", "png"]) if choice == UPLOAD else None

    st.header("Parameters")
    t_low = st.slider("Hysteresis low threshold (percentile)", 50, 89, int(pl.DEFAULTS["t_low_pct"]))
    t_high = st.slider("Hysteresis high threshold (percentile)", 90, 99, int(pl.DEFAULTS["t_high_pct"]))
    min_area = st.slider("Minimum component area (px)", 5, 150, pl.DEFAULTS["min_area"])
    st.caption("The reported results use the default values.")

img, gt, name = None, None, ""
if choice == UPLOAD:
    if uploaded is not None:
        try:
            pil = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        except Exception:
            st.error("This file could not be read as an image. Try a JPG or PNG photo.")
            st.stop()
        img, name = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), Path(uploaded.name).stem
elif choice.startswith("CFD"):
    name = choice.split("#")[1]
    img, gt = dataset.load(name)
else:
    name = choice.split()[1]
    img = cv2.imread(str(ROOT / "data" / "extra" / f"{name}.jpg"))

if img is None:
    st.info("Upload a pavement photo in the sidebar, or pick one of the CFD samples.")
    st.stop()

res = analyze(img, {"t_low_pct": t_low, "t_high_pct": t_high, "min_area": min_area})
photo, mask, sk = res["image"], res["final_mask"], res["skeleton"]
if photo.shape != img.shape:
    st.caption(f"Photo resized from {img.shape[1]}×{img.shape[0]} to {photo.shape[1]}×{photo.shape[0]} px, "
               "the scale the filters were set for.")

found = sk["classification"] != sg.NO_CRACK
if not found:
    st.success("No crack detected in this photo.")
else:
    c = st.columns(5)
    number(c[0], "Pattern", sk["classification"].split(" /")[0].capitalize())
    number(c[1], "Length ÷ diagonal", f"{sk['length_ratio']:.2f}")
    number(c[2], "Orientation", f"{sk['orientation_deg']:.0f}°")
    number(c[3], "Closed loops", sk["cycles"])
    number(c[4], "Branch points", len(sk["branch_nodes"]))

scores = met.evaluate(mask, gt) if gt is not None else None
if scores:
    c = st.columns(5)
    for col, (label, key) in zip(c, [("IoU", "IoU"), ("Precision", "Precision"), ("Recall", "Recall"),
                                     ("F1", "F1"), ("F1 (2 px tolerance)", "F1_tol")]):
        number(col, label, f"{scores[key]:.2f}")

detected = overlay(photo, mask, (0, 0, 255))
c1, c2 = st.columns(2)
c1.image(rgb(photo), caption="Input photo", width="stretch")
c2.image(detected, caption="Detected crack (red)", width="stretch")

report = {"photo": name, "pattern": sk["classification"], "length_ratio": round(sk["length_ratio"], 3),
          "orientation_deg": round(sk["orientation_deg"], 1), "closed_loops": sk["cycles"],
          "branch_points": len(sk["branch_nodes"]), "mean_tortuosity": round(sk["mean_tortuosity"], 3),
          "metrics": {k: round(v, 3) for k, v in scores.items()} if scores else None}
d1, d2, _ = st.columns([1, 1, 3])
d1.download_button("Download overlay (PNG)", png(detected), f"{name}_detected.png", "image/png")
d2.download_button("Download results (JSON)", json.dumps(report, indent=2), f"{name}_results.json",
                   "application/json")

st.subheader("Pipeline stages")
tabs = st.tabs(["1. Color", "2. Shading", "3. Frangi", "4. Step-edge test", "5. Segmentation",
                "6–7. Skeleton graph", "Ground truth"])
with tabs[0]:
    a, b = st.columns(2)
    a.image(norm01(res["normalize"]["chroma"]), caption="Chroma distance from the frame mean", width="stretch")
    b.image(norm01(res["normalize"]["L_clamped"]), caption="Lightness clamped at the 90th percentile", width="stretch")
with tabs[1]:
    a, b = st.columns(2)
    a.image(pp.for_display(res["normalize"]["I_shaded"]), caption="Shading-corrected (used by the filter)", width="stretch")
    b.image(norm01(np.clip(res["normalize"]["I_norm"], -3, 3)),
            caption="Local z-score (diagnostic only: it amplifies the grain)", width="stretch")
with tabs[2]:
    st.image(norm01(np.sqrt(res["frangi_V"])), caption="Frangi response (square root, for visibility)", width="stretch")
with tabs[3]:
    st.image(norm01(np.sqrt(res["frangi_V_suppressed"])), caption="After removing one-sided edges", width="stretch")
with tabs[4]:
    a, b = st.columns(2)
    a.image(res["segmentation"]["closed"].astype(float), caption="Hysteresis + closing", width="stretch")
    b.image(mask.astype(float), caption="After the shape filter", width="stretch")
with tabs[5]:
    st.image(skeleton_view(photo, sk), caption="Skeleton (cyan), branch points (yellow), end points (red)",
             width="stretch")
with tabs[6]:
    if gt is None:
        st.info("This photo has no annotation, so no metrics are shown.")
    else:
        st.image(overlay(photo, met.resize_to(gt, mask.shape), (0, 200, 0)), caption="Human annotation (green)",
                 width="stretch")

st.caption("Digital Image Processing · Ibrahim Abdalmajed (220212332) · Abdalrhman Siag (220218356) · "
           "Photos: CFD, Crack Forest Dataset")
