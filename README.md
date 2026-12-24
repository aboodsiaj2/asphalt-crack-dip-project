# Topological & Geometric Crack Pattern Analysis in Asphalt Pavements

Digital Image Processing course project by Ibrahim Abdalmajed (220212332) and Abdalrhman Siag (220218356).

The program takes an ordinary pavement photo, marks the cracks, and names their pattern:
transverse, longitudinal, diagonal, alligator / web-like, or no crack. It uses classical image
processing only, with no training and no deep learning.

![Photo, detection and human annotation](outputs/figs/example_101.png)

**Links:** [full report](report/REPORT.md) · [5-slide presentation](slides/presentation.pdf)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py.
```

Pick a sample photo or upload your own. The interface shows every stage and lets you download the result.

To reproduce the results, run these in order:

```bash
python scripts/evaluate.py       # metrics on the 118 photos -> outputs/data/
python scripts/make_figures.py   # figures and demo video    -> outputs/figs/
python scripts/make_slides.py    # presentation              -> slides/
python -m pytest                 # sanity checks
python scripts/tune.py           # optional and slow: how the parameters were chosen
```

## Results

Means over the 118 annotated photos of the Crack Forest Dataset (CFD), one parameter set for all photos.

| | IoU | Precision | Recall | F1 | F1 with 2 px tolerance |
|---|---|---|---|---|---|
| All 118 photos | 0.43 | 0.58 | 0.64 | **0.59** | **0.81** |
| Test half (59 photos) | 0.43 | 0.57 | 0.65 | 0.59 | 0.81 |

The pattern label found 5 of the 7 crack networks with 1 false alarm. With so few networks this is a
first estimate. See the [report](report/REPORT.md) for the method and the failure cases.

## Pipeline

1. **Color:** CIELAB, clamp glare, mask strong color outliers
2. **Shading:** subtract the local mean, then a median filter
3. **Frangi filter:** Hessian ridge detection at two scales
4. **Step-edge test:** drop shadow borders, which are dark on one side only
5. **Segmentation:** hysteresis, closing, shape filter
6. **Skeleton:** thin to 1 px and prune short spurs
7. **Graph and label:** length, direction, branches and closed loops

## Files

```
app.py            web interface
crackdip/         the pipeline, one module per group of stages
scripts/          evaluation, tuning, figures, slides
tests/            checks on images with a known answer
data/images/      118 CFD photos          data/groundTruth/  their annotations
data/extra/       37 photos without annotation, for the interface
outputs/          results, figures, demo video
report/           full report             slides/            presentation
```

## Data

Crack Forest Dataset: https://github.com/cuilimeng/CrackForest-dataset. Check its terms before reusing the photos.
