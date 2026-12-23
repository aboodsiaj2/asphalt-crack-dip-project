# Topological & Geometric Crack Pattern Analysis in Asphalt Pavements

**Course:** Digital Image Processing
**Students:** Ibrahim Abdalmajed (220212332), Abdalrhman Siag (220218356)

## Summary

We built a classical image processing pipeline that finds cracks in an ordinary pavement photo and
names their pattern. On 118 annotated photos it reaches a mean F1 of 0.59, or 0.81 when a 2 px offset
from the annotation is accepted. It found 5 of the 7 crack networks with 1 false alarm. Its main
weakness is faint hairline cracks, which break into fragments.

## 1. Problem

Manual pavement inspection is slow and subjective. Photos are cheap, but without calibration they
cannot give crack width in millimetres. They can still show the crack *pattern*, which matters for
maintenance: a single crack is usually sealed, while an alligator network often points to a failing
base and a structural repair.

The goal is to segment the crack and name its pattern from one photo, with stages that can each be
inspected and explained. Deep learning is outside the scope.

## 2. Data

We use the Crack Forest Dataset (CFD) [4]: 118 road photos of 480 × 320 px with a human annotation of
the crack pixels. `data/extra/` holds 37 more photos without annotation. They are used only as samples
in the interface.

The 118 photos are split into two fixed halves by taking alternate photos: 59 for development and
59 for testing.

## 3. Method

![All stages on photo 101](../outputs/figs/stages_101.png)

### 3.1 Color

The photo is converted to CIELAB. Lightness L\* is clamped at its 90th percentile to limit glare.
Pixels whose color is far from the mean of the photo (more than 8 standard deviations above the mean
chroma distance) are treated as foreign objects and replaced by the local mean.

The limit is high on purpose. We first used 2.5, but rust and soil make real cracks slightly brown,
so that mask erased parts of the cracks: with 2.5 the mean F1 is 0.51 instead of 0.59. The price is that
the mask is nearly inactive on CFD. It only removes small, strongly colored objects, and at most 1.5 %
of a photo can lie 8 standard deviations above the mean (Cantelli's inequality).

### 3.2 Shading

We subtract a 61 × 61 local mean, which removes slow changes in illumination, and apply a 3 × 3 median
filter against single-pixel grain. A 5 × 5 median also wipes out hairline cracks and lowers F1 to 0.57.
The map stays in floating point, so faint cracks are not lost to rounding. The original proposal used a local z-score. Dividing by the local standard
deviation also amplifies the grain in flat areas, so we keep the z-score only as a diagnostic view in
the interface.

### 3.3 Frangi filter

At each scale σ the Hessian eigenvalues, ordered so that |λ₁| ≤ |λ₂|, give the ridge response

  V = exp(−(λ₁/λ₂)² / 2β²) · (1 − exp(−(λ₁² + λ₂²) / 2c²)), for λ₂ > 0

The response is high on long dark ridges and low on round specks. We take the maximum over
σ = 1.8 and 2.5, with β = 0.5 and c equal to half the maximum Hessian norm.

### 3.4 Step-edge test

A crack is a valley, brighter on both sides. A shadow border is a step, bright on one side only. We
sample the image on each side of the ridge, along the Hessian eigenvector that crosses it, at a distance
of 6σ, where σ is the Frangi scale that won at that pixel (about 11 px for σ = 1.8 and 15 px for 2.5).
A pixel is kept when it is darker than the mean of the two sides and the difference between the sides is
at most 1.6 times that depth. The distance must be larger than the crack, or both samples fall inside it.
Near the image border a sample can fall outside the photo and is then taken from the border pixel. We
also tried mirroring the photo and using only the inner side: neither improved the mean F1.

### 3.5 Segmentation

Hysteresis thresholding uses the 78th and 95th percentiles of the response, followed by a 3 × 3
closing. A component of at least 70 px is then kept if it has one of two shapes:

- **elongated** (eccentricity ≥ 0.90): a single crack
- **sparse** (solidity ≤ 0.35): a network, which spreads in all directions but fills little of its
  convex hull

The second rule is needed because a network is not elongated. An eccentricity rule alone can remove it.

If no remaining piece has a skeleton of at least 45 px, the result is "no crack detected".

### 3.6 Skeleton and graph

The mask is thinned to 1 px and dead-end branches of up to 14 px (Euclidean length) are pruned. The skeleton becomes
a graph of end points, branch points and the paths between them, which gives:

- **closed loops** = |E| − |V| + C
- **total length**, divided by the image diagonal
- **direction** of the largest component, by PCA
- **tortuosity**, the mean ratio of path length to end-to-end distance

The graph uses m-adjacency [1]: a diagonal link is allowed only when the two pixels do not already
share a 4-neighbour. With plain 8-adjacency, touching pixels at a junction form small triangles that
the formula counts as loops. An earlier version had this error and counted 782 loops in the 118
photos where the skeletons enclosed only 23 regions.

### 3.7 Pattern label

| Label | Rule |
|---|---|
| no crack detected | no continuous piece of at least 45 px |
| alligator / web-like | total crack length ≥ 2.15 image diagonals |
| longitudinal | direction within 30° of vertical |
| transverse | direction within 30° of horizontal |
| diagonal | any other direction |

A single crack crosses the photo about once, while a network packs several diagonals of crack into it.
Longitudinal and transverse assume that the road runs vertically in the photo.

Loops are the more natural sign of a network, and we planned to use them. In practice small gaps in
the detected crack open most loops: the annotations contain 63 loops and our detections 10. In an
experiment, a rule based on loops and branch points found 3 of the 7 networks, while the length rule
found 5. We therefore report the loop count but do not use it for the label.

### 3.8 Photo size

All sizes above are in pixels and were set for 480 px photos. Larger photos are first reduced so that
their longer side is 480 px.

## 4. How the parameters were chosen

`scripts/tune.py` tries 36 combinations of Frangi scales, step-edge distance and hysteresis thresholds,
and 21 values of the length limit. The two halves are scored separately. The length limit of 2.15 finds
all four networks of the development half without a false alarm. Above 2.2 it loses photo 093.

The combination with the highest F1 on the development half uses a step-edge distance of 7σ. The pipeline
keeps the 6σ it already used, with the same scales and thresholds:

| Step-edge distance | F1, development half | F1, test half | Networks found, development half |
|---|---|---|---|
| 6σ (used) | 0.588 | 0.589 | 4 of 4 |
| 7σ (highest on development) | 0.596 | 0.581 | 4 of 4 |

The difference of 0.008 is small next to the spread between photos (standard deviation 0.14), and the
order is reversed on the test half. Since 6σ is not the development winner, and scores slightly better on
the test half, the test score is not a fully independent check of this choice.

The 3 × 3 median was compared with 5 × 5 on both halves and won on each. Three values were set while
looking at all 118 photos: the color limit (8), the solidity limit (0.35) and the minimum crack length
(45 px). This is a second reason why the test half is not fully independent.

## 5. Results

### 5.1 Segmentation

| | IoU | Precision | Recall | F1 | F1 with 2 px tolerance |
|---|---|---|---|---|---|
| All 118 photos | 0.43 | 0.58 | 0.64 | 0.59 | 0.81 |
| Development half | 0.43 | 0.60 | 0.62 | 0.59 | 0.81 |
| Test half | 0.43 | 0.57 | 0.65 | 0.59 | 0.81 |

The standard deviation of F1 over the 118 photos is 0.14.

Strict scores compare pixel by pixel. Cracks are only a few pixels wide, so a 1–2 px offset from the
annotation counts as an error twice. The tolerant score accepts pixels within 2 px. We report both.

![F1 per photo](../outputs/figs/f1_distribution.png)

### 5.2 What each stage contributes

![Mean F1 with one stage changed](../outputs/figs/ablation.png)

| Version | F1 | F1 with 2 px tolerance |
|---|---|---|
| Full pipeline | 0.59 | 0.81 |
| Without the step-edge test | 0.56 | 0.78 |
| Median 5 × 5 instead of 3 × 3 | 0.57 | 0.78 |
| Without the shape filter | 0.42 | 0.59 |
| Color limit 2.5 instead of 8 | 0.51 | 0.70 |
| Elongation rule only, no solidity rule | 0.57 | 0.78 |

### 5.3 Pattern label

![Labels given to the 118 photos](../outputs/figs/pattern_counts.png)

CFD has no pattern labels. As a reference we call a photo a network when its annotation encloses at
least two regions of 100 px or more. Seven photos qualify.

| | Networks found | Networks missed | False alarms |
|---|---|---|---|
| All 118 photos | 5 | 2 | 1 |
| Test half | 1 | 2 | 1 |

The false alarm is photo 034. It does show a network, but gaps in its annotation leave no closed region,
so our reference does not count it.

For the direction, we apply the same rule to the human annotation of the other 111 photos and compare.
The labels agree on 93 of them. This figure is flattering, because 101 of the 111 cracks are transverse:
88 of those are labelled correctly, but only 5 of the 10 longitudinal and diagonal ones.

### 5.4 Photos without a crack

We cut crack-free strips from the photos, at least 120 px high, and ran the pipeline on them. It
answered "no crack detected" for 56 of 58. It also gave this answer for 1 of the 118 photos that do
have a crack (055). The strips are smaller than a full photo and come from the same roads, so this is an
easy test. Full photos of clean roads with shadows and paint would be a harder one.

## 6. Limitations

![Failure case, photo 068](../outputs/figs/failure_068.png)

- **Faint cracks.** Low-contrast hairlines are found only in fragments. In photo 068 most of the
  network is missed and the label is wrong.
- **Few networks.** Seven examples, three of them in the test half, are too few for a reliable
  accuracy figure.
- **Framing.** The length limit depends on how much road the photo shows. It was tested only on CFD.
- **Width.** No width in millimetres, because the photos are not calibrated.

The next step would be to link crack fragments across small gaps, which would also make the loop count
usable for the label.

## 7. Implementation

The code is Python with OpenCV, scikit-image, SciPy and NetworkX. The pipeline is in `crackdip/`, and
`app.py` is a Streamlit interface that shows every stage. The tests in `tests/` use images with a
known answer: blank and noisy images, single lines, junctions, rings, grids and a shadow border.

## References

1. R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4th ed.
2. A. K. Jain. *Fundamentals of Digital Image Processing*.
3. A. F. Frangi et al. Multiscale vessel enhancement filtering. *MICCAI*, 1998.
4. Crack Forest Dataset. https://github.com/cuilimeng/CrackForest-dataset
5. T. Y. Zhang, C. Y. Suen. A fast parallel algorithm for thinning digital patterns. *Comm. ACM*, 1984.
