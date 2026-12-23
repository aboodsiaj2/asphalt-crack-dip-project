"""
Stage III: skeletonization, spur pruning, topological + geometric descriptors and
pattern classification.

Adjacency matters here. With plain 8-adjacency, three mutually touching skeleton
pixels at a junction form a small triangle, which |E| - |V| + C counts as a
closed loop even though the crack has none. We therefore use *m-adjacency*
(mixed adjacency, Gonzalez & Woods ch. 2): a diagonal link is allowed only when
the two pixels do not already share a 4-neighbour. This removes the ambiguous
paths, so the cycle count equals the number of regions the crack encloses.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from skimage.measure import label
from skimage.morphology import skeletonize

NO_CRACK = "no crack detected"
WEB = "alligator / web-like"


def thin(mask: np.ndarray) -> np.ndarray:
    """1-px skeleton (scikit-image's Zhang-Suen thinning)."""
    return skeletonize(mask)


def _component_sizes(mask: np.ndarray, connectivity: int):
    lbl = label(mask, connectivity=connectivity)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl, sizes


def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    """Fill enclosed background regions smaller than max_area px. Pinholes in the
    binary mask would otherwise become loops in the skeleton."""
    padded = np.pad(mask.astype(bool), 1, constant_values=False)
    lbl, sizes = _component_sizes(~padded, connectivity=1)
    small = sizes < max_area
    small[0] = False
    return (padded | small[lbl])[1:-1, 1:-1]


def largest_component(mask: np.ndarray) -> np.ndarray:
    lbl, sizes = _component_sizes(mask, connectivity=2)
    if sizes.max() == 0:
        return mask.astype(bool)
    return lbl == int(np.argmax(sizes))


def skeleton_to_graph(skel: np.ndarray) -> nx.Graph:
    """Pixel graph of the skeleton under m-adjacency."""
    ys, xs = np.nonzero(skel)
    pts = set(zip(ys.tolist(), xs.tolist()))
    G = nx.Graph()
    G.add_nodes_from(pts)
    for y, x in pts:
        for q in ((y, x + 1), (y + 1, x)):
            if q in pts:
                G.add_edge((y, x), q)
        for dx in (-1, 1):
            q = (y + 1, x + dx)
            if q in pts and (y, x + dx) not in pts and (y + 1, x) not in pts:
                G.add_edge((y, x), q)
    return G


def prune_spurs(skel: np.ndarray, min_len: float = 14) -> np.ndarray:
    """Iteratively remove dead-end branches of at most min_len px that hang off a
    junction. Length is Euclidean (a diagonal step counts sqrt(2)), so slanted and
    straight spurs are treated alike. Isolated line segments are never removed."""
    G = skeleton_to_graph(skel)
    changed = True
    while changed:
        changed = False
        for ep in [n for n, d in G.degree() if d == 1]:
            if ep not in G or G.degree(ep) != 1:
                continue
            path, prev, cur, length = [ep], None, ep, 0.0
            while True:
                nxt = [n for n in G.neighbors(cur) if n != prev]
                if len(nxt) != 1:
                    break
                length += float(np.hypot(cur[0] - nxt[0][0], cur[1] - nxt[0][1]))
                prev, cur = cur, nxt[0]
                if length > min_len:
                    break
                if G.degree(cur) >= 3:
                    G.remove_nodes_from(path)
                    changed = True
                    break
                path.append(cur)
    out = np.zeros_like(skel, dtype=bool)
    for y, x in G.nodes():
        out[y, x] = True
    return out


def _path_length(path) -> float:
    d = np.diff(np.asarray(path, dtype=np.float64), axis=0)
    return float(np.sqrt((d ** 2).sum(axis=1)).sum())


def build_topology_graph(skel: np.ndarray) -> nx.MultiGraph:
    """Collapse the pixel graph: nodes = end points and branch points, edges =
    the pixel paths between them. A closed ring with no junction gets one node
    and one self-loop, so it still counts as one cycle."""
    G = skeleton_to_graph(skel)
    topo = nx.MultiGraph()
    for comp in nx.connected_components(G):
        special = {n for n in comp if G.degree(n) != 2} or {min(comp)}
        topo.add_nodes_from(special)
        used = set()  # directed first steps already walked from the other end
        for s in special:
            for nbr in G.neighbors(s):
                if (s, nbr) in used:
                    continue
                path = [s, nbr]
                while path[-1] not in special:
                    path.append(next(n for n in G.neighbors(path[-1]) if n != path[-2]))
                used.add((s, nbr))
                used.add((path[-1], path[-2]))
                topo.add_edge(s, path[-1], path=path, arc_len=_path_length(path))
    return topo


def cycle_rank(topo: nx.MultiGraph) -> int:
    """Cycles = |E| - |V| + C (first Betti number): number of independent loops."""
    if topo.number_of_nodes() == 0:
        return 0
    return (topo.number_of_edges() - topo.number_of_nodes()
            + nx.number_connected_components(topo))


def mean_tortuosity(topo: nx.MultiGraph) -> float:
    """Mean of arc length / chord length over edges of at least 5 px.
    1 = straight, larger = wavier. Self-loops have no chord and are skipped."""
    out = []
    for u, v, data in topo.edges(data=True):
        chord = float(np.hypot(u[0] - v[0], u[1] - v[1]))
        if chord >= 5.0:
            out.append(data["arc_len"] / chord)
    return float(np.mean(out)) if out else 1.0


def orientation_angle(skel: np.ndarray) -> float:
    """Dominant direction in degrees [0, 180), 0 = horizontal, from the 2x2
    covariance eigen-analysis (PCA) of the skeleton pixel coordinates."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 2:
        return 0.0
    evals, evecs = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(np.float64)))
    vx, vy = evecs[:, np.argmax(evals)]
    return float(np.degrees(np.arctan2(vy, vx)) % 180)


def classify_pattern(length_ratio: float, orientation_deg: float,
                     web_length_ratio: float) -> str:
    """Rule-based pattern label.

    no crack      -> empty skeleton
    alligator/web -> total crack length >= web_length_ratio image diagonals: a
                     single crack crosses the frame about once, a network folds
                     several diagonals of crack into the same frame
    otherwise     -> direction of the dominant crack, within 30 deg of vertical
                     (longitudinal), of horizontal (transverse), or neither
    """
    if length_ratio == 0:
        return NO_CRACK
    if length_ratio >= web_length_ratio:
        return WEB
    if abs(orientation_deg - 90) <= 30:
        return "longitudinal"
    if min(orientation_deg, 180 - orientation_deg) <= 30:
        return "transverse"
    return "diagonal"


def analyze_skeleton(mask: np.ndarray, min_spur: int = 14, min_hole: int = 30,
                     web_length_ratio: float = 2.15) -> dict:
    """Descriptors of the whole detected crack mask. Orientation is taken from the
    largest connected component, everything else from all components."""
    skel0 = thin(fill_small_holes(mask, min_hole))
    skel = prune_spurs(skel0, min_spur)
    topo = build_topology_graph(skel)
    total_len = sum(d["arc_len"] for _, _, d in topo.edges(data=True))
    length_ratio = total_len / float(np.hypot(*mask.shape))
    main = largest_component(skel)
    orientation = orientation_angle(main)
    deg = dict(topo.degree())
    return {
        "skeleton_raw": skel0,
        "skeleton_pruned": skel,
        "topo_graph": topo,
        "n_components": nx.number_connected_components(topo) if len(topo) else 0,
        "branch_nodes": [n for n, d in deg.items() if d >= 3],
        "end_nodes": [n for n, d in deg.items() if d == 1],
        "cycles": cycle_rank(topo),
        "mean_tortuosity": mean_tortuosity(topo),
        "orientation_deg": orientation,
        "longest_px": int(main.sum()),
        "total_length_px": total_len,
        "length_ratio": length_ratio,
        "classification": classify_pattern(length_ratio, orientation, web_length_ratio),
    }
