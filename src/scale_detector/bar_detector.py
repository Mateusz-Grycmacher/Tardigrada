"""Scale bar detection: a straight, solid, uniformly thick bar of one colour (black, white or saturated) at any
angle, best with text or end caps next to it. Finds the bar only, the value is read separately.

candidates() finds all straight bars with their features; two ways to decide which are scale bars:
- detect_bars: hand set rules (no model),
- classify_bars: a small gradient boosting model on the same features, trained on synthetic scales
  (synthetic/scale_bars.py, train_classifier.py) and stored as JSON trees evaluated with numpy."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK_SIDE = 1600  # images are resized so that the longer side has this length

# OpenCV hue (0-180) ranges of saturated bar colours
HUE_BINS = {"red": ((0, 8), (165, 180)), "yellow": ((15, 35),), "green": ((35, 85),), "blue": ((95, 130),),
            "magenta": ((130, 165),)}
MASK_NAMES = ["dark", "light", *HUE_BINS]


def make_masks(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    masks = {"dark": gray < 70, "light": gray > 210}
    saturated = (s > 120) & (v > 70)
    for name, ranges in HUE_BINS.items():
        in_range = np.zeros_like(saturated)
        for lo, hi in ranges:
            in_range |= (h >= lo) & (h < hi)
        masks[name] = saturated & in_range
    return gray, {k: m.astype(np.uint8) for k, m in masks.items()}


def char_like(stats, min_px=5, max_px=200):
    """Components the size of a letter or digit: (centroid x, y, height) of each"""
    x, y, w, h, area = stats[1:].T
    keep = (np.maximum(w, h) >= min_px) & (np.maximum(w, h) <= max_px) & (area >= 8) & (w <= 3 * h)
    return np.stack([x + w / 2, y + h / 2, h], axis=1)[keep].astype(np.float32)


def analyse_component(comp, gray, offset):
    """Geometry of one component (uint8 crop mask); None if it is not a straight bar of constant thickness"""
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, -1)  # text inside a bar (white on black) must not break it
    ys, xs = np.nonzero(filled)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    mean = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    e1, e2 = vecs[:, 1], vecs[:, 0]
    u, w = (pts - mean) @ e1, (pts - mean) @ e2
    length = u.max() - u.min() + 1
    thick = len(pts) / length
    if thick < 1.2 or length / thick < 8:
        return None

    bw = max(2.0, round(thick))  # bins along the bar, so that a diagonal 1 px line still has full bins
    n_bins = int(np.ceil(length / bw))
    idx = np.minimum(((u - u.min()) / bw).astype(int), n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins) / bw
    w_sum = np.bincount(idx, weights=w, minlength=n_bins)
    centre = np.divide(w_sum, counts * bw, out=np.zeros(n_bins), where=counts > 0)
    t_med = np.median(counts[counts > 0])
    c_med = np.median(centre[counts > 0])
    good = (np.abs(counts - t_med) <= max(1.5, 0.35 * t_med)) & (np.abs(centre - c_med) <= max(1.5, 0.5 * t_med))
    if good.mean() < 0.75 or length / t_med < 8:
        return None

    # end caps or ticks: bins clearly thicker than the bar
    thicker = counts > 2 * t_med
    caps = bool(thicker[:max(1, n_bins // 15)].any() and thicker[-max(1, n_bins // 15):].any())
    n_ticks = int(np.sum(np.diff(thicker.astype(int)) == 1))

    # contrast between the bar and a ring around it
    near = cv2.dilate(filled, np.ones((3, 3), np.uint8))
    ring = cv2.dilate(filled, np.ones((5, 5), np.uint8), iterations=2) & (1 - near)
    oy, ox = offset
    g = gray[oy:oy + comp.shape[0], ox:ox + comp.shape[1]]
    if ring.sum() == 0:
        return None
    contrast = abs(float(g[comp > 0].mean()) - float(g[ring > 0].mean()))
    # a drawn bar is one flat colour on a flat background; an edge of an animal or debris is not
    core = cv2.erode(comp, np.ones((3, 3), np.uint8)) if t_med >= 4 else comp
    bar_std = float(g[core > 0].std()) if core.any() else float(g[comp > 0].std())
    ring_std = float(g[ring > 0].std())

    # the bar end points along its axis (centre line), in the crop frame plus offset
    p1 = mean + e1 * u.min() + e2 * c_med
    p2 = mean + e1 * u.max() + e2 * c_med
    bar = {"p1": p1 + [ox, oy], "p2": p2 + [ox, oy], "length": float(length), "thickness": float(t_med),
           "straight": float(good.mean()), "caps": caps, "ticks": n_ticks, "contrast": contrast, "bar_std": bar_std,
           "ring_std": ring_std,
           "centre": mean + [ox, oy], "e1": e1, "e2": e2}
    bar.update(profile_features(gray, bar, fg=float(g[comp > 0].mean()), bg=float(g[ring > 0].mean())))
    return bar


def sample(gray, pts):
    """Bilinear gray values at float (x, y) points, the edge value outside the image"""
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.remap(gray, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel() \
        .astype(np.float32)


def profile_features(gray, bar, fg, bg):
    """How the bar meets the background, normalised by its contrast (0 = background, 1 = bar):
    - end_ext: the strongest continuation past one of its ends (a contour goes on, a drawn bar stops),
    - edge_width: px from 20% to 80% across its long sides (drawn: sharp; optics: blurred),
    - halo: how far the background next to it differs from the background further away (phase/DIC halos),
    - flat: unevenness of the inside across the bar."""
    c = fg - bg
    if abs(c) < 1:
        return {"end_ext": 1.0, "edge_width": 99.0, "halo": 1.0, "flat": 1.0}
    e1, e2 = bar["e1"], bar["e2"]
    p1, p2, t, L = bar["p1"], bar["p2"], bar["thickness"], bar["length"]

    d = np.arange(t / 2 + 3, t / 2 + 3 + max(6.0, 0.1 * L))
    ext = [np.mean(np.abs(sample(gray, p[None] + s * d[:, None] * e1) - bg)) / abs(c) for p, s in ((p1, -1), (p2, 1))]

    along = np.linspace(0.2, 0.8, 15)
    offs = np.arange(-(t / 2 + 6), t / 2 + 6 + 0.01, 0.5)
    pts = (p1 + along[:, None] * (p2 - p1))[:, None, :] + offs[None, :, None] * e2
    prof = (sample(gray, pts.reshape(-1, 2)).reshape(len(along), len(offs)).mean(axis=0) - bg) / c
    trans = (prof > 0.2) & (prof < 0.8)
    edge_width = trans.sum() * 0.5 / 2
    inner = np.abs(offs) <= max(0.5, t / 2 - 1)
    flat = float(np.std(prof[inner])) if inner.sum() > 1 else 0.0

    far = np.arange(t / 2 + 8, t / 2 + 16)
    far_pts = [(p1 + a * (p2 - p1)) + s * o * e2 for a in along for s in (-1, 1) for o in far]
    halo = abs(float(np.mean(sample(gray, far_pts))) - bg) / abs(c)
    return {"end_ext": float(max(ext)), "edge_width": float(edge_width), "halo": halo, "flat": flat}


def count_text_near(bar, chars):
    """Letters of one text line next to the bar: similar height, in a line parallel to it, close to it and not
    past its ends (or inside a thick bar, white on black); the size of the largest such group"""
    if len(chars) == 0:
        return 0
    d = chars[:, :2] - bar["centre"]
    u, w, h = d @ bar["e1"], d @ bar["e2"], chars[:, 2]
    L, t = bar["length"], bar["thickness"]
    gap = np.abs(w) - t / 2 - h / 2
    beside = (np.abs(u) <= 0.6 * L) & (gap >= -2) & (gap <= 2.5 * h) & (h <= 0.6 * L) & (h >= max(5, 0.5 * t)) \
        & (h <= 12 * t + 20)
    inside = (np.abs(u) <= 0.5 * L) & (np.abs(w) <= t / 2) & (h < t) & (h >= 5)
    best = 0
    for sel in (beside, inside):
        uu, ww, hh = u[sel], w[sel], h[sel]
        for k in range(len(hh)):
            line = (np.abs(hh - hh[k]) <= 0.35 * hh[k]) & (np.abs(ww - ww[k]) <= 0.6 * hh[k])
            if line.sum() > best and np.ptp(uu[line]) <= 1.2 * L:
                best = int(line.sum())
    return best


PAD = 8


def n_drawn(bar):
    """How many of 5 signs of a bar drawn by software (not an optical edge) it has: a flat background next to it,
    a flat colour, sharp long edges, ends that stop on the background and no halo. Thresholds from hand labelled
    bars and animal contours of the open dataset"""
    return int(bar["ring_std"] < 15) + int(bar["bar_std"] < 6) + int(bar["edge_width"] <= 1.75) \
        + int(bar["end_ext"] < 0.35) + int(bar["halo"] < 0.3)


def n_similar(stats, i):
    """Components of about the same size and shape as component i, within a few of its sizes from it"""
    x, y, w, h, _ = stats[i]
    others = stats[1:]
    similar = (np.abs(others[:, 2] - w) <= 0.25 * w + 2) & (np.abs(others[:, 3] - h) <= 0.25 * h + 2)
    cx, cy = x + w / 2, y + h / 2
    d = np.hypot(others[:, 0] + others[:, 2] / 2 - cx, others[:, 1] + others[:, 3] / 2 - cy)
    return int(np.sum(similar & (d <= 4 * max(w, h)))) - 1


def candidates(img, min_contrast=15):
    """All straight bars of constant thickness of the image with their features, before any decision whether they
    are scale bars; points and sizes in the original image coordinates"""
    scale = WORK_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
    H, W = img.shape[:2]
    side = max(H, W)
    gray, masks = make_masks(img)

    comps = {}
    chars = []
    for name, m in masks.items():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        comps[name] = (labels, stats)
        chars.append(char_like(stats, max_px=int(0.15 * side)))
    chars = np.concatenate(chars)

    bars = []
    for name, (labels, stats) in comps.items():
        for i in range(1, len(stats)):
            x, y, w, h, area = stats[i]
            diag = np.hypot(w, h)
            if area < 30 or diag < 0.03 * side or diag > 0.8 * side:
                continue
            # panel borders and frames: thin and parallel to the image edge they touch
            touches_x, touches_y = x <= 1 or x + w >= W - 1, y <= 1 or y + h >= H - 1
            if (touches_y and h < 0.1 * w) or (touches_x and w < 0.1 * h) or (x <= 1 and x + w >= W - 1) \
                    or (y <= 1 and y + h >= H - 1):
                continue
            if area > 0.5 * w * h and min(w, h) > 0.2 * max(w, h):  # a filled blob, not a thin line
                continue
            # crop with a margin for the ring around the bar, clipped to the image
            x0, y0 = max(0, x - PAD), max(0, y - PAD)
            comp = (labels[y0:min(H, y + h + PAD), x0:min(W, x + w + PAD)] == i).astype(np.uint8)
            bar = analyse_component(comp, gray, (y0, x0))
            if bar is None or bar["contrast"] < min_contrast:
                continue
            bar["drawn"] = n_drawn(bar)
            bar["n_similar"] = n_similar(stats, i)
            bar["mask"] = name
            bar["n_text"] = count_text_near(bar, chars)
            # where it is: scale bars mostly sit near a corner or an edge
            c = bar["centre"]
            bar["edge_dist"] = float(min(c[0], W - c[0], c[1], H - c[1]) / side)
            bar["corner_dist"] = float(min(np.hypot(cx - c[0], cy - c[1]) for cx in (0, W) for cy in (0, H)) / side)
            bar["axis_angle"] = float(np.degrees(np.arccos(min(1.0, max(abs(bar["e1"][0]), abs(bar["e1"][1]))))))
            bar["length_rel"] = bar["length"] / side
            bar["thickness_rel"] = bar["thickness"] / side
            bar["p1"], bar["p2"] = bar["p1"] / scale, bar["p2"] / scale
            bar["length"] /= scale
            bar["thickness"] /= scale
            for k in ("centre", "e1", "e2"):
                del bar[k]
            bars.append(bar)
    return bars


def heuristic_score(bar):
    """The hand set rules: None if rejected, else the score (>= 2.0 a scale bar)"""
    if bar["n_similar"] >= 3:  # one of many equal strokes: ruler ticks, not a scale bar
        return None
    if bar["contrast"] < 40 or bar["thickness_rel"] > 0.05 or bar["bar_std"] > 25 or bar["ring_std"] > 35:
        return None
    if bar["drawn"] < 3:  # an edge of an animal or debris, not a drawn bar
        return None
    # short straight pieces of animal outlines, and textured, slightly bent, low contrast edges; a bar in a
    # framed box also has a busy ring, but it is perfectly straight and black on white
    if bar["length_rel"] < 0.05 or (bar["ring_std"] > 20 and bar["straight"] < 0.96 and bar["contrast"] < 200):
        return None
    return 0.4 * bar["drawn"] + min(bar["n_text"], 6) / 6 + 0.3 * bar["caps"]


def detect_bars(img):
    """Scale bar candidates kept by the hand set rules, sorted from the best; points in the original image
    coordinates"""
    bars = []
    for bar in candidates(img, min_contrast=40):
        score = heuristic_score(bar)
        if score is not None:
            bar["score"] = score
            bars.append(bar)
    return sorted(bars, key=lambda b: -b["score"])


# ---------------------------------------------------------------------------------------------------- classifier

CLASSIFIER_FEATURES = ["length_rel", "thickness_rel", "straight", "caps", "ticks", "contrast", "bar_std", "ring_std",
                       "end_ext", "edge_width", "halo", "flat", "drawn", "n_similar", "n_text", "mask_dark",
                       "mask_light", "mask_red", "mask_yellow", "mask_green", "mask_blue", "mask_magenta"]
# the executable keeps it in models/ next to it (setup.py): the package itself is inside library.zip
CLASSIFIER_PATH = (Path(sys.executable).parent / "models" if getattr(sys, "frozen", False)
                   else Path(__file__).resolve().parent) / "bar_classifier.json"
CLASSIFIER_THRESHOLD = 0.8


class BarClassifier:
    """Gradient boosted trees trained on the synthetic scales (train_classifier.py), evaluated with numpy"""

    def __init__(self, path=CLASSIFIER_PATH):
        m = json.loads(Path(path).read_text())
        self.features, self.rate, self.init = m["features"], m["learning_rate"], m["init"]
        self.trees = [{k: np.array(v) for k, v in t.items()} for t in m["trees"]]

    def predict(self, bars):
        """Probability of being a scale bar of each candidate (dicts with the features)"""
        if not bars:
            return np.zeros(0)
        X = np.array([[float(b[f]) for f in self.features] for b in bars])
        z = np.full(len(X), self.init)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), int)
            while True:
                inner = t["left"][node] != -1
                if not inner.any():
                    break
                go_left = X[rows, t["feature"][node]] <= t["threshold"][node]
                node = np.where(inner, np.where(go_left, t["left"][node], t["right"][node]), node)
            z += self.rate * t["value"][node]
        return 1 / (1 + np.exp(-z))


_CLASSIFIER = None


def classify_bars(img, threshold=CLASSIFIER_THRESHOLD):
    """Scale bars found by the classifier, sorted from the most probable; 'score' is the probability"""
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = BarClassifier()
    bars = candidates(img)
    for b in bars:
        for m in MASK_NAMES:
            b[f"mask_{m}"] = int(b["mask"] == m)
    for b, p in zip(bars, _CLASSIFIER.predict(bars)):
        b["score"] = float(p)
    return sorted((b for b in bars if b["score"] >= threshold), key=lambda b: -b["score"])
