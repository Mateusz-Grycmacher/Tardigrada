"""Synthetic tardigrades with known geometry for the tests."""
import numpy as np


def tardigrade(cx, cy, length=200.0, width=50.0, angle=0.0):
    """7 keypoints (5 along the axis, 2 width points at 60 % of the length) and a box around them."""
    d = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-d[1], d[0]])
    centre = np.array([cx, cy], dtype=float)
    axis = [centre + d * (t - 0.5) * length for t in np.linspace(0, 1, 5)]
    mid = centre + d * 0.1 * length
    kpts = np.array(axis + [mid + n * width / 2, mid - n * width / 2])
    box = np.r_[kpts.min(axis=0) - 10, kpts.max(axis=0) + 10]
    return box, kpts


def target(objects, labels=None):
    """Ground truth dict (as metrics.evaluate expects) of [(box, kpts), ...]."""
    boxes = np.array([b for b, _ in objects], dtype=float).reshape(-1, 4)
    kpts = np.array([np.c_[k, np.full(len(k), 2.0)] for _, k in objects], dtype=float).reshape(-1, 7, 3)
    labels = np.array(labels if labels is not None else [1] * len(objects), dtype=int)
    return {"boxes": boxes, "labels": labels, "keypoints": kpts}


def prediction(t, scores=None):
    """A prediction equal to the ground truth."""
    p = {key: val.copy() for key, val in t.items()}
    p["keypoints"] = p["keypoints"][:, :, :2]
    p["scores"] = np.ones(len(p["boxes"])) if scores is None else np.asarray(scores, dtype=float)
    return p
