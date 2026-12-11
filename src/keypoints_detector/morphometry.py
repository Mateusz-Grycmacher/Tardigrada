"""Body length, width and biomass from the keypoints, shared by the app (estimate_biomass.py) and the evaluation
(metrics.py), so that both compute exactly the same, consistent with the earlier measurements: the length along a
spline through the body axis keypoints, one width between the two width keypoints (behind the third pair of legs)
and the formulas of Hallas & Yeates."""
from itertools import permutations

import numpy as np
import torch
from scipy.interpolate import interp1d

import keypoints_detector.config as cfg

DENSITY = 1.04
_PERMUTATIONS = {}


def order_axis_points(axis_pts, turn_back_cos=-0.5):
    """The body axis keypoints, put in the order of the shortest path through them (starting at the end nearer to
    the first keypoint) only if the axis turns back sharply between two segments (cos of the angle between them
    below turn_back_cos), which a body does not do. A model that is unsure which end is the head may mix the
    keypoints of both directions (e.g. the first and the last one at the same end); the spline through them then
    zigzags and the length is far too long. Other axes, also of curled specimens, are not changed: in the dataset
    only 2 of 5257 annotated axes turn back like that, so the measurements stay as before."""
    axis_pts = np.asarray(axis_pts, dtype=np.float64)
    segments = np.diff(axis_pts, axis=0)
    norms = np.linalg.norm(segments, axis=1) + 1e-9
    cos = np.einsum("ij,ij->i", segments[:-1], segments[1:]) / (norms[:-1] * norms[1:])
    if len(cos) == 0 or cos.min() >= turn_back_cos:
        return axis_pts
    n = len(axis_pts)
    if n not in _PERMUTATIONS:
        _PERMUTATIONS[n] = np.array(list(permutations(range(n))))
    perms = _PERMUTATIONS[n]
    lengths = np.linalg.norm(np.diff(axis_pts[perms], axis=1), axis=2).sum(axis=1)
    best = perms[int(np.argmin(lengths))]
    if np.linalg.norm(axis_pts[best[-1]] - axis_pts[0]) < np.linalg.norm(axis_pts[best[0]] - axis_pts[0]):
        best = best[::-1]
    return axis_pts[best]


def spline_points(points, keypoints_num=cfg.KEYPOINTS, method="quadratic", num_pts_inter=30):
    """Points of a spline ("slinear", "quadratic" or "cubic") through the body axis keypoints (ordered by
    order_axis_points), parametrised by the distance along them. Raises if it can't be fitted (e.g. two keypoints
    at the same place)."""
    length_pts = order_axis_points(np.asarray(points, dtype=np.float64)[: keypoints_num - 2, :2])
    distance = np.cumsum(np.sqrt(np.sum(np.diff(length_pts, axis=0) ** 2, axis=1)))
    if not distance[-1] > 0:
        raise ValueError("the body axis keypoints are all at one place")
    distance = np.insert(distance, 0, 0) / distance[-1]
    interpolator = interp1d(distance, length_pts, kind=method, axis=0)
    return interpolator(np.linspace(0, 1, num_pts_inter))


def biomass(length, width, heter_ech):
    """Biomass [ug] of an object, or of arrays of objects; heter_ech: the object is Heterotardigrada (Echiniscus).
    Lengths and widths in um."""
    ratio = length / width
    return np.where(heter_ech, (1 / 12) * length * np.pi * (length / ratio) ** 2,
                    length * np.pi * (length / (2 * ratio)) ** 2) * DENSITY * 10 ** -6


def calc_dist(pt1, pt2, tensor=False):
    if tensor:
        return torch.sqrt(torch.sum(torch.square(pt1 - pt2)))

    return np.sqrt(np.sum(np.square(pt1 - pt2)))


def calc_dimensions(length_pts, width_pts, scale_ratio, tensor=False):
    if not tensor:
        width_pts = np.asarray(width_pts, dtype=np.float64)

    right, left = width_pts
    width = calc_dist(left, right, tensor=tensor) * scale_ratio
    len_parts = [calc_dist(length_pts[i], length_pts[i + 1], tensor=tensor) for i in range(len(length_pts) - 1)]

    if tensor:
        length = torch.sum(torch.tensor(len_parts)) * scale_ratio
    else:
        length = np.sum(np.asarray(len_parts)) * scale_ratio

    return length, width
