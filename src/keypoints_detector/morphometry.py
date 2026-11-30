"""Body length, width and biomass from the keypoints, shared by the app (estimate_biomass.py) and the evaluation
(metrics.py), so that both compute exactly the same, consistent with the earlier measurements: the length along a
spline through the body axis keypoints, one width between the two width keypoints (behind the third pair of legs)
and the formulas of Hallas & Yeates."""
import numpy as np
from scipy.interpolate import interp1d

import keypoints_detector.config as cfg

DENSITY = 1.04


def spline_points(points, keypoints_num=cfg.KEYPOINTS, method="quadratic", num_pts_inter=30):
    """Points of a spline ("slinear", "quadratic" or "cubic") through the body axis keypoints, parametrised by the
    distance along them. Raises if it can't be fitted (e.g. two keypoints at the same place)."""
    length_pts = np.asarray(points, dtype=np.float64)[: keypoints_num - 2, :2]
    distance = np.cumsum(np.sqrt(np.sum(np.diff(length_pts, axis=0) ** 2, axis=1)))
    distance = np.insert(distance, 0, 0) / distance[-1]
    interpolator = interp1d(distance, length_pts, kind=method, axis=0)
    return interpolator(np.linspace(0, 1, num_pts_inter))


def biomass(length, width, heter_ech):
    """Biomass [ug] of an object, or of arrays of objects; heter_ech: the object is Heterotardigrada (Echiniscus).
    Lengths and widths in um."""
    ratio = length / width
    return np.where(heter_ech, (1 / 12) * length * np.pi * (length / ratio) ** 2,
                    length * np.pi * (length / (2 * ratio)) ** 2) * DENSITY * 10 ** -6
