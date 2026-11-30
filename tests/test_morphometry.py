import numpy as np
import pytest

from keypoints_detector.morphometry import biomass, order_axis_points


def test_ordered_axis_unchanged():
    axis = np.array([[0, 0], [10, 1], [20, 0], [30, 1], [40, 0]], dtype=float)
    assert np.array_equal(order_axis_points(axis), axis)
    assert np.array_equal(order_axis_points(axis[::-1]), axis[::-1])  # head and end swapped: same length


def test_curled_axis_unchanged():
    """A tardigrade curled into a U is measured along its body, as before."""
    angles = np.linspace(0, np.pi, 5)
    axis = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 50
    assert np.array_equal(order_axis_points(axis), axis)


def test_zigzag_axis_reordered():
    """Keypoints of both directions mixed (the first and the last one at the same end) are put in order."""
    axis = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]], dtype=float)
    mixed = axis[[4, 1, 2, 3, 0]]  # the ends swapped, the middle not: the spline would zigzag
    ordered = order_axis_points(mixed)
    assert np.linalg.norm(np.diff(ordered, axis=0), axis=1).sum() == pytest.approx(40)


def test_biomass():
    # Eutardigrada: L * pi * (L / 2R)^2 * 1.04e-6, R = L / W -> L * pi * (W / 2)^2 * 1.04e-6
    assert biomass(300.0, 60.0, False) == pytest.approx(300 * np.pi * 30 ** 2 * 1.04e-6)
    assert biomass(300.0, 60.0, True) == pytest.approx(300 * np.pi * 60 ** 2 / 12 * 1.04e-6)
