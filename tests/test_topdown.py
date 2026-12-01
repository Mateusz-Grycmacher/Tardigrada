import numpy as np
import pytest

from keypoints_detector.hrnet.topdown import (box_center_scale, decode_heatmaps, flip_back, keypoints_to_image,
                                              udp_warp_matrix)


def gaussian(shape, x, y, sigma=2.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def test_box_center_scale_keeps_the_aspect_ratio():
    center, scale = box_center_scale([0, 0, 100, 50], padding=1.25, input_size=(256, 256))
    assert center == pytest.approx([50, 25]) and scale == pytest.approx([125, 125])


def test_udp_warp_maps_the_crop_corners():
    center, scale = np.array([50.0, 25.0]), np.array([125.0, 125.0])
    warp = udp_warp_matrix(center, scale, (256, 256))
    corners = np.array([center - scale / 2, center + scale / 2])
    mapped = corners @ warp[:, :2].T + warp[:, 2]
    assert mapped[0] == pytest.approx([0, 0], abs=1e-4) and mapped[1] == pytest.approx([255, 255], abs=1e-3)


def test_decode_sub_pixel():
    heatmaps = np.stack([gaussian((64, 64), 20.3, 30.7)] * 7)
    keypoints, scores = decode_heatmaps(heatmaps, separate_pairs=False)
    assert keypoints[0] == pytest.approx([20.3, 30.7], abs=0.15) and scores[0] > 0.8


def test_axis_pair_on_the_same_end_is_separated():
    """Keypoints 1 and 5 unsure of the head: both have a peak at both ends, the stronger one at the same end."""
    heatmaps = np.zeros((7, 64, 64), dtype=np.float32)
    heatmaps[0] = gaussian((64, 64), 10, 32) + 0.8 * gaussian((64, 64), 54, 32)
    heatmaps[4] = gaussian((64, 64), 10, 32) * 0.9 + 0.85 * gaussian((64, 64), 54, 32)
    for k in (1, 2, 3, 5, 6):
        heatmaps[k] = gaussian((64, 64), 20 + 5 * k, 32)
    same, _ = decode_heatmaps(heatmaps.copy(), separate_pairs=False)
    separated, _ = decode_heatmaps(heatmaps.copy(), separate_pairs=True)
    assert np.linalg.norm(same[0] - same[4]) < 1
    assert separated[0] == pytest.approx([10, 32], abs=0.5) and separated[4] == pytest.approx([54, 32], abs=0.5)


def test_keypoints_back_to_the_image():
    """Heatmaps made for known image keypoints give the same keypoints back."""
    center, scale, input_size, hm = np.array([500.0, 300.0]), np.array([200.0, 200.0]), 256, 64
    truth = np.array([[450.0, 280.0], [470.3, 290.1], [500.0, 300.0], [530.7, 310.2], [550.0, 320.0],
                      [510.0, 285.0], [512.0, 318.0]])
    in_heatmap = (truth - (center - scale / 2)) / scale * (hm - 1)
    heatmaps = np.stack([gaussian((hm, hm), x, y) for x, y in in_heatmap])[None]
    keypoints, _ = keypoints_to_image(heatmaps, center[None], scale[None])
    assert keypoints[0] == pytest.approx(truth, abs=0.5)


def test_flip_back_twice_is_identity():
    heatmaps = np.random.default_rng(0).random((2, 7, 8, 8)).astype(np.float32)
    assert np.array_equal(flip_back(flip_back(heatmaps)), heatmaps)
