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
    keypoints, scores, _ = decode_heatmaps(heatmaps, separate_pairs=False)
    assert keypoints[0] == pytest.approx([20.3, 30.7], abs=0.15) and scores[0] > 0.8


def test_axis_pair_on_the_same_end_is_separated():
    """Keypoints 1 and 5 unsure of the head: both have a peak at both ends, the stronger one at the same end."""
    heatmaps = np.zeros((7, 64, 64), dtype=np.float32)
    heatmaps[0] = gaussian((64, 64), 10, 32) + 0.8 * gaussian((64, 64), 54, 32)
    heatmaps[4] = gaussian((64, 64), 10, 32) * 0.9 + 0.85 * gaussian((64, 64), 54, 32)
    for k in (1, 2, 3, 5, 6):
        heatmaps[k] = gaussian((64, 64), 20 + 5 * k, 32)
    same, _, _ = decode_heatmaps(heatmaps.copy(), separate_pairs=False)
    separated, _, _ = decode_heatmaps(heatmaps.copy(), separate_pairs=True)
    assert np.linalg.norm(same[0] - same[4]) < 1
    assert separated[0] == pytest.approx([10, 32], abs=0.5) and separated[4] == pytest.approx([54, 32], abs=0.5)


def test_keypoints_back_to_the_image():
    """Heatmaps made for known image keypoints give the same keypoints back."""
    center, scale, input_size, hm = np.array([500.0, 300.0]), np.array([200.0, 200.0]), 256, 64
    truth = np.array([[450.0, 280.0], [470.3, 290.1], [500.0, 300.0], [530.7, 310.2], [550.0, 320.0],
                      [510.0, 285.0], [512.0, 318.0]])
    in_heatmap = (truth - (center - scale / 2)) / scale * (hm - 1)
    heatmaps = np.stack([gaussian((hm, hm), x, y) for x, y in in_heatmap])[None]
    keypoints, _, _ = keypoints_to_image(heatmaps, center[None], scale[None])
    assert keypoints[0] == pytest.approx(truth, abs=0.5)


def test_flip_back_twice_is_identity():
    heatmaps = np.random.default_rng(0).random((2, 7, 8, 8)).astype(np.float32)
    assert np.array_equal(flip_back(flip_back(heatmaps)), heatmaps)


def skeleton_heatmaps(points, size=64, sigma=1.5, strength=None):
    """Heatmaps (7, size, size) with one Gaussian peak per keypoint, at points (7, 2)."""
    yy, xx = np.mgrid[:size, :size]
    maps = np.zeros((7, size, size), dtype=np.float32)
    for k, (x, y) in enumerate(points):
        maps[k] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return maps


# point 6 on the side of the annotations (topdown.PRIOR["side_6"]): above the axis that runs to the right
SKELETON = np.array([[10, 32], [20, 32], [30, 32], [40, 32], [56, 32], [42, 26], [42, 38]], dtype=np.float32)


def test_structured_decoding_keeps_a_good_skeleton():
    from keypoints_detector.hrnet.topdown import geometry_cost
    assert geometry_cost(SKELETON) < 21
    keypoints, _, suspect = decode_heatmaps(skeleton_heatmaps(SKELETON), structured=True)
    assert np.abs(keypoints - SKELETON).max() < 1 and not suspect


def test_structured_decoding_takes_the_weaker_peak_that_fits_the_skeleton():
    maps = skeleton_heatmaps(SKELETON)
    wrong = skeleton_heatmaps(np.array([[56, 32]] * 7, dtype=np.float32))[1]  # point 2 also at the tail, stronger
    maps[1] = np.maximum(0.6 * maps[1], wrong)
    plain, _, _ = decode_heatmaps(maps.copy(), separate_pairs=False)
    structured, _, _ = decode_heatmaps(maps.copy(), structured=True)
    assert np.abs(plain[1] - [56, 32]).max() < 1 and np.abs(structured[1] - SKELETON[1]).max() < 1


def test_structured_decoding_puts_the_width_points_on_their_sides():
    maps = skeleton_heatmaps(SKELETON)
    maps[[5, 6]] = maps[[6, 5]]  # both width points on the wrong side
    structured, _, _ = decode_heatmaps(maps, structured=True)
    assert np.abs(structured[5:] - SKELETON[5:]).max() < 1


def test_structured_decoding_stays_in_the_box():
    maps = skeleton_heatmaps(SKELETON)
    maps[3] = skeleton_heatmaps(np.array([[60, 60]] * 7, dtype=np.float32))[3]  # point 4 only outside the box
    box = np.array([8, 24, 58, 40], dtype=np.float32)
    keypoints, _, _ = decode_heatmaps(maps, structured=True, box=box)
    assert (keypoints >= box[:2] - 2).all() and (keypoints <= box[2:] + 2).all()
