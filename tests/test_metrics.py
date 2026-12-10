import numpy as np
import pytest

from keypoints_detector.metrics import (REVERSED, axis_order, axis_position, box_ap, box_size, evaluate, match,
                                        max_iou, report)
from keypoints_detector.morphometry import spline_points
from synthetic_tardigrades import prediction, target, tardigrade


@pytest.fixture
def photo():
    """Three tardigrades: large, medium, small (sqrt of the box area ~211, ~100, ~50 px)."""
    return target([tardigrade(300, 300, 300, 120), tardigrade(700, 300, 90, 25, 0.5), tardigrade(500, 700, 40, 12, 1.0)],
                  labels=[1, 1, 2])  # eutar, eutar, heter


def test_perfect_predictions(photo):
    r = evaluate([prediction(photo)], [photo], score_thresh=0.5)
    assert r["det_ap50"] == pytest.approx(1) and r["det_recall"] == 1 and r["det_precision"] == 1
    assert r["cls_accuracy"] == 1 and r["kpt_err_px"] == pytest.approx(0)
    assert r["length_mdape"] == pytest.approx(0) and r["mass_mdape"] == pytest.approx(0) and r["count_mae"] == 0
    assert r["axis_reversed_rate"] == 0 and r["axis_mixed_rate"] == 0
    assert r["n_objects_large"] == 1 and r["n_objects_small"] == 1
    assert "detection AP (no classes)" in report(r)


def test_missed_object_and_score_threshold(photo):
    p = prediction(photo, scores=[0.9, 0.9, 0.1])  # the small one below the threshold of the app
    r = evaluate([p], [photo], score_thresh=0.5)
    assert r["det_tp"] == 2 and r["det_fn"] == 1 and r["det_recall"] == pytest.approx(2 / 3)
    assert r["count_mae"] == 1 and r["count_bias"] == -1
    assert r["det_recall_small"] == 0 and r["det_recall_large"] == 1
    assert r["det_ap50"] == pytest.approx(1)  # AP uses all scores


def test_wrong_class(photo):
    p = prediction(photo)
    p["labels"][0] = 2
    r = evaluate([p], [photo], score_thresh=0.5)
    assert r["cls_accuracy"] == pytest.approx(2 / 3) and r["cls_confusion"][0][1] == 1


def test_reversed_axis_is_harmless(photo):
    p = prediction(photo)
    p["keypoints"] = p["keypoints"][:, REVERSED]
    r = evaluate([p], [photo], score_thresh=0.5)
    assert r["axis_reversed_rate"] == 1 and r["kpt_err_px"] > 10
    assert r["kpt_err_norm_unordered"] == pytest.approx(0, abs=1e-9)
    assert r["length_mdape"] == pytest.approx(0, abs=1e-9) and r["mass_mdape"] == pytest.approx(0, abs=1e-9)


def test_width_points_shifted_along_the_axis(photo):
    p = prediction(photo)
    p["keypoints"][:, 5:, 0] += 10  # the first tardigrade lies along x: 10 px of 300 along its axis
    r = evaluate([p], [photo], score_thresh=0.5)
    assert r["width_position_err_large"] == pytest.approx(10 / 300, rel=1e-3)
    assert r["width_mdape_large"] == pytest.approx(0, abs=1e-9)


def test_match_prefers_higher_scores():
    t = target([tardigrade(100, 100)])
    p = {"boxes": np.repeat(t["boxes"], 2, axis=0), "scores": np.array([0.2, 0.9])}
    pred_idx, target_idx = match(p, t)
    assert list(pred_idx) == [1] and list(target_idx) == [0]


def test_box_size_and_crowding():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], dtype=float)
    assert box_size(boxes) == pytest.approx([10, 10, 10])
    assert max_iou(boxes, boxes, same_set=True) == pytest.approx([1 / 3, 1 / 3, 0])


def test_box_ap_perfect(photo):
    ap, ap50, per_class, per_size, ap50_per_size = box_ap([prediction(photo)], [photo])
    assert ap == pytest.approx(1) and ap50 == pytest.approx(1)


def test_axis_position_and_order():
    _, kpts = tardigrade(0, 0, 100, 20)
    spline = spline_points(kpts)
    position, tangent = axis_position(spline, np.array([0.0, 5.0]))
    assert position == pytest.approx(0.5, abs=0.01) and abs(tangent[0]) == pytest.approx(1)
    assert axis_order(spline, kpts) == 0 and axis_order(spline, kpts[REVERSED]) == 1
    assert axis_order(spline, kpts[[4, 1, 2, 3, 0, 5, 6]]) == 2
