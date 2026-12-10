"""Zoom augmentation of the training photos (src/keypoints_detector/zoom.py)."""
import numpy as np
import pytest

from keypoints_detector.zoom import zoom, zoom_window


def tardigrade(x, y, w=40, h=12):
    """Box xyxy and 7 keypoints (x, y, visibility) of a straight tardigrade."""
    kpts = [(x + w * k / 4, y + h / 2, 2) for k in range(5)] + [(x + w * 0.7, y, 2), (x + w * 0.7, y + h, 2)]
    return [x, y, x + w, y + h], kpts


def test_window_has_the_aspect_of_the_photo_and_holds_the_tardigrade():
    box, _ = tardigrade(300, 200)
    for seed in range(20):
        x0, y0, x1, y1 = zoom_window([box], 800, 600, np.random.default_rng(seed), (1.5, 4.0))
        assert (x1 - x0) / (y1 - y0) == pytest.approx(800 / 600)
        assert 800 / 4 - 1e-6 <= x1 - x0 <= 800 / 1.5 + 1e-6
        assert 0 <= x0 and x1 <= 800 and 0 <= y0 and y1 <= 600


def test_large_tardigrade_limits_the_factor():
    box, _ = tardigrade(100, 100, w=500, h=100)
    x0, y0, x1, y1 = zoom_window([box], 800, 600, np.random.default_rng(0), (3.0, 4.0))
    assert x1 - x0 >= 500 / 0.8 - 1e-6  # still fits in 80 % of the window
    assert zoom_window([tardigrade(0, 0, w=790, h=100)[0]], 800, 600, np.random.default_rng(0)) is None
    assert zoom_window(np.zeros((0, 4)), 800, 600, np.random.default_rng(0)) is None


def test_labels_follow_the_image():
    image = np.zeros((600, 800, 3), np.uint8)
    box, kpts = tardigrade(300, 200)
    image[200:212, 300:340] = 255
    zoomed, boxes, keypoints, keep = zoom(image, [box], [kpts], (200, 150, 600, 450))  # 2x
    assert keep.tolist() == [True] and zoomed.shape == image.shape
    assert boxes[0] == pytest.approx([200, 100, 280, 124])
    assert keypoints[0, 0, :2] == pytest.approx([200, 112]) and (keypoints[0, :, 2] == 2).all()
    ys, xs = np.nonzero(zoomed[..., 0] > 127)
    assert xs.min() == pytest.approx(200, abs=2) and xs.max() == pytest.approx(279, abs=2)


def test_cut_tardigrades():
    image = np.zeros((600, 800, 3), np.uint8)
    window = (200, 150, 600, 450)
    slightly_cut, kpts_a = tardigrade(195, 300, w=100)  # 5 % of the box outside: kept, its first keypoint invisible
    mostly_cut, kpts_b = tardigrade(560, 300, w=100)  # 60 % outside: no label
    _, boxes, keypoints, keep = zoom(image, [slightly_cut, mostly_cut], [kpts_a, kpts_b], window)
    assert keep.tolist() == [True, False]
    assert boxes[0][0] == 0 and keypoints[0, 0, 2] == 0 and (keypoints[0, 1:, 2] == 2).all()


def test_yolo_label_is_zoomed():
    pytest.importorskip("ultralytics")
    from ultralytics.utils.instance import Instances
    from keypoints_detector.yolo.train import zoomed_label
    box, kpts = tardigrade(300, 200)
    w, h = 800, 600
    instances = Instances(np.array([[(box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h, 40 / w, 12 / h]],
                                   dtype=np.float32), np.zeros((0, 1000, 2), np.float32),
                          (np.array([kpts], np.float32) / [w, h, 1]).astype(np.float32),
                          bbox_format="xywh", normalized=True)
    label = {"img": np.zeros((h, w, 3), np.uint8), "instances": instances, "cls": np.array([[0.0]])}
    out = zoomed_label(label, np.random.default_rng(0), prob=1.0)
    inst = out["instances"]
    assert inst.normalized and len(inst) == 1 and out["cls"].shape == (1, 1)
    inst.convert_bbox("xyxy")
    inst.denormalize(w, h)
    bw = inst.bboxes[0, 2] - inst.bboxes[0, 0]
    assert 40 * 1.5 - 1 <= bw <= 40 * 4 + 1  # enlarged 1.5-4x
    assert inst.keypoints[0, 4, 0] - inst.keypoints[0, 0, 0] == pytest.approx(bw, rel=1e-3)
    unchanged = zoomed_label({"img": label["img"], "instances": Instances(np.zeros((0, 4), np.float32),
                              np.zeros((0, 1000, 2), np.float32), np.zeros((0, 7, 3), np.float32), normalized=True),
                              "cls": np.zeros((0, 1))}, np.random.default_rng(0), prob=1.0)
    assert len(unchanged["instances"]) == 0
