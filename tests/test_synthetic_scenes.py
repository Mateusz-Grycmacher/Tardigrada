"""Labels of the synthetic scenes (src/synthetic): re-posing, box, outline, lens distortion, edge of the frame."""
from collections import Counter

import cv2
import numpy as np
import pytest

from keypoints_detector.metrics import body_measurements
from synthetic import compose, morphology
from synthetic.optics import circular_field, clip_box, keypoints_inside, radial_distortion
from synthetic.repose import repose

LENGTH, WIDTH = 160, 40


@pytest.fixture
def skin():
    """A horizontal capsule (RGBA) with its 7 keypoints."""
    image = np.zeros((120, 240, 4), np.uint8)
    cv2.line(image, (40 + WIDTH // 2, 60), (40 + LENGTH - WIDTH // 2, 60), (60, 90, 140, 255), WIDTH)
    kpts = [(40 + u * LENGTH, 60) for u in (0, 0.2, 0.42, 0.65, 1)] + [(150, 60 - WIDTH / 2), (150, 60 + WIDTH / 2)]
    return image, np.array(kpts, dtype=np.float64)


def bent(degrees, rng):
    spec = morphology.sample_specimen("eutar_black", "bent", rng, view="dorsal")
    spec.bend = np.radians(degrees)
    return spec


@pytest.mark.parametrize("degrees", [0, 60, -120])
@pytest.mark.parametrize("flip", [False, True])
def test_repose_keeps_the_length_and_the_width(skin, degrees, flip):
    image, kpts = skin
    piece, new_kpts, quality = repose(image, kpts, bent(degrees, np.random.default_rng(0)), flip=flip, rotation=1.0)
    length, width, _ = body_measurements(new_kpts[None], np.zeros((1, 4)))
    assert length[0] == pytest.approx(LENGTH, rel=0.02) and width[0] == pytest.approx(WIDTH, rel=1e-6)
    assert quality["area_ratio"] == pytest.approx(1, abs=0.1)
    for x, y in new_kpts[1:4]:  # the inner axis keypoints are on the animal
        assert piece[int(round(y)), int(round(x)), 3] > 127


def visible_width(alpha, kpts):
    direction = kpts[5] - kpts[6]
    t = np.linspace(-1, 1, 2001)[:, None]
    points = ((kpts[5] + kpts[6]) / 2 + t * direction).astype(np.float32)
    values = cv2.remap(alpha.astype(np.float32), points[None, :, 0], points[None, :, 1], cv2.INTER_LINEAR)
    return (values > 127.5).mean() * 2 * np.linalg.norm(direction)


@pytest.mark.parametrize("scale", [1.0, 0.4])
@pytest.mark.parametrize("background", [10, 128, 245])
def test_pasting_does_not_move_the_outline(skin, scale, background):
    image, kpts = skin
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    piece, new_kpts, _ = repose(image, kpts * scale, bent(30, np.random.default_rng(0)))
    scene = np.full((*piece.shape[:2], 3), background, np.uint8)
    pasted = compose.match_to_place(piece, scene, 0, 0, np.random.default_rng(0))
    assert visible_width(pasted[..., 3], new_kpts) == pytest.approx(visible_width(piece[..., 3], new_kpts), abs=0.6)


def test_box_is_the_mask_with_the_margin_of_the_annotation(skin):
    image, kpts = skin
    margin = 3
    meta = dict(keypoints=kpts.tolist(), size=np.sqrt(LENGTH * WIDTH), box_margin=[margin] * 4)
    stats = dict(size=[meta["size"]], bend=[0.3], s=[False])
    piece, _, box = compose.make_specimen(meta, image, stats, np.random.default_rng(0))
    ys, xs = np.nonzero(piece[..., 3] > 127)
    assert box == pytest.approx([xs.min() - margin, ys.min() - margin, xs.max() + 1 + margin, ys.max() + 1 + margin])


@pytest.mark.parametrize("k1, k2", [(-0.06, -0.005), (-0.06, 0.01), (0.06, -0.005), (0.06, 0.01), (0, 0)])
def test_distortion_moves_the_image_and_the_points_together(k1, k2):
    points = np.array([[100, 80], [320, 240], [520, 400], [150, 380], [40, 30], [600, 450]], dtype=np.float64)
    image = np.zeros((480, 640, 3), np.float32)
    for x, y in points.astype(int):
        image[y, x] = 1
    out, mapping = radial_distortion(cv2.GaussianBlur(image, (0, 0), 2), k1, k2)
    for x, y in mapping(points):
        x0, y0 = int(round(x)) - 8, int(round(y)) - 8
        if min(x0, y0) < 0 or x0 + 17 > 640 or y0 + 17 > 480:  # zoomed out of the frame
            continue
        patch = out[y0:y0 + 17, x0:x0 + 17, 0]
        ys, xs = np.mgrid[y0:y0 + 17, x0:x0 + 17]
        assert np.hypot((patch * xs).sum() / patch.sum() - x, (patch * ys).sum() / patch.sum() - y) < 0.2


def label(x, y, w, h, category=1):
    return dict(category_id=category, bbox=[x, y, w, h], keypoints=[x + w / 2, y + h / 2, 2] * 7)


def test_label_is_kept_if_all_keypoints_are_in_the_frame():
    near_edge = label(-5, 10, 50, 50)  # the box reaches out of the frame, the keypoints do not
    assert keypoints_inside(near_edge, 200, 100)
    assert clip_box(near_edge, 200, 100)["bbox"] == [0, 10, 45, 50]
    for x, y in ((-1, 50), (50, -1), (200, 50), (50, 100)):
        cut = label(60, 20, 50, 50)
        cut["keypoints"][:2] = [x, y]  # one keypoint outside is enough
        assert not keypoints_inside(cut, 200, 100)


def test_eyepiece_field_cuts_no_tardigrade():
    labels = [label(x, y, 60, 40) for x in range(20, 600, 120) for y in range(20, 440, 100)]
    image = np.ones((480, 640, 3), np.float32)
    for seed in range(20):
        out, kept = circular_field(image, labels, np.random.default_rng(seed), darkness=0.0)
        if out is image:  # no radius without a cut: no eyepiece
            continue
        for item in labels:
            x, y, w, h = item["bbox"]
            lit = out[y:y + h, x:x + w].min(axis=2) > 0.5
            assert lit.all() if item in kept else not lit.any()


def test_paste_over_the_keypoints_of_another_tardigrade_is_noticed():
    piece = np.zeros((20, 20, 4), np.uint8)
    piece[5:15, 5:15, 3] = 255
    labels = [label(100, 100, 40, 40)]  # keypoints at (120, 120)
    assert compose.covers_keypoint(piece, 110, 110, labels)
    assert not compose.covers_keypoint(piece, 85, 110, labels)


def test_next_class_is_the_one_furthest_below_its_share():
    rng = np.random.default_rng(0)
    targets = {"heter": 0.6, "eutar": 0.4}
    assert compose.next_class(Counter({"eutar": 10, "heter": 0}), targets, rng) == "heter"
    assert compose.next_class(Counter({"eutar": 1, "heter": 10}), targets, rng, allowed={"eutar"}) == "eutar"
    assert compose.next_class(Counter({"eutar": 10, "heter": 0}), targets, rng, allowed={"eutar"}) is None


def test_contrast_tells_an_invisible_tardigrade():
    piece = np.zeros((20, 20, 4), np.uint8)
    piece[5:15, 5:15] = (25, 25, 25, 255)
    dark, light = np.full((40, 40, 3), 20, np.uint8), np.full((40, 40, 3), 230, np.uint8)
    assert compose.contrast(piece, dark, 5, 5) < compose.MIN_CONTRAST < compose.contrast(piece, light, 5, 5)


def test_zoom_moves_the_labels_and_drops_the_cut_ones():
    scene = np.zeros((300, 400, 3), np.uint8)
    inside, outside = label(180, 130, 40, 30), label(0, 0, 30, 20)
    for item in (inside, outside):
        x, y, w, h = item["bbox"]
        scene[int(y + h / 2), int(x + w / 2)] = 255  # a dot where the keypoints are
    zoomed, kept, factor = compose.zoom(scene, [inside, outside], np.random.default_rng(1), min_factor=2.5,
                                        max_factor=2.5)
    assert factor > 1 and len(kept) == 1
    x, y = np.array(kept[0]["keypoints"]).reshape(-1, 3)[0, :2]
    ys, xs = np.nonzero(zoomed[..., 0] > 60)
    assert abs(xs.mean() - x) < factor and abs(ys.mean() - y) < factor
    x0, y0, w, h = kept[0]["bbox"]
    assert w == pytest.approx(40 * factor) and h == pytest.approx(30 * factor)


def test_other_background_has_the_size_of_the_scenes(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), np.full((900, 600, 3), 90, np.uint8))
    image = compose.other_background(tmp_path / "a.jpg", np.random.default_rng(0))
    assert image.shape == (1920, 2560, 3)
    assert compose.other_background(tmp_path / "missing.jpg", np.random.default_rng(0)) is None
