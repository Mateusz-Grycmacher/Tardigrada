"""The annotation classes and the 2 classes the models learn (eutar / heter)."""
import json

import numpy as np
import pytest

import keypoints_detector.config as cfg
from keypoints_detector.split_dataset import excluded_images, repeat_factors
from keypoints_detector.yolo.labels import NAMES, write_labels


def test_training_class_is_the_prefix():
    assert [cfg.training_class(name) for name in cfg.ANNOTATION_CLASSES] == \
           ["__background__", "eutar", "heter", "eutar", "heter", "heter", "eutar", "heter"]
    assert NAMES == {0: "eutar", 1: "heter"}


def test_annotation_classes_keep_their_numbers():
    # the json files of the app and the COCO files store these numbers
    assert cfg.ANNOTATION_CLASSES[:6] == ["__background__", "eutar_bla", "heter_ech", "eutar_tra", "heter_aquatic",
                                          "heter_other"]
    assert set(cfg.INSTANCE_CATEGORY_NAMES) <= set(cfg.ANNOTATION_CLASSES)


def test_labels_of_old_and_new_models():
    # the 3-class weights of 1.0.0 keep their finer classes in the app, the new ones give eutar / heter
    old = ['__background__', 'eutar_bla', 'heter_ech', 'eutar_tra']
    assert cfg.to_annotation_labels([1, 2, 3], old).tolist() == [1, 2, 3]
    assert [cfg.ANNOTATION_CLASSES[i] for i in cfg.to_annotation_labels([1, 2], cfg.INSTANCE_CATEGORY_NAMES)] == \
           ["eutar", "heter"]
    # both evaluated as eutar / heter
    assert cfg.to_training_labels([1, 2, 3], old).tolist() == [1, 2, 1]
    assert cfg.to_training_labels([1, 2, 3, 4, 5, 6, 7]).tolist() == [1, 2, 1, 2, 2, 1, 2]


def test_is_heterotardigrada():
    assert [cfg.is_heterotardigrada(name) for name in cfg.ANNOTATION_CLASSES[1:]] == \
           [False, True, False, True, True, False, True]


@pytest.fixture
def coco_file(tmp_path):
    images = [dict(id=i, file_name=f"photo_{i}.jpg", width=200, height=100) for i in (1, 2, 3, 4)]
    keypoints = [v for k in range(7) for v in (20 + 10 * k, 40, 2)]
    # photo 1: eutar_bla and eutar_tra, 2: heter_ech, 3: heter_other (left out of the training), 4: nothing
    classes = {1: [1, 3], 2: [2], 3: [5], 4: []}
    annotations = [dict(id=10 * i + j, image_id=i, category_id=c, bbox=[20, 30, 60, 20], keypoints=keypoints)
                   for i, cs in classes.items() for j, c in enumerate(cs)]
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(dict(images=images, annotations=annotations, categories=[])))
    return path


def test_yolo_labels_have_two_classes(coco_file, tmp_path):
    labels = write_labels(coco_file, tmp_path / "labels")
    first = lambda name: [int(line.split()[0]) for line in (labels / name).read_text().splitlines()]
    assert first("photo_1.txt") == [0, 0] and first("photo_2.txt") == [1] and first("photo_4.txt") == []
    values = np.array((labels / "photo_2.txt").read_text().split(), dtype=float)
    assert values[1:5] == pytest.approx([50 / 200, 40 / 100, 60 / 200, 20 / 100])


def test_excluded_images(coco_file):
    assert excluded_images(coco_file) == {"photo_3.jpg"}


def test_repeat_factors_by_training_class(coco_file):
    # eutar in 1 of 3 photos, heter in 2 of 3: the finer classes do not make a photo rarer
    factors = repeat_factors(["photo_1.jpg", "photo_2.jpg", "photo_3.jpg"], coco_file, thresh=1.0)
    assert factors == pytest.approx([3 ** 0.5, 1.5 ** 0.5, 1.5 ** 0.5])
