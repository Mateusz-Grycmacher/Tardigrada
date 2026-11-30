import json
from pathlib import Path

import pytest

import keypoints_detector.config as cfg
from keypoints_detector.split_dataset import repeat_factors, series_name, split_dataset


@pytest.mark.parametrize("name, series", [("Black_001.jpg", "black"), ("Black_023.jpg", "black"),
                                          ("MOI_21_10_2.jpg", "moi"), ("15_sample_tardigrades.jpg", "15_sample_tardigrades"),
                                          ("Hypsibius_i_paramakrobiotus_022.jpg", "hypsibius_i_paramacrobiotus")])
def test_series_name(name, series):
    assert series_name(name) == series


def test_repeat_factors(tmp_path):
    """The images with the rare class (in 1 of 10 images) are repeated sqrt(0.3 / 0.1) times."""
    images = [{"id": i, "file_name": f"{i}.jpg"} for i in range(10)]
    annotations = [{"image_id": i, "category_id": 1} for i in range(10)] + [{"image_id": 0, "category_id": 2}]
    path = tmp_path / "ann.json"
    path.write_text(json.dumps({"images": images, "annotations": annotations}))
    factors = repeat_factors([f"{i}.jpg" for i in range(10)], path, thresh=0.3)
    assert factors[0] == pytest.approx(3 ** 0.5) and factors[1:] == [1.0] * 9
    assert repeat_factors([f"{i}.jpg" for i in range(10)], path, thresh=0) == [1.0] * 10


@pytest.mark.skipif(not Path(cfg.ANNOTATION_FILE_PATH).is_file(), reason="needs the dataset")
def test_split_of_the_dataset():
    splits = split_dataset()
    sets = {name: set(images) for name, images in splits.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    coco = json.loads(Path(cfg.ANNOTATION_FILE_PATH).read_text())
    assert set().union(*sets.values()) == {img["file_name"] for img in coco["images"]}
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    for split in ("val", "test"):  # all three classes in val and test
        assert {a["category_id"] for a in coco["annotations"] if names[a["image_id"]] in sets[split]} == {1, 2, 3}
