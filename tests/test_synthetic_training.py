"""The synthetic scenes in the formats of the training (src/synthetic/training.py)."""
import json

import numpy as np
import pytest

from synthetic.training import load_scenes, mmpose_annotations, yolo_images


@pytest.fixture
def dataset(tmp_path):
    images = [dict(id=i, file_name=f"synthetic_{i:05d}.jpg", width=200, height=100, background="synthetic")
              for i in (1, 2, 3)]
    keypoints = [v for k in range(7) for v in (20 + 10 * k, 40, 2)]
    annotations = [dict(id=i, image_id=i, category_id=i, bbox=[20, 30, 60, 20], keypoints=keypoints) for i in (1, 2, 3)]
    (tmp_path / "annotations.json").write_text(json.dumps(dict(images=images, annotations=annotations, categories=[])))
    return tmp_path


def test_yolo_labels(dataset):
    paths = yolo_images(2, dataset)
    assert [p.name for p in paths] == ["synthetic_00001.jpg", "synthetic_00002.jpg"]
    values = np.array((dataset / "labels" / "synthetic_00002.txt").read_text().split(), dtype=float)
    assert values[0] == 1  # category 2 (heter_ech) -> heter
    assert (dataset / "labels" / "synthetic_00001.txt").read_text().startswith("0 ")  # eutar_bla -> eutar
    assert values[1:5] == pytest.approx([50 / 200, 40 / 100, 60 / 200, 20 / 100])
    assert values[5:].reshape(7, 3)[:, :2] * [200, 100] == pytest.approx(np.array([[20 + 10 * k, 40] for k in range(7)]))
    assert (values[7::3] == 2).all()


def test_mmpose_annotations(dataset):
    coco = json.loads(mmpose_annotations(2, dataset).read_text())
    assert len(coco["images"]) == len(coco["annotations"]) == 2
    assert [a["tardigrade_class"] for a in coco["annotations"]] == [1, 2]
    assert all(a["category_id"] == 1 and a["num_keypoints"] == 7 for a in coco["annotations"])


def test_too_many_scenes(dataset):
    with pytest.raises(ValueError):
        load_scenes(4, dataset)
