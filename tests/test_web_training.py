"""The annotated internet photos in the formats of the training (keypoints_detector/open_dataset/training.py)."""
import json
import os

import numpy as np
import pytest

from keypoints_detector.open_dataset import training as web


def tardigrade(image_id, ann_id, label, x=50):
    kpts = [v for k in range(5) for v in (x, 20 + 10 * k, 2)] + [x + 8, 60, 2, x - 8, 60, 2]
    return {"id": ann_id, "image_id": image_id, "category_id": label, "bbox": [x - 10, 20, 20, 60], "keypoints": kpts}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "DATASETS_DIR", tmp_path)
    for name, labels in (("annotate_a", [2, 4]), ("annotate_b", [1, 6])):  # heter_ech, heter_aquatic; eutar_bla, eutar
        folder = tmp_path / name
        (folder / "splits").mkdir(parents=True)
        images = [{"id": i + 1, "file_name": f"p{i}.jpg", "width": 200, "height": 100} for i in range(2)]
        for image in images:
            (folder / image["file_name"]).write_bytes(b"jpg")
        anns = [tardigrade(i + 1, i + 1, label) for i, label in enumerate(labels)]
        (folder / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns}))
        (folder / "splits" / "train.txt").write_text("p0.jpg\np1.jpg\n")
    return ["annotate_a", "annotate_b"]


@pytest.mark.parametrize("split", ["train", "val"])
def test_photos_with_an_excluded_class_are_left_out(folders, split, tmp_path):
    for name in folders:
        (tmp_path / name / "splits" / f"{split}.txt").write_text("p0.jpg\np1.jpg\n")
    names = [name for _, name, _, _ in web.web_photos(split, folders)]
    assert names == ["annotate_a__p0.jpg", "annotate_b__p0.jpg", "annotate_b__p1.jpg"]  # not the heter_aquatic one


def test_yolo_labels_and_links(folders, tmp_path):
    paths = web.yolo_images("train", folders)
    assert all(p.exists() and not os.path.isabs(os.readlink(p)) for p in paths)  # relative: also in Docker
    classes = [int((tmp_path / "web_train/labels" / f"{p.stem}.txt").read_text().split()[0]) for p in paths]
    assert classes == [1, 0, 0]  # heter, eutar, eutar (the 2 classes of the models)


def test_mmpose_ids_are_unique(folders):
    coco = json.loads(web.mmpose_annotations("train", folders).read_text())
    assert len({i["id"] for i in coco["images"]}) == 3 and len({a["id"] for a in coco["annotations"]}) == 3
    assert {i["file_name"] for i in coco["images"]} == {"annotate_a__p0.jpg", "annotate_b__p0.jpg", "annotate_b__p1.jpg"}
    assert np.array(coco["annotations"][0]["keypoints"]).size == 21


def test_metrics_keep_the_annotation_class_of_each_object():
    from keypoints_detector.metrics import evaluate
    kpts = np.array(tardigrade(1, 1, 1)["keypoints"], dtype=float).reshape(1, 7, 3)
    target = {"boxes": np.array([[40.0, 20, 60, 80]]), "labels": np.array([1]), "fine_labels": np.array([3]),
              "keypoints": kpts}
    prediction = {"boxes": target["boxes"], "labels": np.array([1]), "scores": np.array([0.9]),
                  "keypoints": kpts[:, :, :2]}
    results, objects = evaluate([prediction], [target], score_thresh=0.5, return_objects=True)
    assert results["det_recall"] == 1.0 and objects["fine_label"].tolist() == [3]
