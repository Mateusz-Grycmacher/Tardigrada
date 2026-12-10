"""Annotated internet photos -> COCO and a split by observation (open_dataset/to_coco.py)."""
import csv
import json

import cv2
import numpy as np
import pytest

from keypoints_detector.open_dataset.to_coco import convert, split_by_observation


def write_photo(folder, name, objects, size=(100, 200)):
    cv2.imwrite(str(folder / f"{name}.jpg"), np.zeros((*size, 3), np.uint8))
    (folder / f"{name}.json").write_text(json.dumps({"path": "", "scale_value": 0.0, "scale_bbox": [],
                                                     "annotations": objects}))


def tardigrade(label=2, x=50):
    return {"label": label, "bbox": [x - 10, 20, x + 10, 80],
            "keypoints": [[x, 20 + 10 * k] for k in range(5)] + [[x + 8, 60], [x - 8, 60]]}


@pytest.fixture
def folder(tmp_path):
    write_photo(tmp_path, "a", [tardigrade(), tardigrade(4, 120)])
    write_photo(tmp_path, "b", [tardigrade()])
    write_photo(tmp_path, "c", [tardigrade(x=195)])  # a width point outside the frame
    write_photo(tmp_path, "d", [])
    with (tmp_path / "sources.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["photo", "author", "license", "source_page"])
        writer.writeheader()
        writer.writerows([{"photo": "a.jpg", "author": "A", "license": "CC BY 4.0", "source_page": "obs/1"},
                          {"photo": "b.jpg", "author": "A", "license": "CC BY 4.0", "source_page": "obs/1"}])
    return tmp_path


def test_convert(folder):
    coco, skipped = convert(folder)
    assert skipped == {"c.jpg": "keypoint outside the frame", "d.jpg": "no tardigrades"}
    assert [(i["file_name"], i["width"], i["height"], i["author"]) for i in coco["images"]] == \
           [("a.jpg", 200, 100, "A"), ("b.jpg", 200, 100, "A")]
    first = coco["annotations"][0]
    assert first["category_id"] == 2 and first["bbox"] == [40, 20, 20, 60]
    assert first["keypoints"][:3] == [50, 20, 2] and len(first["keypoints"]) == 21
    assert [a["category_id"] for a in coco["annotations"]] == [2, 4, 2]
    assert len({a["id"] for a in coco["annotations"]}) == 3


def test_observation_stays_in_one_split():
    images = [{"id": i, "file_name": f"{i}.jpg", "source_page": f"obs/{i // 2}"} for i in range(40)]
    coco = {"images": images, "annotations": [{"image_id": i} for i in range(40)]}
    splits = split_by_observation(coco)
    assert sorted(sum(splits.values(), [])) == sorted(i["file_name"] for i in images)
    where = {name: split for split, names in splits.items() for name in names}
    assert all(where[f"{2 * k}.jpg"] == where[f"{2 * k + 1}.jpg"] for k in range(20))
    assert len(splits["val"]) == 8 and len(splits["test"]) == 12  # 20 % and 30 % of the objects


def test_sample_one_photo_per_observation_and_few_per_author():
    from keypoints_detector.open_dataset.prepare_annotation import sample
    rows = [{"file": f"images/cc-by/{i}.jpg", "tardigrade_class": "Eutardigrada", "license_group": "cc-by",
             "source_page": f"obs/{i // 2}", "taxon": ["Macrobiotus", "Milnesium"][i % 4 // 2],
             "author": f"author{i % 3}"} for i in range(40)]
    rows.append(dict(rows[0], file="images/cc-by/x.jpg", tardigrade_class="Heterotardigrada", source_page="obs/x"))
    rows.append(dict(rows[0], file="images/pd/y.jpg", license_group="pd-review", source_page="obs/y"))
    chosen = sample(rows, 10, "Eutardigrada", per_author=3)
    assert len(chosen) == 9  # 3 authors, at most 3 photos each
    assert len({r["source_page"] for r in chosen}) == 9 and all(r["source_page"].startswith("obs/") for r in chosen)
    assert {r["taxon"] for r in chosen} == {"Macrobiotus", "Milnesium"}
    assert "obs/x" not in {r["source_page"] for r in chosen} and "obs/y" not in {r["source_page"] for r in chosen}


def test_zoomed_out_photo_maps_back():
    from keypoints_detector.open_dataset.prepare_annotation import zoomed_out
    image = np.zeros((100, 200, 3), np.uint8)
    image[40:60, 80:120] = 255
    canvas, offset = zoomed_out(image, 4)
    assert canvas.shape == image.shape and offset.tolist() == [75, 37]
    ys, xs = np.nonzero(canvas[..., 0] > 127)
    scale = 200 / 50
    assert (xs.min() - offset[0]) * scale == pytest.approx(80, abs=4)
    assert (ys.max() + 1 - offset[1]) * scale == pytest.approx(60, abs=4)
