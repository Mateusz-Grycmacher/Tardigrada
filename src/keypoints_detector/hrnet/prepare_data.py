"""COCO keypoint annotations for MMPose from the dataset json and the shared split (splits/{train,val,test}.txt):
one pose category "tardigrade", the class of each object kept in "tardigrade_class" for metrics.py."""
import json
from pathlib import Path

import keypoints_detector.config as cfg

MMPOSE_DIR = Path(cfg.ANNOTATION_FILE_PATH).parent / "mmpose"
KEYPOINT_NAMES = ["axis_0", "axis_1", "axis_2", "axis_3", "axis_4", "width_right", "width_left"]


def prepare_data(annotation_file=cfg.ANNOTATION_FILE_PATH, splits_dir=cfg.SPLITS_DIR, out_dir=MMPOSE_DIR):
    coco = json.loads(Path(annotation_file).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    category = {"id": 1, "name": "tardigrade", "supercategory": "tardigrade", "keypoints": KEYPOINT_NAMES,
                "skeleton": [[1, 2], [2, 3], [3, 4], [4, 5], [6, 7]]}
    paths = {}
    for split in ("train", "val", "test"):
        names = {n for n in (Path(splits_dir) / f"{split}.txt").read_text().splitlines() if n}
        images = [{key: img[key] for key in ("id", "file_name", "width", "height")}
                  for img in coco["images"] if img["file_name"] in names]
        ids = {img["id"] for img in images}
        annotations = []
        for ann in coco["annotations"]:
            if ann["image_id"] not in ids:
                continue
            x, y, w, h = ann["bbox"]
            annotations.append({"id": ann["id"], "image_id": ann["image_id"], "category_id": 1,
                                "tardigrade_class": ann["category_id"], "bbox": [x, y, w, h], "area": w * h,
                                "iscrowd": 0, "keypoints": ann["keypoints"],
                                "num_keypoints": sum(v > 0 for v in ann["keypoints"][2::3])})
        paths[split] = out_dir / f"{split}.json"
        paths[split].write_text(json.dumps({"images": images, "annotations": annotations, "categories": [category]}))
        print(f"{split}: {len(images)} images, {len(annotations)} objects -> {paths[split]}")
    return paths


if __name__ == "__main__":
    prepare_data()
