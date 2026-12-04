"""The synthetic scenes (compose.py) in the formats of the training: YOLO labels and MMPose annotations. Only for the
train split; val and test stay real photos."""
import json
from pathlib import Path

import numpy as np

from synthetic.compose import OUT_DIR


def load_scenes(n, dataset=OUT_DIR):
    """The first n scenes of the set (any subset has the class balance of the whole) and the annotations of each."""
    coco = json.loads((Path(dataset) / "annotations.json").read_text())
    if n > len(coco["images"]):
        raise ValueError(f"{n} scenes asked for, {dataset} has {len(coco['images'])} (python -m synthetic.compose -n {n})")
    scenes = coco["images"][:n]
    annotations = {image["id"]: [] for image in scenes}
    for ann in coco["annotations"]:
        if ann["image_id"] in annotations:
            annotations[ann["image_id"]].append(ann)
    return scenes, annotations


def yolo_images(n, dataset=OUT_DIR):
    """Writes labels/<scene>.txt next to images/ (where Ultralytics looks for them); returns the image paths."""
    scenes, annotations = load_scenes(n, dataset)
    labels_dir = Path(dataset) / "labels"
    labels_dir.mkdir(exist_ok=True)
    paths = []
    for image in scenes:
        size = np.array([image["width"], image["height"]])
        lines = []
        for ann in annotations[image["id"]]:
            x, y, w, h = ann["bbox"]
            kpts = np.array(ann["keypoints"], dtype=np.float64).reshape(-1, 3) / [*size, 1]
            values = [(x + w / 2) / size[0], (y + h / 2) / size[1], w / size[0], h / size[1], *kpts.ravel()]
            lines.append(f"{ann['category_id'] - 1} " + " ".join(f"{v:.6g}" for v in values))
        (labels_dir / f"{Path(image['file_name']).stem}.txt").write_text("\n".join(lines) + "\n")
        paths.append(Path(dataset) / "images" / image["file_name"])
    return paths


def mmpose_annotations(n, dataset=OUT_DIR):
    """Writes mmpose/train.json of the first n scenes; returns its path."""
    from keypoints_detector.hrnet.prepare_data import CATEGORY, pose_annotation
    scenes, annotations = load_scenes(n, dataset)
    path = Path(dataset) / "mmpose" / "train.json"
    path.parent.mkdir(exist_ok=True)
    images = [{key: image[key] for key in ("id", "file_name", "width", "height")} for image in scenes]
    poses = [pose_annotation(ann) for image in scenes for ann in annotations[image["id"]]]
    path.write_text(json.dumps({"images": images, "annotations": poses, "categories": [CATEGORY]}))
    print(f"synthetic: {len(images)} scenes, {len(poses)} objects -> {path}")
    return path
