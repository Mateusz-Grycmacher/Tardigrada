"""YOLO pose labels from COCO annotations, with the classes the models learn (cfg.training_class: eutar / heter):
one line per object, "<class> <x_center> <y_center> <width> <height> <x y visibility> * 7", normalised to the image."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import keypoints_detector.config as cfg

# YOLO has no background class: class 0 is cfg.INSTANCE_CATEGORY_NAMES[1]
NAMES = dict(enumerate(cfg.INSTANCE_CATEGORY_NAMES[1:]))


def label_line(ann, width, height):
    x, y, w, h = ann["bbox"]
    kpts = np.array(ann["keypoints"], dtype=np.float64).reshape(-1, 3) / [width, height, 1]
    values = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height, *kpts.ravel()]
    cls = int(cfg.to_training_labels(ann["category_id"])) - 1
    return f"{cls} " + " ".join(f"{v:.6g}" for v in values)


def write_labels(annotation_file, labels_dir):
    """labels_dir/<image stem>.txt for every image of a COCO json (an empty file for a photo without objects)."""
    coco = json.loads(Path(annotation_file).read_text())
    per_image = defaultdict(list)
    for ann in coco["annotations"]:
        per_image[ann["image_id"]].append(ann)
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image in coco["images"]:
        lines = [label_line(ann, image["width"], image["height"]) for ann in per_image[image["id"]]]
        (labels_dir / f"{Path(image['file_name']).stem}.txt").write_text("".join(f"{line}\n" for line in lines))
    return labels_dir
