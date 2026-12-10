"""The internet photos annotated in the app (datasets/annotate_*: <photo>.jpg, <photo>.json of the app and sources.csv
with the author and license of each photo) -> annotations.json in the COCO keypoints format and a split by
observation in <dir>/splits/{train,val,test}.txt.

    python -m keypoints_detector.open_dataset.to_coco                         # datasets/annotate_heter
    python -m keypoints_detector.open_dataset.to_coco annotate_heter annotate_eutar

The photos of one observation (source_page: often several photos of one specimen) stay in one split. The category ids
are those of cfg.ANNOTATION_CLASSES; the photos of the classes left out of the training (cfg.EXCLUDED_FROM_TRAINING)
stay in the file, the training code skips them. Photos with a keypoint outside the frame are skipped (their body
length is not known).
"""
import csv
import json
import random
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg

DATASETS_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets"
SPLIT_RATIOS = {"val": 0.2, "test": 0.3}  # of the objects; the rest is train. The test is the "other microscopes" one
ATTRIBUTION = ("taxon", "author", "license", "license_url", "source_page")


def read_sources(folder):
    path = Path(folder) / "sources.csv"
    return {row["photo"]: row for row in csv.DictReader(path.open())} if path.exists() else {}


def convert(folder):
    """The COCO dict of one folder of annotated photos, and the photos skipped with the reason."""
    folder = Path(folder)
    sources = read_sources(folder)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": name, "supercategory": "tardigrade"}
                           for i, name in enumerate(cfg.ANNOTATION_CLASSES) if i > 0]}
    skipped = {}
    for path in sorted(folder.glob("*.json")):
        image_path = path.with_suffix(".jpg")
        if path.name == "annotations.json" or not image_path.exists():
            continue
        app = json.loads(path.read_text())
        objects = app.get("annotations", [])
        if not objects:
            skipped[image_path.name] = "no tardigrades"
            continue
        height, width = cv2.imread(str(image_path)).shape[:2]
        kpts = [np.asarray(obj["keypoints"], dtype=np.float64).reshape(cfg.KEYPOINTS, 2) for obj in objects]
        if any(((k < 0) | (k >= [width, height])).any() for k in kpts):
            skipped[image_path.name] = "keypoint outside the frame"
            continue
        image_id = len(coco["images"]) + 1
        source = sources.get(image_path.name, {})
        coco["images"].append({"id": image_id, "file_name": image_path.name, "width": width, "height": height,
                               **{key: source.get(key, "") for key in ATTRIBUTION}})
        for obj, k in zip(objects, kpts):
            x1, y1, x2, y2 = obj["bbox"]
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
            keypoints = np.column_stack([k, np.full(cfg.KEYPOINTS, 2)])
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": image_id,
                                        "category_id": int(obj["label"]), "bbox": [x1, y1, x2 - x1, y2 - y1],
                                        "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                                        "keypoints": [round(float(v), 2) for v in keypoints.ravel()],
                                        "num_keypoints": cfg.KEYPOINTS})
    return coco, skipped


def observation(image):
    return image.get("source_page") or image["file_name"]


def split_by_observation(coco, ratios=SPLIT_RATIOS, seed=0):
    """{split: [file names]}: whole observations, val and test filled up to their share of the objects."""
    objects = Counter(ann["image_id"] for ann in coco["annotations"])
    groups = defaultdict(list)
    for image in coco["images"]:
        groups[observation(image)].append(image)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    total = sum(objects.values())
    count = {name: 0 for name in ("train", *ratios)}
    splits = {name: [] for name in count}
    for key in order:
        n = sum(objects[image["id"]] for image in groups[key])
        # the split furthest below its share takes the observation (train has the rest)
        name = min(ratios, key=lambda s: count[s] / total - ratios[s])
        if count[name] / total >= ratios[name]:
            name = "train"
        splits[name] += [image["file_name"] for image in groups[key]]
        count[name] += n
    return {name: sorted(names) for name, names in splits.items()}


def main(folders, seed=0):
    for folder in folders:
        folder = Path(folder) if Path(folder).is_absolute() else DATASETS_DIR / folder
        coco, skipped = convert(folder)
        (folder / "annotations.json").write_text(json.dumps(coco))
        splits = split_by_observation(coco, seed=seed)
        (folder / "splits").mkdir(exist_ok=True)
        names = {image["id"]: image["file_name"] for image in coco["images"]}
        print(f"{folder.name}: {len(coco['images'])} photos, {len(coco['annotations'])} tardigrades, "
              f"skipped {len(skipped)} {dict(Counter(skipped.values()))}")
        for name, files in splits.items():
            (folder / "splits" / f"{name}.txt").write_text("".join(f"{f}\n" for f in files))
            classes = Counter(cfg.ANNOTATION_CLASSES[a["category_id"]] for a in coco["annotations"]
                              if names[a["image_id"]] in set(files))
            print(f"  {name}: {len(files)} photos, {dict(sorted(classes.items()))}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folders", nargs="*", default=["annotate_heter"],
                        help="folders of annotated photos (in datasets/ or absolute paths)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.folders, args.seed)
