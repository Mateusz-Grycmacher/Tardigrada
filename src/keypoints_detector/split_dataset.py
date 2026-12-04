#!/usr/bin/env python3
"""Train/val/test split shared by Keypoint R-CNN and YOLO, saved in splits/{train,val,test}.txt.

Mosaics only go to train. Photos from one series
(e.g. Black_001..023) stay in the same split, except the series with heter_ech, which is too rare to give away whole.
The val and test sizes are set by the number of objects, because the number of objects per photo varies a lot."""
import json
import random
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import keypoints_detector.config as cfg

HETER_ECH_ID = cfg.ANNOTATION_CLASSES.index("heter_ech")


def series_name(file_name):
    name = Path(file_name).stem.lower().replace("paramakrobiotus", "paramacrobiotus")
    return re.sub(r"[_ +]*\d+([._]\d+)*[_ ]*(dark|light)?$", "", name.strip())


def split_dataset(annotation_file=cfg.ANNOTATION_FILE_PATH, val_ratio=cfg.VAL_RATIO, test_ratio=cfg.TEST_RATIO, seed=2):
    coco = json.loads(Path(annotation_file).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    objects = Counter(names[ann["image_id"]] for ann in coco["annotations"])
    heter_imgs = {names[ann["image_id"]] for ann in coco["annotations"] if ann["category_id"] == HETER_ECH_ID}

    groups = defaultdict(list)
    for name in sorted(names.values()):
        if "mosaic" not in name:
            groups[series_name(name)].append(name)

    rng = random.Random(seed)
    splits = {"train": [n for n in names.values() if "mosaic" in n], "val": [], "test": []}
    rare = [g for g, imgs in groups.items() if heter_imgs & set(imgs)]
    for g in rare:
        imgs = groups.pop(g)
        rng.shuffle(imgs)
        n_val, n_test = round(len(imgs) * 0.2), round(len(imgs) * 0.2)
        splits["val"] += imgs[:n_val]
        splits["test"] += imgs[n_val:n_val + n_test]
        splits["train"] += imgs[n_val + n_test:]

    count = lambda imgs: sum(objects[i] for i in imgs)
    targets = {"val": len(coco["annotations"]) * val_ratio, "test": len(coco["annotations"]) * test_ratio}
    order = sorted(groups)
    rng.shuffle(order)
    for g in order:
        imgs = groups[g]
        for name in ("val", "test"):
            if count(splits[name]) + count(imgs) <= targets[name] * 1.2:
                splits[name] += imgs
                break
        else:
            splits["train"] += imgs

    return {name: sorted(imgs) for name, imgs in splits.items()}


def summary(splits, annotation_file=cfg.ANNOTATION_FILE_PATH):
    coco = json.loads(Path(annotation_file).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    for name, imgs in splits.items():
        imgs = set(imgs)
        classes = Counter(cfg.ANNOTATION_CLASSES[a["category_id"]] for a in coco["annotations"]
                          if names[a["image_id"]] in imgs)
        print(f"{name}: {len(imgs)} images, {dict(sorted(classes.items()))}")


def excluded_images(annotation_file=cfg.ANNOTATION_FILE_PATH):
    """File names of the photos with a class left out of the training (cfg.EXCLUDED_FROM_TRAINING)."""
    coco = json.loads(Path(annotation_file).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    return {names[ann["image_id"]] for ann in coco["annotations"]
            if cfg.ANNOTATION_CLASSES[ann["category_id"]] in cfg.EXCLUDED_FROM_TRAINING}


def repeat_factors(image_names, annotation_file=cfg.ANNOTATION_FILE_PATH, thresh=cfg.REPEAT_THRESH):
    """Repeat factor of each image (LVIS repeat factor sampling), used by both models to oversample
    the images with rare classes: max(1, sqrt(thresh / f)) for the rarest class of the image,
    f = fraction of the images that contain the class (the classes the models learn, cfg.training_class)."""
    coco = json.loads(Path(annotation_file).read_text())
    names = {img["id"]: img["file_name"] for img in coco["images"]}
    image_names = list(image_names)
    classes = defaultdict(set)
    for ann in coco["annotations"]:
        classes[names[ann["image_id"]]].add(cfg.training_class(cfg.ANNOTATION_CLASSES[ann["category_id"]]))
    images_with = Counter(c for name in set(image_names) for c in classes[name])
    class_factor = {c: max(1.0, (thresh / (n / len(set(image_names)))) ** 0.5) if thresh > 0 else 1.0
                    for c, n in images_with.items()}
    return [max((class_factor[c] for c in classes[name]), default=1.0) for name in image_names]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=2, help="seed 2 gives all classes in val and test")
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()

    splits = split_dataset(seed=args.seed)
    summary(splits)
    for name, imgs in splits.items():
        out_file = Path(cfg.SPLITS_DIR) / f"{name}.txt"
        if out_file.exists() and not args.force:
            raise FileExistsError(f"{out_file} exists, use --force to overwrite")
        out_file.write_text("\n".join(imgs) + "\n")
