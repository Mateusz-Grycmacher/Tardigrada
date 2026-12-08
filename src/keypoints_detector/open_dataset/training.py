"""The annotated internet photos (to_coco.py: datasets/annotate_*/annotations.json and splits/) in the formats of the
training, like the synthetic scenes (synthetic/training.py): YOLO labels and MMPose annotations of one split.

The annotation folders are not changed: datasets/web_<split> gets images/ (links to the photos, named
<folder>__<photo>, as the photos of two folders could have the same name), labels/ (YOLO, next to images/ where
Ultralytics looks for them) and mmpose/<split>.json. The photos with a class left out of the training
(cfg.EXCLUDED_FROM_TRAINING: heter_aquatic, heter_other) are left out of every split: in train those animals would be
learned as background, in val and test they would count as errors of a class the models do not learn.

val and test of the training are dataset_270 + the internet photos: eval_view(split) links both into
datasets/eval_<split> with one MMPose file, as HRNet validates on one dataset (YOLO takes the lists of photos).
"""
import json
import os
from pathlib import Path

import keypoints_detector.config as cfg
from keypoints_detector.yolo.labels import label_line

DATASETS_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets"
WEB_DATASETS = ("annotate_heter", "annotate_eutar")


def web_photos(split="train", folders=WEB_DATASETS):
    """(photo path, view name, COCO image, its annotations) of the split of each folder."""
    for folder in folders:
        folder = Path(folder) if Path(folder).is_absolute() else DATASETS_DIR / folder
        coco = json.loads((folder / "annotations.json").read_text())
        names = set((folder / "splits" / f"{split}.txt").read_text().splitlines())
        per_image = {image["id"]: [] for image in coco["images"]}
        for ann in coco["annotations"]:
            per_image[ann["image_id"]].append(ann)
        for image in coco["images"]:
            anns = per_image[image["id"]]
            if image["file_name"] not in names or not anns:
                continue
            if any(cfg.ANNOTATION_CLASSES[a["category_id"]] in cfg.EXCLUDED_FROM_TRAINING for a in anns):
                continue  # in val and test too: the models do not learn these animals
            yield folder / image["file_name"], f"{folder.name}__{image['file_name']}", image, anns


def view_dir(split):
    return DATASETS_DIR / f"web_{split}"


def link_images(split="train", folders=WEB_DATASETS):
    """datasets/web_<split>/images: links to the photos of the split; returns [(link, image, annotations)]."""
    images_dir = view_dir(split) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for old in images_dir.iterdir():  # a photo may have moved to another split or out of the set
        old.unlink()
    photos = []
    for path, name, image, anns in web_photos(split, folders):
        link = images_dir / name
        link.symlink_to(os.path.relpath(path, images_dir))  # relative: also in Docker (the repository in /tarmass)
        photos.append((link, image, anns))
    return photos


def yolo_images(split="train", folders=WEB_DATASETS):
    """YOLO labels of the photos of the split (web_<split>/labels); returns the image paths."""
    photos = link_images(split, folders)
    labels_dir = view_dir(split) / "labels"
    labels_dir.mkdir(exist_ok=True)
    for old in labels_dir.glob("*.txt"):
        old.unlink()
    for link, image, anns in photos:
        lines = [label_line(ann, image["width"], image["height"]) for ann in anns]
        (labels_dir / f"{link.stem}.txt").write_text("".join(f"{line}\n" for line in lines))
    print(f"web photos ({split}): {len(photos)} photos, {sum(len(a) for _, _, a in photos)} objects")
    return [link for link, _, _ in photos]


def mmpose_annotations(split="train", folders=WEB_DATASETS):
    """web_<split>/mmpose/<split>.json of the photos of the split (ids renumbered: the folders have their own);
    returns its path."""
    from keypoints_detector.hrnet.prepare_data import CATEGORY, pose_annotation
    photos = link_images(split, folders)
    images, poses = [], []
    for image_id, (link, image, anns) in enumerate(photos, start=1):
        images.append({"id": image_id, "file_name": link.name, "width": image["width"], "height": image["height"]})
        for ann in anns:
            poses.append(pose_annotation({**ann, "id": len(poses) + 1, "image_id": image_id}))
    path = view_dir(split) / "mmpose" / f"{split}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"images": images, "annotations": poses, "categories": [CATEGORY]}))
    print(f"web photos ({split}): {len(images)} photos, {len(poses)} objects -> {path}")
    return path


def dataset_270_photos(split):
    """(photo path, COCO image, its annotations) of a split of dataset_270."""
    coco = json.loads(Path(cfg.ANNOTATION_FILE_PATH).read_text())
    names = set((Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines())
    per_image = {image["id"]: [] for image in coco["images"]}
    for ann in coco["annotations"]:
        per_image[ann["image_id"]].append(ann)
    return [(Path(cfg.IMAGES_PATH) / image["file_name"], image, per_image[image["id"]])
            for image in coco["images"] if image["file_name"] in names and per_image[image["id"]]]


def eval_view(split, folders=WEB_DATASETS):
    """datasets/eval_<split>: images/ (links to the photos of the split of dataset_270 and of the internet photos)
    and mmpose/<split>.json, the val or test set of HRNet; returns the path of the json."""
    from keypoints_detector.hrnet.prepare_data import CATEGORY, pose_annotation
    root = DATASETS_DIR / f"eval_{split}"
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for old in images_dir.iterdir():
        old.unlink()
    photos = [(path, f"dataset_270__{path.name}", image, anns) for path, image, anns in dataset_270_photos(split)]
    photos += list(web_photos(split, folders))
    images, poses = [], []
    for image_id, (path, name, image, anns) in enumerate(photos, start=1):
        (images_dir / name).symlink_to(os.path.relpath(path, images_dir))
        images.append({"id": image_id, "file_name": name, "width": image["width"], "height": image["height"]})
        for ann in anns:
            poses.append(pose_annotation({**ann, "id": len(poses) + 1, "image_id": image_id}))
    path = root / "mmpose" / f"{split}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"images": images, "annotations": poses, "categories": [CATEGORY]}))
    print(f"eval_{split}: {len(images)} photos, {len(poses)} objects (dataset_270 + internet) -> {path}")
    return path
