"""Bank of real tardigrade "skins" for the synthetic scenes: each annotated specimen of the train split cut out with
a SAM 2.1 mask, with its keypoints, class and the background colour of its photo.

    python -m synthetic.skins                    # train split, objects >= 75 px (sqrt of the box area)
    python -m synthetic.skins --limit 50         # a quick check
    python -m synthetic.skins --classes 2 3 --min_size 60   # more of the rare classes (adds to the bank)
    python -m synthetic.skins --dataset annotate_heter        # the train split of annotated internet photos
                                                              # (keypoints_detector.open_dataset.to_coco first)

Only the train split is used, so that val and test stay independent of the synthetic data. SAM is prompted with the
box, the 5 axis keypoints (positive) and the centres of the other tardigrades in the crop (negative); the component
with the axis is kept. A mask is rejected if it misses an axis keypoint, if the width keypoints are far from its
outline or if its area does not fit the length and width of the annotation. Small specimens are not cut out (the mask
is unreliable below ~8 px of width): the scenes make small specimens by scaling large ones down.

The classes left out of the training (cfg.EXCLUDED_FROM_TRAINING) are not cut out.

Output (datasets/synthetic_skins): <key>.png (RGBA crop: the alpha is the mask, feathered) and skins.json (keypoints
in the crop, class, size, source dataset and image, background colour, the margins of the annotated box around the
mask). The key is the annotation id for dataset_270 and <dataset>_<annotation id> for another dataset.
"""
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg
from keypoints_detector.metrics import body_measurements, box_size

DATASETS_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets"
OUT_DIR = DATASETS_DIR / "synthetic_skins"
SAM_WEIGHTS = Path(cfg.REPO_ROOT) / "src/synthetic/weights/sam2.1_b.pt"


def background_colour(image):
    """Median colour of the photo (the background covers most of it), Lab, for matching skins and scenes."""
    small = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
    return np.median(cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0).tolist()


def check_mask(mask, kpts, length, width):
    """None if the mask fits the annotation, else the reason."""
    h, w = mask.shape
    inside = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    for x, y in kpts[:5]:
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h and inside[yi, xi]):
            return "axis keypoint outside"
    outline = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3) + \
        cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    for x, y in kpts[5:]:
        xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
        if outline[yi, xi] > max(3.0, 0.25 * width):
            return "width keypoint far from the outline"
    ratio = mask.sum() / (np.pi / 4 * length * width)
    if not 0.6 < ratio < 2.5:
        return "mask area does not fit the annotation"
    return None


def dataset_paths(dataset, split):
    """(annotation file, images folder, split file, key prefix) of dataset_270 (None) or of a folder of annotated
    photos (open_dataset/to_coco.py: annotations.json, the photos and splits/ in it)."""
    if dataset is None:
        return Path(cfg.ANNOTATION_FILE_PATH), Path(cfg.IMAGES_PATH), Path(cfg.SPLITS_DIR) / f"{split}.txt", ""
    folder = Path(dataset) if Path(dataset).is_absolute() else DATASETS_DIR / dataset
    return folder / "annotations.json", folder, folder / "splits" / f"{split}.txt", f"{folder.name}_"


def main(args):
    from ultralytics import SAM
    sam = SAM(str(args.sam))
    annotation_file, images_dir, split_file, prefix = dataset_paths(args.dataset, args.split)
    coco = json.loads(annotation_file.read_text())
    names = set(split_file.read_text().splitlines()) - {""}
    images = {i["id"]: i for i in coco["images"] if i["file_name"] in names}
    per_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] in images:
            per_image[ann["image_id"]].append(ann)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "skins.json"
    skins = json.loads(index_path.read_text()) if index_path.exists() else {}
    rejected = defaultdict(int)
    done = 0
    for image_id, anns in per_image.items():
        name = images[image_id]["file_name"]
        image = None
        boxes = np.array([a["bbox"] for a in anns], dtype=np.float64)
        boxes[:, 2:] += boxes[:, :2]
        sizes = box_size(boxes)
        for index, (ann, box, size) in enumerate(zip(anns, boxes, sizes)):
            key = f"{prefix}{ann['id']}"
            if key in skins or size < args.min_size or (args.classes and ann["category_id"] not in args.classes) \
                    or cfg.ANNOTATION_CLASSES[ann["category_id"]] in cfg.EXCLUDED_FROM_TRAINING:
                continue
            if args.limit and done >= args.limit:
                break
            if image is None:
                image = cv2.imread(str(images_dir / name))
                bg = background_colour(image)
            kpts = np.array(ann["keypoints"], dtype=np.float64).reshape(cfg.KEYPOINTS, 3)[:, :2]
            margin = 0.35 * max(box[2] - box[0], box[3] - box[1])
            x0, y0 = int(max(0, box[0] - margin)), int(max(0, box[1] - margin))
            x1, y1 = int(min(image.shape[1], box[2] + margin)), int(min(image.shape[0], box[3] + margin))
            crop = image[y0:y1, x0:x1]
            k = kpts - [x0, y0]
            local_box = (box - [x0, y0, x0, y0]).tolist()
            # negative prompts: the centres of the other tardigrades in the crop
            others = [(b[:2] + b[2:]) / 2 - [x0, y0] for j, b in enumerate(boxes) if j != index]
            others = [p for p in others if 0 <= p[0] < crop.shape[1] and 0 <= p[1] < crop.shape[0]
                      and not (local_box[0] <= p[0] <= local_box[2] and local_box[1] <= p[1] <= local_box[3])]
            points = [*k[:5].tolist(), *[p.tolist() for p in others]]
            labels = [1] * 5 + [0] * len(others)
            result = sam(crop, bboxes=[local_box], points=[points], labels=[labels], verbose=False)[0]
            done += 1
            if result.masks is None or len(result.masks.data) == 0:
                rejected["no mask"] += 1
                continue
            mask = result.masks.data[0].cpu().numpy().astype(bool)
            # the component with the axis, holes filled
            n, components = cv2.connectedComponents(mask.astype(np.uint8))
            ids = [components[int(np.clip(y, 0, mask.shape[0] - 1)), int(np.clip(x, 0, mask.shape[1] - 1))]
                   for x, y in k[:5]]
            ids = [i for i in ids if i > 0]
            if not ids:
                rejected["axis keypoint outside"] += 1
                continue
            mask = components == max(set(ids), key=ids.count)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            mask = cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, -1).astype(bool)
            length, width, _ = body_measurements(k[None], np.array([local_box]))
            reason = check_mask(mask, k, float(length[0]), float(width[0]))
            if reason:
                rejected[reason] += 1
                continue
            # alpha: the mask, dilated by 1 px and feathered (the soft edge of the animal stays)
            alpha = cv2.GaussianBlur(cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)), (5, 5), 0)
            cv2.imwrite(str(out / f"{key}.png"), np.dstack([crop, alpha]))
            ys, xs = np.nonzero(mask)
            mask_box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            skins[key] = dict(
                file=f"{key}.png", category_id=ann["category_id"], keypoints=k.tolist(), box=local_box,
                box_margin=[mask_box[0] - local_box[0], mask_box[1] - local_box[1], local_box[2] - mask_box[2],
                            local_box[3] - mask_box[3]],
                length=float(length[0]), width=float(width[0]), size=float(size), source=name, dataset=args.dataset or "dataset_270", background=bg)
            if done % 100 == 0:
                index_path.write_text(json.dumps(skins))
                print(f"{done} objects, {len(skins)} skins, rejected: {dict(rejected)}", flush=True)
        if args.limit and done >= args.limit:
            break
    index_path.write_text(json.dumps(skins))
    per_class = defaultdict(int)
    for skin in skins.values():
        per_class[cfg.ANNOTATION_CLASSES[skin["category_id"]]] += 1
    print(f"{len(skins)} skins {dict(per_class)}, rejected in this run: {dict(rejected)}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dataset", default=None,
                        help="a folder of annotated photos in datasets/ (e.g. annotate_heter); default: dataset_270")
    parser.add_argument("--split", default="train")
    parser.add_argument("--min_size", type=float, default=75, help="sqrt of the box area [px]")
    parser.add_argument("--limit", type=int, default=0, help="at most this many objects (0: all)")
    parser.add_argument("--classes", type=int, nargs="*", default=[],
                        help="only these category ids (e.g. 2 3: heter_ech and eutar_tra); default: all")
    parser.add_argument("--sam", default=str(SAM_WEIGHTS))
    parser.add_argument("-o", "--out_dir", default=str(OUT_DIR))
    main(parser.parse_args())
