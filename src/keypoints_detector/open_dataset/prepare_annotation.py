"""A varied sample of the internet photos (datasets/open_web) pre-annotated by the app's YOLO + HRNet, to be corrected
in the app, then converted by to_coco.py.

    python -m keypoints_detector.open_dataset.prepare_annotation -n 24 --sheets_only   # contact sheets to check first
    python -m keypoints_detector.open_dataset.prepare_annotation -n 160                # datasets/annotate_eutar

Most internet photos of Eutardigrada are close-ups (the animal fills the frame), where the app's models find parts
of the body as small tardigrades. The detection is therefore done on the photo zoomed out (--zoom_out: shrunk into the
middle of a canvas of its median colour, so the animal has the size of the dataset_270 tardigrades). If nothing is
found there, the photo has no pre-annotation (on the photo itself the detections were mostly parts of the body).

The sample: one photo per observation (several photos of one observation are mostly the same specimen), taxa taken in
turn (the rarest first, so the common genera do not fill it), at most --per_author photos of one author (an author
mostly uses one microscope), only the licenses that allow redistribution (not pd-review). The order is fixed by
--seed, so a larger -n extends a smaller one.

Output (<out>): <photo>.jpg, <photo>.json of the app (the detections, without a scale), a copy of the jsons in
<out>_preannotation (to tell the corrected files from the untouched ones), sources.csv (author, license, observation)
and contact sheets in <out>_sheets (the detections drawn: green the axis, blue the width).
"""
import csv
import json
import random
import shutil
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg

DATASETS_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets"
OPEN_WEB = DATASETS_DIR / "open_web"
LICENSE_GROUPS = ("cc0", "cc-by", "cc-by-sa")
SOURCE_FIELDS = ["nr", "photo", "taxon", "detected", "author", "license", "license_url", "source_page", "size"]


def already_used():
    """The photos in the other annotation folders (annotate_*), so a sample does not repeat them."""
    used = set()
    for path in DATASETS_DIR.glob("annotate_*/sources.csv"):
        used |= {row["photo"] for row in csv.DictReader(path.open())}
    return used


def sample(rows, n, tardigrade_class, per_author, seed=0):
    """n rows: one per observation, taxa in turn (the rarest first), at most per_author of one author."""
    rows = [r for r in rows if r["tardigrade_class"] == tardigrade_class and r["license_group"] in LICENSE_GROUPS]
    rng = random.Random(seed)
    per_observation = defaultdict(list)
    for row in rows:
        per_observation[row["source_page"]].append(row)
    candidates = [rng.choice(sorted(group, key=lambda r: r["file"])) for _, group in sorted(per_observation.items())]
    per_taxon = defaultdict(list)
    for row in candidates:
        per_taxon[row["taxon"]].append(row)
    for group in per_taxon.values():
        rng.shuffle(group)
    taxa = sorted(per_taxon, key=lambda t: (len(per_taxon[t]), t))
    chosen, authors = [], Counter()
    while len(chosen) < n and any(per_taxon.values()):
        for taxon in taxa:
            while per_taxon[taxon]:
                row = per_taxon[taxon].pop()
                if authors[row["author"]] < per_author:
                    chosen.append(row)
                    authors[row["author"]] += 1
                    break
            if len(chosen) >= n:
                break
    return chosen


def zoomed_out(image, factor):
    """The photo shrunk factor times in the middle of a canvas of its median colour, of the size of the photo, and
    the offset of the photo in it."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, round(w / factor)), max(1, round(h / factor))), interpolation=cv2.INTER_AREA)
    canvas = np.empty_like(image)
    canvas[:] = np.median(image.reshape(-1, 3), axis=0)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas, np.array([x0, y0], dtype=np.float64)


def pre_annotate(detector, image, zoom_out):
    """App annotations (label, bbox, keypoints) found on the photo zoomed out zoom_out times."""
    from keypoints_detector.hrnet.predict import predict
    canvas, offset = zoomed_out(image, zoom_out) if zoom_out > 1 else (image, np.zeros(2))
    predicted = predict(detector, canvas)
    scale = image.shape[1] / round(image.shape[1] / zoom_out) if zoom_out > 1 else 1.0
    to_photo = lambda points: (np.asarray(points, dtype=np.float64).reshape(-1, 2) - offset) * scale
    return [{"label": int(label), "bbox": [float(v) for v in to_photo(box).ravel()],
             "keypoints": [[float(x), float(y)] for x, y in to_photo(kpts)]}
            for label, box, kpts in zip(predicted["labels"], predicted["bboxes"], predicted["keypoints"])]


def draw(image, annotations):
    image = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    for ann in annotations:
        x1, y1, x2, y2 = map(int, ann["bbox"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), thickness)
        for j, (x, y) in enumerate(ann["keypoints"]):
            colour = (0, 200, 0) if j < cfg.KEYPOINTS - 2 else (255, 120, 0)
            cv2.circle(image, (int(x), int(y)), 2 * thickness, colour, -1)
    return image


def contact_sheets(items, out_dir, cols=8, cell=230, per_sheet=48):
    """items: (title, BGR image); sheets of per_sheet thumbnails with their titles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(items), per_sheet):
        chunk = items[start:start + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = np.full((rows * (cell + 16), cols * cell, 3), 255, np.uint8)
        for i, (title, image) in enumerate(chunk):
            r, c = divmod(i, cols)
            scale = cell / max(image.shape[:2])
            thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            y, x = r * (cell + 16) + 16, c * cell
            sheet[y:y + thumb.shape[0], x:x + thumb.shape[1]] = thumb
            cv2.putText(sheet, title[:34], (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"sheet_{start // per_sheet + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(args):
    from keypoints_detector.hrnet.predict import TopDownKeypointDetector
    rows = list(csv.DictReader((OPEN_WEB / "manifest.csv").open()))
    used = already_used()
    rows = [r for r in rows if Path(r["file"]).name not in used]
    chosen = sample(rows, args.n, args.tardigrade_class, args.per_author, args.seed)
    out = DATASETS_DIR / args.out
    pre, sheets = out.with_name(out.name + "_preannotation"), out.with_name(out.name + "_sheets")
    if not args.sheets_only:
        out.mkdir(parents=True, exist_ok=True)
        pre.mkdir(exist_ok=True)
    detector = TopDownKeypointDetector()
    items, sources = [], []
    for nr, row in enumerate(chosen, start=1):
        src = OPEN_WEB / row["file"]
        image = cv2.imread(str(src))
        if image is None:
            continue
        annotations = pre_annotate(detector, image, args.zoom_out)
        name = Path(row["file"]).stem + ".jpg"
        items.append((f"#{nr} {row['taxon']} ({len(annotations)})", draw(image, annotations)))
        sources.append({"nr": nr, "photo": name, "taxon": row["taxon"], "detected": len(annotations),
                        "author": row["author"], "license": row["license"], "license_url": row["license_url"],
                        "source_page": row["source_page"], "size": f"{image.shape[1]}x{image.shape[0]}"})
        if not args.sheets_only:
            cv2.imwrite(str(out / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            app = {"path": str(out / name), "scale_value": 0.0, "scale_bbox": [], "annotations": annotations}
            (out / name).with_suffix(".json").write_text(json.dumps(app))
            shutil.copy(out / Path(name).with_suffix(".json"), pre / Path(name).with_suffix(".json"))
    contact_sheets(items, sheets)
    target = out if not args.sheets_only else sheets
    with (target / "sources.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, SOURCE_FIELDS)
        writer.writeheader()
        writer.writerows(sources)
    print(f"{len(sources)} photos, {sum(s['detected'] for s in sources)} detections, "
          f"{len({s['author'] for s in sources})} authors, {len({s['taxon'] for s in sources})} taxa; sheets: {sheets}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-n", type=int, default=160, help="number of photos")
    parser.add_argument("--tardigrade_class", default="Eutardigrada", help="as in open_web/manifest.csv")
    parser.add_argument("--per_author", type=int, default=6)
    parser.add_argument("--zoom_out", type=float, default=4.0, help="detect on the photo shrunk this many times "
                                                                     "(1: on the photo as it is)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-o", "--out", default="annotate_eutar", help="folder in datasets/")
    parser.add_argument("--sheets_only", action="store_true", help="only the contact sheets, no annotation folder")
    main(parser.parse_args())
