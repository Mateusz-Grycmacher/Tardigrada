"""Evaluation of YOLO26 and YOLO26 + HRNet on the val and test sets of the training and on the mosaics, with the same
metrics (metrics.py) for every model, and the errors per annotation class (eutar_bla, eutar_tra, heter_ech...)
with bootstrap 95 % intervals, as in GitHub issue #25.

Sets (2 classes, eutar / heter; photos with a class the models do not learn, heter_aquatic or heter_other, left out):
- val, test: dataset_270 + the annotated internet photos (datasets/annotate_heter, annotate_eutar), also each part
  alone (270_val, web_val, 270_test, web_test);
- mosaic: the 267 mosaics of datasets/dataset_537 (frames of videos, 1056 tardigrades), never used for training:
  the test of other microscopes of issue #25.

Each model is given as name=<YOLO weights>,<HRNet weights>; the old 3-class weights are evaluated with their classes
mapped to eutar / heter. Approaches: YOLO26-pose, YOLO26 + HRNet (boxes of the YOLO of the same name) and HRNet on the
true boxes (the keypoint model alone).

    python evaluate_sets.py --sets val -m app=yolo/runs/pose/train/weights/best.pt,hrnet/checkpoints/hrnet_best.pth
    python evaluate_sets.py --sets test mosaic -o ../../results/issue25 -m app=...,... -m new=...,...   # once
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg
from keypoints_detector.metrics import evaluate
from keypoints_detector.open_dataset.training import dataset_270_photos, web_photos

DATASETS_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets"
MOSAIC_DIR = DATASETS_DIR / "dataset_537"
SETS = ("270_val", "web_val", "val", "270_test", "web_test", "test", "mosaic")
APPROACHES = ("YOLO26-pose", "YOLO26 + HRNet", "HRNet, true boxes")
HETER = cfg.INSTANCE_CATEGORY_NAMES.index("heter")
BOOTSTRAP = 2000

# (row, key of metrics.evaluate, format)
ROWS = [("objects", "n_objects", "{:.0f}"), ("detection AP50", "det_ap50", "{:.3f}"),
        ("detection recall", "det_recall", "{:.3f}"), ("detection precision", "det_precision", "{:.3f}"),
        ("class accuracy (eutar / heter)", "cls_accuracy", "{:.3f}"),
        ("keypoint error / box diagonal", "kpt_err_norm", "{:.4f}"),
        ("axis reversed (head <-> end)", "axis_reversed_rate", "{:.3f}"),
        ("length error median", "length_mdape", "{:.3f}"), ("width error median", "width_mdape", "{:.3f}"),
        ("width bias", "width_bias", "{:+.3f}"), ("biomass error median", "mass_mdape", "{:.3f}"),
        ("biomass bias", "mass_bias", "{:+.3f}")]


def target(anns, labels):
    """Ground truth of one photo in the format of metrics.evaluate; labels: annotation class (index of
    cfg.ANNOTATION_CLASSES) of each annotation."""
    boxes = np.asarray([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    labels = np.asarray(labels, dtype=int)
    return {"boxes": boxes, "labels": cfg.to_training_labels(labels).astype(int), "fine_labels": labels,
            "keypoints": np.asarray([a["keypoints"] for a in anns], dtype=np.float64).reshape(-1, cfg.KEYPOINTS, 3)}


def mosaic_photos():
    """(photo path, target) of the mosaics; their json has its own class ids, mapped by name."""
    coco = json.loads(next(MOSAIC_DIR.glob("*.json")).read_text())
    to_annotation = {c["id"]: cfg.ANNOTATION_CLASSES.index(c["name"]) for c in coco["categories"]}
    per_image = {image["id"]: [] for image in coco["images"]}
    for ann in coco["annotations"]:
        per_image[ann["image_id"]].append(ann)
    return [(MOSAIC_DIR / "images" / image["file_name"],
             target(per_image[image["id"]], [to_annotation[a["category_id"]] for a in per_image[image["id"]]]))
            for image in coco["images"] if "mosaic" in image["file_name"].lower() and per_image[image["id"]]]


def eval_set(name):
    """[(photo path, target)] of a set of SETS."""
    if name == "mosaic":
        return mosaic_photos()
    if name in ("val", "test"):
        return eval_set(f"270_{name}") + eval_set(f"web_{name}")
    source, split = name.split("_")
    photos = ([(path, anns) for path, _, anns in dataset_270_photos(split)] if source == "270" else
              [(path, anns) for path, _, _, anns in web_photos(split)])
    return [(path, target(anns, [a["category_id"] for a in anns])) for path, anns in photos]


def predictions(approach, yolo_path, hrnet_path, photos):
    """Predictions of an approach as the app makes them: all detections (for AP), keypoints of those above the
    score threshold of the app."""
    out = []
    if approach == "YOLO26-pose":
        from keypoints_detector.yolo.predict import load_model, predict
        model = load_model(str(yolo_path))
        for path, _ in photos:
            p = predict(model, cv2.imread(str(path)), conf=0.001)
            out.append({"boxes": p["bboxes"], "labels": cfg.to_training_labels(p["labels"]), "scores": p["scores"],
                        "keypoints": p["keypoints"].reshape(-1, cfg.KEYPOINTS, 2)})
        return out
    from keypoints_detector.hrnet.predict import TopDownKeypointDetector
    detector = TopDownKeypointDetector(str(yolo_path), str(hrnet_path))
    images = [cv2.imread(str(path)) for path, _ in photos]
    if approach == "HRNet, true boxes":
        for img, (_, t) in zip(images, photos):
            keypoints, _ = detector.keypoints(img, t["boxes"])
            out.append({"boxes": t["boxes"], "labels": t["labels"], "scores": np.ones(len(t["boxes"])),
                        "keypoints": keypoints})
        return out
    detections = [detector.detect(img, conf=0.001) for img in images]
    detector.release_roi_model()
    for img, detected in zip(images, detections):
        keep = detected["scores"] >= cfg.YOLO_CONF_THRESH
        keypoints = np.zeros((len(keep), cfg.KEYPOINTS, 2), dtype=np.float32)
        keypoints[keep], _ = detector.keypoints(img, detected["boxes"][keep])
        out.append(dict(detected, keypoints=keypoints, labels=cfg.to_training_labels(detected["labels"])))
    return out


def interval(values, statistic, rng):
    """Bootstrap 95 % interval of statistic(values) (resampled objects)."""
    values = np.asarray(values)
    if len(values) < 2:
        return float("nan"), float("nan")
    stats = [statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(BOOTSTRAP)]
    return tuple(float(v) for v in np.percentile(stats, [2.5, 97.5]))


def per_class(objects, seed=0):
    """Metrics per annotation class: recall, Eutardigrada read as Heterotardigrada (3 times smaller biomass) and the
    reverse, length / width / biomass errors (median of |relative error|, matched objects), width bias."""
    rng = np.random.default_rng(seed)
    rows = {}
    for label in sorted(set(objects["fine_label"].tolist()) - {-1}):
        mask = objects["fine_label"] == label
        found = objects["found"][mask]
        matched = mask & objects["found"]
        wrong_group = int((objects["pred_label"][matched] != objects["true_label"][matched]).sum())
        row = {"objects": int(mask.sum()), "found": int(found.sum()), "recall": float(found.mean()),
               "recall_ci": interval(found.astype(float), np.mean, rng), "wrong_group": wrong_group}
        for name in ("length", "width", "mass"):
            relative = (objects[f"{name}_pred"][matched] - objects[f"{name}_true"][matched]) / \
                np.abs(objects[f"{name}_true"][matched])
            relative = relative[np.isfinite(relative)]
            row[f"{name}_mdape"] = float(np.median(np.abs(relative))) if len(relative) else float("nan")
            row[f"{name}_mdape_ci"] = interval(np.abs(relative), np.median, rng)
            row[f"{name}_bias"] = float(relative.mean()) if len(relative) else float("nan")
        rows[cfg.ANNOTATION_CLASSES[label]] = row
    return rows


def evaluate_model(yolo_path, hrnet_path, photos):
    results = {}
    for approach in APPROACHES:
        if approach != "YOLO26-pose" and not Path(hrnet_path).is_file():
            continue
        metrics, objects = evaluate(predictions(approach, yolo_path, hrnet_path, photos), [t for _, t in photos],
                                    score_thresh=cfg.YOLO_CONF_THRESH, return_objects=True)
        metrics = {k: v for k, v in metrics.items() if np.size(v) == 1}
        results[approach] = {"metrics": metrics, "per_class": per_class(objects)}
    return results


def fmt(value, form):
    return form.format(value) if isinstance(value, (int, float)) and np.isfinite(value) else "-"


def tables(set_name, results):
    """Markdown: the metrics of all objects (models x approaches as columns), then per annotation class."""
    columns = [(model, approach) for model, by_approach in results.items() for approach in by_approach]
    head = "| metric | " + " | ".join(f"{m}: {a}" for m, a in columns) + " |\n|---|" + "---|" * len(columns)
    lines = [f"## {set_name}", "", head]
    for row, key, form in ROWS:
        lines.append(f"| {row} | " + " | ".join(fmt(results[m][a]["metrics"].get(key), form) for m, a in columns)
                     + " |")
    lines += ["", "Per annotation class (matched objects; 95 % bootstrap intervals in brackets; "
              "other group: Eutardigrada read as Heterotardigrada or the reverse):", ""]
    lines.append("| model | approach | class | objects | recall | other group | length err | width err | width bias "
                 "| biomass err |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for model, approach in columns:
        for name, r in results[model][approach]["per_class"].items():
            ci = lambda key: f"{fmt(r[key], '{:.3f}')} [{fmt(r[key + '_ci'][0], '{:.3f}')}–" \
                             f"{fmt(r[key + '_ci'][1], '{:.3f}')}]"  # noqa: E731
            lines.append(f"| {model} | {approach} | {name} | {r['objects']} | {ci('recall')} | "
                         f"{r['wrong_group']} / {r['found']} | {ci('length_mdape')} | {ci('width_mdape')} | "
                         f"{fmt(r['width_bias'], '{:+.3f}')} | {ci('mass_mdape')} |")
    return "\n".join(lines)


def main(models, sets=("val",), out=None):
    report = []
    everything = {}
    for set_name in sets:
        photos = eval_set(set_name)
        print(f"{set_name}: {len(photos)} photos, {sum(len(t['boxes']) for _, t in photos)} objects")
        results = {name: evaluate_model(yolo, hrnet, photos) for name, (yolo, hrnet) in models.items()}
        everything[set_name] = results
        report.append(tables(set_name, results))
        print(report[-1] + "\n")
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.md").write_text("\n\n".join(report) + "\n")
        (out / "evaluation.json").write_text(json.dumps(everything, indent=1))
    return everything


def parse_model(text):
    name, paths = text.split("=", 1)
    yolo, _, hrnet = paths.partition(",")
    return name, (yolo, hrnet or "")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", action="append", type=parse_model, required=True,
                        help="name=<YOLO .pt or .onnx>,<HRNet .pth or .onnx> (the HRNet part may be left out)")
    parser.add_argument("--sets", nargs="+", default=["val"], choices=SETS)
    parser.add_argument("-o", "--out", default=None, help="directory for evaluation.md and evaluation.json")
    args = parser.parse_args()
    main(dict(args.model), args.sets, args.out)
