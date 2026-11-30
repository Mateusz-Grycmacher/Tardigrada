"""Model-agnostic evaluation of Keypoint R-CNN and YOLO, split into what can go wrong separately:
detection (class-agnostic), classification of the detected objects, keypoint localisation, the body size and
biomass computed from the keypoints (what the app reports), and the number of objects per image.

predictions / targets: one dict per image with "boxes" (N, 4) xyxy, "labels" (N,) as in
cfg.INSTANCE_CATEGORY_NAMES (0 is the background), "keypoints" (N, K, >=2) and, for predictions, "scores" (N,).
Torch tensors or numpy arrays. All results are flat scalars or lists, so they can go to TensorBoard."""
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

import keypoints_detector.config as cfg

CLASS_NAMES = cfg.INSTANCE_CATEGORY_NAMES[1:]
# keypoints along the body axis (head to the end) and the two width points (right, left), as in estimate_biomass.py
LENGTH_KPTS = slice(0, cfg.KEYPOINTS - 2)
WIDTH_KPTS = slice(cfg.KEYPOINTS - 2, cfg.KEYPOINTS)
# object size = sqrt(box area) in pixels of the original photo; in the dataset about a quarter of the objects is
# below 75 px and a quarter above 150 px. Fixed edges, so the results of different runs and models can be compared.
SIZE_BINS = {"small": (0, 75), "medium": (75, 150), "large": (150, float("inf"))}


def to_numpy(image_dict):
    return {key: val.detach().cpu().numpy() if torch.is_tensor(val) else np.asarray(val)
            for key, val in image_dict.items()}


def coco_targets(image_names, annotation_file=cfg.ANNOTATION_FILE_PATH):
    """Ground truth of the given images from the COCO json, in the format of evaluate()."""
    coco = json.loads(Path(annotation_file).read_text())
    ids = {img["file_name"]: img["id"] for img in coco["images"]}
    annotations = defaultdict(list)
    for ann in coco["annotations"]:
        annotations[ann["image_id"]].append(ann)
    targets = []
    for name in image_names:
        anns = annotations[ids[name]]
        boxes = np.asarray([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        targets.append({"boxes": boxes, "labels": np.asarray([a["category_id"] for a in anns], dtype=int),
                        "keypoints": np.asarray([a["keypoints"] for a in anns], dtype=np.float64)
                        .reshape(len(anns), cfg.KEYPOINTS, 3)})
    return targets


def match(prediction, target, iou_thresh=0.5):
    """Greedy one-to-one class-agnostic matching, highest scores first: (prediction indices, target indices)."""
    if len(prediction["boxes"]) == 0 or len(target["boxes"]) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    iou = box_iou(torch.as_tensor(prediction["boxes"], dtype=torch.float32),
                  torch.as_tensor(target["boxes"], dtype=torch.float32)).numpy()
    pred_idx, target_idx, used = [], [], np.zeros(len(target["boxes"]), dtype=bool)
    for p in np.argsort(-prediction["scores"], kind="stable"):
        candidates = np.where(used, -1.0, iou[p])
        t = int(np.argmax(candidates))
        if candidates[t] >= iou_thresh:
            pred_idx.append(p)
            target_idx.append(t)
            used[t] = True
    return np.asarray(pred_idx, dtype=int), np.asarray(target_idx, dtype=int)


def body_size(keypoints):
    """Length (polyline through the axis keypoints) and width (distance of the width points) in pixels.
    The app fits a spline through the axis points, so its length is slightly different."""
    axis = keypoints[:, LENGTH_KPTS, :2]
    length = np.linalg.norm(np.diff(axis, axis=1), axis=2).sum(axis=1)
    width_pts = keypoints[:, WIDTH_KPTS, :2]
    width = np.linalg.norm(width_pts[:, 0] - width_pts[:, 1], axis=1)
    return length, width


def biomass(length, width, labels):
    """Biomass as in estimate_biomass.calculate_mass (the scale cancels out in the relative error)."""
    ratio = length / np.maximum(width, 1e-9)
    heter = labels == cfg.INSTANCE_CATEGORY_NAMES.index("heter_ech")
    return np.where(heter, (1 / 12) * length * np.pi * (length / ratio) ** 2,
                    length * np.pi * (length / (2 * ratio)) ** 2) * 1.04e-6


def box_ap(predictions, targets, class_agnostic=False, max_dets=cfg.DETECTIONS_PER_IMG):
    """COCO box AP@[.5:.95] and AP@.5 with up to max_dets detections per image (some photos have more than
    100 objects; torchmetrics 1.6 returns -1 for the AP@[.5:.95] unless 100 is one of its detection limits),
    the AP@[.5:.95] of each class, and the AP@[.5:.95] and AP@.5 of each object size in SIZE_BINS
    (-1 when there are no objects)."""
    predictions = [to_numpy(p) for p in predictions]
    targets = [to_numpy(t) for t in targets]
    label = (lambda labels: np.ones_like(labels)) if class_agnostic else (lambda labels: labels)
    gt = {"images": [], "annotations": [], "categories": []}
    detections = []
    for img_id, (prediction, target) in enumerate(zip(predictions, targets)):
        gt["images"].append({"id": img_id})
        for box, cls in zip(target["boxes"].reshape(-1, 4).tolist(), label(target["labels"]).tolist()):
            w, h = box[2] - box[0], box[3] - box[1]
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": img_id, "category_id": int(cls),
                                      "bbox": [box[0], box[1], w, h], "area": w * h, "iscrowd": 0})
        for box, cls, score in zip(prediction["boxes"].reshape(-1, 4).tolist(), label(prediction["labels"]).tolist(),
                                   prediction["scores"].tolist()):
            detections.append({"image_id": img_id, "category_id": int(cls), "score": score,
                               "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]]})
    class_ids = [1] if class_agnostic else list(range(1, len(CLASS_NAMES) + 1))
    gt["categories"] = [{"id": c} for c in class_ids]
    if not gt["annotations"] or not detections:
        return 0.0, 0.0, [0.0] * len(class_ids), [0.0] * len(SIZE_BINS), [0.0] * len(SIZE_BINS)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_eval = COCOeval(coco_gt, coco_gt.loadRes(detections), "bbox")
        coco_eval.params.maxDets = [max_dets]
        coco_eval.params.catIds = class_ids
        coco_eval.params.areaRng = [[0, 1e12]] + [[lo ** 2, min(hi ** 2, 1e12)] for lo, hi in SIZE_BINS.values()]
        coco_eval.params.areaRngLbl = ["all", *SIZE_BINS]
        coco_eval.evaluate()
        coco_eval.accumulate()

    precision = coco_eval.eval["precision"][..., 0]  # IoU thresholds, recall, classes, area ranges
    mean = lambda p: float(p[p > -1].mean()) if (p > -1).any() else -1.0
    return (mean(precision[..., 0]), mean(precision[0, ..., 0]),
            [mean(precision[:, :, k, 0]) for k in range(len(class_ids))],
            [mean(precision[..., a]) for a in range(1, len(SIZE_BINS) + 1)],
            [mean(precision[0, ..., a]) for a in range(1, len(SIZE_BINS) + 1)])


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def box_size(boxes):
    """sqrt of the box area: the object size used by SIZE_BINS."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.sqrt(np.abs((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))


def operating_point_metrics(objects, unmatched_pred_size, image_counts, in_bin=lambda size: np.ones(len(size), bool)):
    """Metrics at the score threshold for the objects whose size is in the bin: matched pairs and missed objects by
    the true size, false detections by their own size (as COCO does), counts per photo of the objects in the bin."""
    n_classes = len(CLASS_NAMES)
    found = objects["found"] & in_bin(objects["size"])
    missed = ~objects["found"] & in_bin(objects["size"])
    tp, fn = int(found.sum()), int(missed.sum())
    fp = int(in_bin(unmatched_pred_size).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    results = {"n_objects": tp + fn, "det_precision": precision, "det_recall": recall, "det_f1": f1(precision, recall),
               "det_tp": tp, "det_fp": fp, "det_fn": fn}

    confusion = np.zeros((n_classes, n_classes), dtype=int)  # rows: true class, columns: predicted class
    np.add.at(confusion, (objects["true_label"][found] - 1, objects["pred_label"][found] - 1), 1)
    results["cls_confusion"] = confusion.tolist()
    results["cls_accuracy"] = float(np.trace(confusion) / confusion.sum()) if confusion.sum() else float("nan")
    class_f1 = []
    for c, name in enumerate(CLASS_NAMES):
        if confusion[c, :].sum() == 0 and confusion[:, c].sum() == 0:  # the class is not in this group of objects
            results[f"cls_precision_{name}"] = results[f"cls_recall_{name}"] = results[f"cls_f1_{name}"] = float("nan")
            continue
        cls_precision = confusion[c, c] / confusion[:, c].sum() if confusion[:, c].sum() else 0.0
        cls_recall = confusion[c, c] / confusion[c, :].sum() if confusion[c, :].sum() else 0.0
        class_f1.append(f1(cls_precision, cls_recall))
        results[f"cls_precision_{name}"], results[f"cls_recall_{name}"] = float(cls_precision), float(cls_recall)
        results[f"cls_f1_{name}"] = class_f1[-1]
    results["cls_macro_f1"] = float(np.mean(class_f1)) if class_f1 else float("nan")

    if found.any():
        err, err_norm = objects["kpt_err"][found], objects["kpt_err_norm"][found]
        results.update(kpt_err_px=float(err.mean()), kpt_err_norm=float(err_norm.mean()),
                       kpt_pck_05=float((err_norm < 0.05).mean()), kpt_pck_10=float((err_norm < 0.1).mean()),
                       kpt_err_norm_per_kpt=err_norm.mean(axis=0).tolist(),
                       kpt_pck_10_per_kpt=(err_norm < 0.1).mean(axis=0).tolist())
        for name in ("length", "width", "mass"):
            pred, true = objects[f"{name}_pred"][found], objects[f"{name}_true"][found]
            relative = (pred - true) / np.maximum(np.abs(true), 1e-9)
            results[f"{name}_mape"] = float(np.abs(relative).mean())
            results[f"{name}_mdape"] = float(np.median(np.abs(relative)))
            results[f"{name}_bias"] = float(relative.mean())

    pred_counts, true_counts = image_counts["pred"], image_counts["true"]  # (photos, classes, size bins + all)
    bin_index = image_counts["bin"]
    count_err = pred_counts[:, :, bin_index] - true_counts[:, :, bin_index]
    results["count_mae"] = float(np.abs(count_err.sum(axis=1)).mean())
    results["count_bias"] = float(count_err.sum(axis=1).mean())
    for c, name in enumerate(CLASS_NAMES):
        results[f"count_mae_{name}"] = float(np.abs(count_err[:, c]).mean())
    return results


def evaluate(predictions, targets, score_thresh, iou_thresh=0.5):
    """All metrics for all objects (no suffix) and for each object size in SIZE_BINS (suffix _small, _medium, _large).
    AP over the whole precision-recall curve, everything else at the operating point of the app
    (scores >= score_thresh). Detections are matched to objects once, on the whole photo."""
    predictions = [to_numpy(p) for p in predictions]
    targets = [to_numpy(t) for t in targets]
    results = {}
    results["det_ap"], results["det_ap50"], _, ap_per_size, ap50_per_size = box_ap(predictions, targets,
                                                                                    class_agnostic=True)
    for size, ap, ap50 in zip(SIZE_BINS, ap_per_size, ap50_per_size):
        results[f"det_ap_{size}"], results[f"det_ap50_{size}"] = ap, ap50

    n_classes, n_bins = len(CLASS_NAMES), len(SIZE_BINS)
    bin_of = lambda size: np.digitize(size, [lo for lo, _ in list(SIZE_BINS.values())[1:]])  # index in SIZE_BINS
    columns = ("size", "found", "true_label", "pred_label", "kpt_err", "kpt_err_norm",
               "length_true", "length_pred", "width_true", "width_pred", "mass_true", "mass_pred")
    objects = {key: [] for key in columns}
    unmatched_pred_size = []
    counts = {"pred": [], "true": []}  # per photo: (classes, size bins + all)
    for prediction, target in zip(predictions, targets):
        keep = prediction["scores"] >= score_thresh
        prediction = {key: val[keep] for key, val in prediction.items()}
        pred_idx, target_idx = match(prediction, target, iou_thresh)
        pred_labels, true_labels = prediction["labels"].astype(int), target["labels"].astype(int)
        n = len(true_labels)

        size = box_size(target["boxes"])
        found = np.zeros(n, dtype=bool)
        found[target_idx] = True
        pred_label = np.zeros(n, dtype=int)
        pred_label[target_idx] = pred_labels[pred_idx]
        kpt_err, kpt_err_norm = np.full((n, cfg.KEYPOINTS), np.nan), np.full((n, cfg.KEYPOINTS), np.nan)
        dims = {key: np.full(n, np.nan) for key in columns[6:]}
        if len(pred_idx):
            pred_kpts = prediction["keypoints"][pred_idx, :, :2].astype(np.float64)
            true_kpts = target["keypoints"][target_idx, :, :2].astype(np.float64)
            boxes = target["boxes"][target_idx].astype(np.float64)
            diagonal = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            kpt_err[target_idx] = np.linalg.norm(pred_kpts - true_kpts, axis=2)
            kpt_err_norm[target_idx] = kpt_err[target_idx] / np.maximum(diagonal[:, None], 1e-9)
            for kind, kpts in (("true", true_kpts), ("pred", pred_kpts)):
                length, width = body_size(kpts)
                dims[f"length_{kind}"][target_idx], dims[f"width_{kind}"][target_idx] = length, width
                # the true class for both, to isolate the geometry from the classification
                dims[f"mass_{kind}"][target_idx] = biomass(length, width, true_labels[target_idx])
        for key, value in (("size", size), ("found", found), ("true_label", true_labels), ("pred_label", pred_label),
                           ("kpt_err", kpt_err), ("kpt_err_norm", kpt_err_norm), *dims.items()):
            objects[key].append(value)

        unmatched = np.setdiff1d(np.arange(len(pred_labels)), pred_idx)
        pred_size = box_size(prediction["boxes"])
        unmatched_pred_size.append(pred_size[unmatched])
        for kind, labels, sizes in (("pred", pred_labels, pred_size), ("true", true_labels, size)):
            image = np.zeros((n_classes, n_bins + 1), dtype=int)
            np.add.at(image, (labels - 1, bin_of(sizes)), 1)
            image[:, n_bins] = image[:, :n_bins].sum(axis=1)
            counts[kind].append(image)

    objects = {key: np.concatenate(val) for key, val in objects.items()}
    unmatched_pred_size = np.concatenate(unmatched_pred_size)
    counts = {key: np.stack(val) for key, val in counts.items()}

    results.update(operating_point_metrics(objects, unmatched_pred_size, dict(counts, bin=n_bins)))
    for b, (name, (lo, hi)) in enumerate(SIZE_BINS.items()):
        size_results = operating_point_metrics(objects, unmatched_pred_size, dict(counts, bin=b),
                                               in_bin=lambda s, lo=lo, hi=hi: (s >= lo) & (s < hi))
        results.update({f"{key}_{name}": val for key, val in size_results.items()})
    return results


def report(results):
    """Readable summary of evaluate(): one column for all objects and one for each object size."""
    nan = float("nan")
    groups = {"all": ""} | {f"{name} [{lo}, {hi})": f"_{name}" for name, (lo, hi) in SIZE_BINS.items()}
    rows = [("objects", "n_objects", "{:.0f}"),
            ("detection AP (no classes)", "det_ap", "{:.4f}"), ("detection AP50", "det_ap50", "{:.4f}"),
            ("detection precision", "det_precision", "{:.4f}"), ("detection recall", "det_recall", "{:.4f}"),
            ("detection F1", "det_f1", "{:.4f}"), ("TP / FP / FN", None, None),
            ("class accuracy", "cls_accuracy", "{:.4f}"), ("class macro F1", "cls_macro_f1", "{:.4f}"),
            *[(f"class F1 {n}", f"cls_f1_{n}", "{:.4f}") for n in CLASS_NAMES],
            ("keypoint error px", "kpt_err_px", "{:.2f}"), ("keypoint error / diagonal", "kpt_err_norm", "{:.4f}"),
            ("PCK@0.05", "kpt_pck_05", "{:.4f}"), ("PCK@0.1", "kpt_pck_10", "{:.4f}"),
            *[(f"{q} relative error {s}", f"{q}_{k}", "{:+.3f}" if k == "bias" else "{:.3f}")
              for q in ("length", "width", "mass") for k, s in (("mape", "mean"), ("mdape", "median"), ("bias", "bias"))],
            ("count per photo MAE", "count_mae", "{:.2f}"), ("count per photo bias", "count_bias", "{:+.2f}"),
            *[(f"count MAE {n}", f"count_mae_{n}", "{:.2f}") for n in CLASS_NAMES]]
    width = max(len(name) for name, *_ in rows) + 2
    lines = ["".ljust(width) + "".join(group.rjust(18) for group in groups)]
    for name, key, fmt in rows:
        if key is None:  # TP / FP / FN
            cells = ["{}/{}/{}".format(*(results.get(f"det_{k}{s}", "-") for k in ("tp", "fp", "fn")))
                     for s in groups.values()]
        else:
            cells = [fmt.format(results.get(key + s, nan)) if results.get(key + s) is not None else "-"
                     for s in groups.values()]
        lines.append(name.ljust(width) + "".join(cell.rjust(18) for cell in cells))
    lines.append("confusion matrix (all; rows true, columns predicted: " + ", ".join(CLASS_NAMES) + "): "
                 + str(results.get("cls_confusion")))
    lines.append("keypoint error / diagonal per keypoint (all): "
                 + str([round(v, 4) for v in results.get("kpt_err_norm_per_kpt", [])]))
    return "\n".join(lines)
