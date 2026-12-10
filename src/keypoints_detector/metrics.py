"""Model-agnostic evaluation of the keypoint models (Keypoint R-CNN, YOLO, YOLO + HRNet), split into what can go
wrong separately: detection (class-agnostic), classification of the detected objects, keypoint localisation
(including where the width is measured), the body size and biomass computed from the keypoints exactly as the app
does (morphometry.py), and the number of objects per image; for all objects and per object size and crowding.

predictions / targets: one dict per image with "boxes" (N, 4) xyxy, "labels" (N,) as in
cfg.INSTANCE_CATEGORY_NAMES (the classes the models learn, eutar / heter; 0 is the background; the labels of the app
and of the annotations are converted with cfg.to_training_labels), "keypoints" (N, K, >=2) and, for predictions, "scores" (N,).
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
from keypoints_detector.morphometry import biomass, calc_dimensions, spline_points

CLASS_NAMES = cfg.INSTANCE_CATEGORY_NAMES[1:]
# keypoints along the body axis (head to the end) and the two width points (right, left), as in estimate_biomass.py
LENGTH_KPTS = slice(0, cfg.KEYPOINTS - 2)
WIDTH_KPTS = slice(cfg.KEYPOINTS - 2, cfg.KEYPOINTS)
# object size = sqrt(box area) in pixels of the original photo; in the dataset about a quarter of the objects is
# below 75 px and a quarter above 150 px. Fixed edges, so the results of different runs and models can be compared.
SIZE_BINS = {"small": (0, 75), "medium": (75, 150), "large": (150, float("inf"))}
# crowding = the highest IoU of the box with another object's box: (lo, hi]. Objects that touch or overlap
# (about 40 % of the dataset) may get keypoints of their neighbours, especially with crops (top-down models).
CROWDING_BINS = {"isolated": (-1.0, 0.0), "touching": (0.0, 0.1), "overlapping": (0.1, 1.0)}
GROUPS = {**{name: ("size", *edges) for name, edges in SIZE_BINS.items()},
          **{name: ("crowd", *edges) for name, edges in CROWDING_BINS.items()}}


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
        targets.append({"boxes": boxes, "labels": cfg.to_training_labels([a["category_id"] for a in anns]).astype(int),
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
    """sqrt of the box area: the object size used by the size groups."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.sqrt(np.abs((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))


def max_iou(boxes, other_boxes, same_set=False):
    """Highest IoU of each box with the other boxes (crowding of the objects)."""
    if len(boxes) == 0 or len(other_boxes) == 0:
        return np.zeros(len(boxes))
    iou = box_iou(torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4)),
                  torch.as_tensor(np.asarray(other_boxes, dtype=np.float32).reshape(-1, 4))).numpy()
    if same_set:
        np.fill_diagonal(iou, 0)
    return iou.max(axis=1)


def body_measurements(keypoints, boxes, method="quadratic"):
    """Length and width in pixels and the spline points of each object, as the app computes them
    (estimate_biomass.calculate_mass: spline through the axis keypoints, the box corners if it can't be fitted;
    NaN where the app skips the object)."""
    lengths, widths, splines = [], [], []
    for kpts, box in zip(keypoints, boxes):
        try:
            pts = spline_points(kpts, method=method)
        except Exception:
            pts = np.asarray(box, dtype=np.float64).reshape(2, 2)
        length, width = calc_dimensions(pts, kpts[WIDTH_KPTS, :2], 1.0)
        valid = np.isfinite(length) and np.isfinite(width) and width > 0
        lengths.append(length if valid else np.nan)
        widths.append(width if valid else np.nan)
        splines.append(pts)
    return np.asarray(lengths, dtype=np.float64), np.asarray(widths, dtype=np.float64), splines


def axis_position(polyline, point):
    """Position of the projection of a point on a polyline (fraction of its length) and the unit tangent there."""
    a, b = polyline[:-1], polyline[1:]
    seg = b - a
    seg_len = np.linalg.norm(seg, axis=1)
    t = np.clip(np.einsum("ij,ij->i", point - a, seg) / np.maximum(seg_len ** 2, 1e-12), 0, 1)
    nearest = int(np.argmin(np.linalg.norm(a + t[:, None] * seg - point, axis=1)))
    cumulative = np.concatenate([[0], np.cumsum(seg_len)])
    position = (cumulative[nearest] + t[nearest] * seg_len[nearest]) / max(cumulative[-1], 1e-12)
    return position, seg[nearest] / max(seg_len[nearest], 1e-12)


def width_point_errors(true_kpts, pred_kpts, true_spline, true_length):
    """Errors of the width points relative to the body length: along the body axis (is the width measured at the
    same place, behind the third pair of legs), across it (the width itself), and of the position of the width
    centre along the axis."""
    true_w, pred_w = true_kpts[WIDTH_KPTS, :2], pred_kpts[WIDTH_KPTS, :2]
    true_pos, tangent = axis_position(true_spline, true_w.mean(axis=0))
    pred_pos, _ = axis_position(true_spline, pred_w.mean(axis=0))
    normal = np.array([-tangent[1], tangent[0]])
    diff = pred_w - true_w
    length = max(true_length, 1e-9)
    return (np.abs(diff @ tangent).mean() / length, np.abs(diff @ normal).mean() / length, abs(pred_pos - true_pos))


# keypoint order of an axis read from the other end: the axis reversed and the width points swapped
REVERSED = [*range(cfg.KEYPOINTS - 3, -1, -1), cfg.KEYPOINTS - 1, cfg.KEYPOINTS - 2]


def axis_order(true_spline, pred_kpts):
    """0: the predicted axis keypoints lie along the true axis in their order, 1: in the reversed order (head and end
    swapped; the length is the same), 2: mixed (some of them swapped; the spline zigzags unless
    morphometry.order_axis_points fixes it). Positions: projections on the true spline."""
    positions = np.array([axis_position(true_spline, p)[0] for p in pred_kpts[LENGTH_KPTS, :2]])
    steps = np.diff(positions)
    return 0 if (steps > 0).all() else 1 if (steps < 0).all() else 2


def group_masks(size, crowd):
    """Membership of objects in each group of GROUPS: [lo, hi) of the size, (lo, hi] of the crowding."""
    masks = {}
    for name, (field, lo, hi) in GROUPS.items():
        masks[name] = (size >= lo) & (size < hi) if field == "size" else (crowd > lo) & (crowd <= hi)
    return masks


def operating_point_metrics(objects, false_detections, counts, group=None):
    """Metrics at the score threshold of all objects (group None) or of one group: matched pairs and missed objects
    by the true object, false detections by their own box (as COCO does), counts per photo of the group."""
    n_classes = len(CLASS_NAMES)
    in_group = objects["groups"][group] if group else np.ones(len(objects["found"]), dtype=bool)
    fp_in_group = false_detections["groups"][group] if group else np.ones(len(false_detections["size"]), bool)
    found, missed = objects["found"] & in_group, ~objects["found"] & in_group
    tp, fn, fp = int(found.sum()), int(missed.sum()), int(fp_in_group.sum())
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
        if confusion[c, :].sum() == 0 and confusion[:, c].sum() == 0:  # the class is not in this group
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
                       kpt_pck_10_per_kpt=(err_norm < 0.1).mean(axis=0).tolist(),
                       width_along_err=float(np.nanmean(objects["width_along"][found])),
                       width_across_err=float(np.nanmean(objects["width_across"][found])),
                       width_position_err=float(np.nanmean(objects["width_position"][found])),
                       kpt_err_norm_unordered=float(np.nanmean(objects["kpt_err_norm_unordered"][found])),
                       axis_reversed_rate=float(np.mean(objects["axis_order"][found] == 1)),
                       axis_mixed_rate=float(np.mean(objects["axis_order"][found] == 2)))
        for name in ("length", "width", "mass"):
            pred, true = objects[f"{name}_pred"][found], objects[f"{name}_true"][found]
            relative = (pred - true) / np.abs(true)
            relative = relative[np.isfinite(relative)]  # objects the app skips (no valid size) are left out
            if len(relative):
                results[f"{name}_mape"] = float(np.abs(relative).mean())
                results[f"{name}_mdape"] = float(np.median(np.abs(relative)))
                results[f"{name}_bias"] = float(relative.mean())

    column = list(GROUPS).index(group) if group else len(GROUPS)
    count_err = counts["pred"][:, :, column] - counts["true"][:, :, column]  # (photos, classes)
    results["count_mae"] = float(np.abs(count_err.sum(axis=1)).mean())
    results["count_bias"] = float(count_err.sum(axis=1).mean())
    for c, name in enumerate(CLASS_NAMES):
        results[f"count_mae_{name}"] = float(np.abs(count_err[:, c]).mean())
    return results


def evaluate(predictions, targets, score_thresh, iou_thresh=0.5, spline_method="quadratic", return_objects=False):
    """All metrics for all objects (no suffix) and for each group of GROUPS (suffix _small, ..., _overlapping).
    Box AP over the whole precision-recall curve (all objects and the size groups), everything else at the
    operating point of the app (scores >= score_thresh). Detections are matched to objects once, on the whole photo.
    Length, width and biomass are computed as in the app (spline_method as its curve fit algorithm), with the true
    class, to keep the geometry apart from the classification. return_objects: also the values of each object
    (found, classes, sizes...), with the annotation class of a target's "fine_labels" (indices of
    cfg.ANNOTATION_CLASSES; -1 without them), for the metrics per annotation class (evaluate_sets.py)."""
    predictions = [to_numpy(p) for p in predictions]
    targets = [to_numpy(t) for t in targets]
    results = {}
    results["det_ap"], results["det_ap50"], _, ap_per_size, ap50_per_size = box_ap(predictions, targets,
                                                                                    class_agnostic=True)
    for size, ap, ap50 in zip(SIZE_BINS, ap_per_size, ap50_per_size):
        results[f"det_ap_{size}"], results[f"det_ap50_{size}"] = ap, ap50

    n_classes, heter = len(CLASS_NAMES), cfg.INSTANCE_CATEGORY_NAMES.index("heter")
    per_object = defaultdict(list)
    false_size, false_crowd = [], []
    counts = {"pred": [], "true": []}  # per photo: (classes, groups + all)
    for prediction, target in zip(predictions, targets):
        keep = prediction["scores"] >= score_thresh
        prediction = {key: val[keep] for key, val in prediction.items()}
        pred_idx, target_idx = match(prediction, target, iou_thresh)
        pred_labels, true_labels = prediction["labels"].astype(int), target["labels"].astype(int)
        n = len(true_labels)

        size, crowd = box_size(target["boxes"]), max_iou(target["boxes"], target["boxes"], same_set=True)
        found = np.zeros(n, dtype=bool)
        found[target_idx] = True
        pred_label = np.zeros(n, dtype=int)
        pred_label[target_idx] = pred_labels[pred_idx]
        values = {key: np.full(n, np.nan) for key in ("length_true", "length_pred", "width_true", "width_pred",
                                                      "mass_true", "mass_pred", "width_along", "width_across",
                                                      "width_position", "axis_order", "kpt_err_norm_unordered")}
        kpt_err, kpt_err_norm = np.full((n, cfg.KEYPOINTS), np.nan), np.full((n, cfg.KEYPOINTS), np.nan)
        if len(pred_idx):
            pred_kpts = prediction["keypoints"][pred_idx, :, :2].astype(np.float64)
            true_kpts = target["keypoints"][target_idx, :, :2].astype(np.float64)
            true_boxes = target["boxes"][target_idx].astype(np.float64)
            diagonal = np.hypot(true_boxes[:, 2] - true_boxes[:, 0], true_boxes[:, 3] - true_boxes[:, 1])
            kpt_err[target_idx] = np.linalg.norm(pred_kpts - true_kpts, axis=2)
            kpt_err_norm[target_idx] = kpt_err[target_idx] / np.maximum(diagonal[:, None], 1e-9)
            true_length, true_width, true_splines = body_measurements(true_kpts, true_boxes, spline_method)
            pred_length, pred_width, _ = body_measurements(pred_kpts, prediction["boxes"][pred_idx], spline_method)
            is_heter = true_labels[target_idx] == heter
            for kind, length, width in (("true", true_length, true_width), ("pred", pred_length, pred_width)):
                values[f"length_{kind}"][target_idx], values[f"width_{kind}"][target_idx] = length, width
                values[f"mass_{kind}"][target_idx] = biomass(length, width, is_heter)
            reversed_err = np.linalg.norm(pred_kpts[:, REVERSED] - true_kpts, axis=2) / diagonal[:, None]
            values["kpt_err_norm_unordered"][target_idx] = np.minimum(kpt_err_norm[target_idx].mean(axis=1),
                                                                      reversed_err.mean(axis=1))
            for i, t in enumerate(target_idx):
                (values["width_along"][t], values["width_across"][t],
                 values["width_position"][t]) = width_point_errors(true_kpts[i], pred_kpts[i], true_splines[i],
                                                                   true_length[i])
                values["axis_order"][t] = axis_order(true_splines[i], pred_kpts[i])
        fine = np.asarray(target.get("fine_labels", np.full(n, -1)), dtype=int)
        for key, value in (("size", size), ("crowd", crowd), ("found", found), ("true_label", true_labels),
                           ("fine_label", fine),
                           ("pred_label", pred_label), ("kpt_err", kpt_err), ("kpt_err_norm", kpt_err_norm),
                           *values.items()):
            per_object[key].append(value)

        unmatched = np.setdiff1d(np.arange(len(pred_labels)), pred_idx)
        # crowding of a detection among the other detections, as of an object among the other objects
        pred_size = box_size(prediction["boxes"])
        pred_crowd = max_iou(prediction["boxes"], prediction["boxes"], same_set=True)
        false_size.append(pred_size[unmatched])
        false_crowd.append(pred_crowd[unmatched])
        for kind, labels, sizes, crowding in (("pred", pred_labels, pred_size, pred_crowd),
                                              ("true", true_labels, size, crowd)):
            image = np.zeros((n_classes, len(GROUPS) + 1), dtype=int)
            for column, mask in enumerate(group_masks(sizes, crowding).values()):
                np.add.at(image[:, column], labels[mask] - 1, 1)
            np.add.at(image[:, -1], labels - 1, 1)
            counts[kind].append(image)

    objects = {key: np.concatenate(val) for key, val in per_object.items()}
    objects["groups"] = group_masks(objects["size"], objects["crowd"])
    false_detections = {"size": np.concatenate(false_size), "crowd": np.concatenate(false_crowd)}
    false_detections["groups"] = group_masks(false_detections["size"], false_detections["crowd"])
    counts = {key: np.stack(val) for key, val in counts.items()}

    results.update(operating_point_metrics(objects, false_detections, counts))
    for group in GROUPS:
        results.update({f"{key}_{group}": val for key, val in
                        operating_point_metrics(objects, false_detections, counts, group).items()})
    return (results, objects) if return_objects else results


def report(results):
    """Readable summary of evaluate(): one column for all objects and one for each group (size, crowding)."""
    nan = float("nan")
    groups = {"all": ""} | {name: f"_{name}" for name in GROUPS}
    rows = [("objects", "n_objects", "{:.0f}"),
            ("detection AP (no classes)", "det_ap", "{:.4f}"), ("detection AP50", "det_ap50", "{:.4f}"),
            ("detection precision", "det_precision", "{:.4f}"), ("detection recall", "det_recall", "{:.4f}"),
            ("detection F1", "det_f1", "{:.4f}"), ("TP / FP / FN", None, None),
            ("class accuracy", "cls_accuracy", "{:.4f}"), ("class macro F1", "cls_macro_f1", "{:.4f}"),
            *[(f"class F1 {n}", f"cls_f1_{n}", "{:.4f}") for n in CLASS_NAMES],
            ("keypoint error px", "kpt_err_px", "{:.2f}"), ("keypoint error / diagonal", "kpt_err_norm", "{:.4f}"),
            ("PCK@0.05", "kpt_pck_05", "{:.4f}"), ("PCK@0.1", "kpt_pck_10", "{:.4f}"),
            ("keypoint error, either axis end", "kpt_err_norm_unordered", "{:.4f}"),
            ("axis reversed (head <-> end)", "axis_reversed_rate", "{:.4f}"),
            ("axis keypoints mixed", "axis_mixed_rate", "{:.4f}"),
            ("width points along axis / L", "width_along_err", "{:.4f}"),
            ("width points across axis / L", "width_across_err", "{:.4f}"),
            ("width position along axis / L", "width_position_err", "{:.4f}"),
            *[(f"{q} relative error {s}", f"{q}_{k}", "{:+.3f}" if k == "bias" else "{:.3f}")
              for q in ("length", "width", "mass") for k, s in (("mape", "mean"), ("mdape", "median"), ("bias", "bias"))],
            ("count per photo MAE", "count_mae", "{:.2f}"), ("count per photo bias", "count_bias", "{:+.2f}"),
            *[(f"count MAE {n}", f"count_mae_{n}", "{:.2f}") for n in CLASS_NAMES]]
    width = max(len(name) for name, *_ in rows) + 2
    lines = ["".ljust(width) + "".join(group.rjust(14) for group in groups)]
    for name, key, fmt in rows:
        if key is None:  # TP / FP / FN
            cells = ["{}/{}/{}".format(*(results.get(f"det_{k}{s}", "-") for k in ("tp", "fp", "fn")))
                     for s in groups.values()]
        else:
            cells = [fmt.format(results[key + s]) if key + s in results else "-" for s in groups.values()]
        lines.append(name.ljust(width) + "".join(cell.rjust(14) for cell in cells))
    lines.append("groups: " + ", ".join(f"{name} {'sqrt(box area)' if field == 'size' else 'max IoU with another object'}"
                                        f" {'[' if field == 'size' else '('}{lo}, {hi}{')' if field == 'size' else ']'}"
                                        for name, (field, lo, hi) in GROUPS.items()))
    lines.append("confusion matrix (all; rows true, columns predicted: " + ", ".join(CLASS_NAMES) + "): "
                 + str(results.get("cls_confusion")))
    lines.append("keypoint error / diagonal per keypoint (all): "
                 + str([round(v, 4) for v in results.get("kpt_err_norm_per_kpt", [])]))
    return "\n".join(lines)
