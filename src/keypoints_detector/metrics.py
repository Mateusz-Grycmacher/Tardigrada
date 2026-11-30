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
    the AP@[.5:.95] of each class and of each object size in SIZE_BINS (-1 when there are no objects)."""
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
        return 0.0, 0.0, [0.0] * len(class_ids), [0.0] * len(SIZE_BINS)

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
            [mean(precision[..., a]) for a in range(1, len(SIZE_BINS) + 1)])


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def evaluate(predictions, targets, score_thresh, iou_thresh=0.5):
    """Detection AP over all scores; everything else at the operating point of the app (scores >= score_thresh)."""
    predictions = [to_numpy(p) for p in predictions]
    targets = [to_numpy(t) for t in targets]
    results = {}
    results["det_ap"], results["det_ap50"], _, ap_per_size = box_ap(predictions, targets, class_agnostic=True)
    for size, ap in zip(SIZE_BINS, ap_per_size):
        results[f"det_ap_{size}"] = ap

    n_classes = len(CLASS_NAMES)
    confusion = np.zeros((n_classes, n_classes), dtype=int)  # rows: true class, columns: predicted class
    tp = fp = fn = 0
    kpt_err, kpt_err_norm, sizes_true, sizes_pred, size_labels = [], [], [], [], []
    count_err, count_err_class = [], []
    gt_size, gt_found, matched_size, matched_correct = [], [], [], []  # for the metrics per object size
    for prediction, target in zip(predictions, targets):
        keep = prediction["scores"] >= score_thresh
        prediction = {key: val[keep] for key, val in prediction.items()}
        pred_idx, target_idx = match(prediction, target, iou_thresh)
        tp += len(pred_idx)
        fp += len(prediction["boxes"]) - len(pred_idx)
        fn += len(target["boxes"]) - len(target_idx)

        pred_labels, true_labels = prediction["labels"].astype(int), target["labels"].astype(int)
        np.add.at(confusion, (true_labels[target_idx] - 1, pred_labels[pred_idx] - 1), 1)
        boxes = target["boxes"].reshape(-1, 4).astype(np.float64)
        size = np.sqrt(np.abs((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        found = np.zeros(len(size), dtype=bool)
        found[target_idx] = True
        gt_size.append(size)
        gt_found.append(found)
        matched_size.append(size[target_idx])
        matched_correct.append(true_labels[target_idx] == pred_labels[pred_idx])
        count_err.append(len(prediction["boxes"]) - len(target["boxes"]))
        count_err_class.append([np.sum(pred_labels == c) - np.sum(true_labels == c) for c in range(1, n_classes + 1)])

        if len(pred_idx):
            pred_kpts = prediction["keypoints"][pred_idx, :, :2].astype(np.float64)
            true_kpts = target["keypoints"][target_idx, :, :2].astype(np.float64)
            boxes = target["boxes"][target_idx].astype(np.float64)
            diagonal = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            err = np.linalg.norm(pred_kpts - true_kpts, axis=2)  # (matches, keypoints)
            kpt_err.append(err)
            kpt_err_norm.append(err / np.maximum(diagonal[:, None], 1e-9))
            sizes_pred.append(np.stack(body_size(pred_kpts), axis=1))
            sizes_true.append(np.stack(body_size(true_kpts), axis=1))
            size_labels.append(true_labels[target_idx])  # the true class, to isolate the geometry

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    results.update(det_precision=precision, det_recall=recall, det_f1=f1(precision, recall),
                   det_tp=tp, det_fp=fp, det_fn=fn)

    results["cls_confusion"] = confusion.tolist()
    results["cls_accuracy"] = float(np.trace(confusion) / confusion.sum()) if confusion.sum() else 0.0
    class_f1 = []
    for c, name in enumerate(CLASS_NAMES):
        cls_precision = confusion[c, c] / confusion[:, c].sum() if confusion[:, c].sum() else 0.0
        cls_recall = confusion[c, c] / confusion[c, :].sum() if confusion[c, :].sum() else 0.0
        class_f1.append(f1(cls_precision, cls_recall))
        results[f"cls_precision_{name}"], results[f"cls_recall_{name}"] = float(cls_precision), float(cls_recall)
        results[f"cls_f1_{name}"] = class_f1[-1]
    results["cls_macro_f1"] = float(np.mean(class_f1))

    if kpt_err:
        err, err_norm = np.concatenate(kpt_err), np.concatenate(kpt_err_norm)
        results.update(kpt_err_px=float(err.mean()), kpt_err_norm=float(err_norm.mean()),
                       kpt_pck_05=float((err_norm < 0.05).mean()), kpt_pck_10=float((err_norm < 0.1).mean()),
                       kpt_err_norm_per_kpt=err_norm.mean(axis=0).tolist(),
                       kpt_pck_10_per_kpt=(err_norm < 0.1).mean(axis=0).tolist())
        true, pred, labels = np.concatenate(sizes_true), np.concatenate(sizes_pred), np.concatenate(size_labels)
        mass_true, mass_pred = biomass(*true.T, labels), biomass(*pred.T, labels)
        ape = lambda p, t: np.abs(p - t) / np.maximum(np.abs(t), 1e-9)
        for name, p, t in (("length", pred[:, 0], true[:, 0]), ("width", pred[:, 1], true[:, 1]),
                           ("mass", mass_pred, mass_true)):
            results[f"{name}_mape"] = float(ape(p, t).mean())
            results[f"{name}_mdape"] = float(np.median(ape(p, t)))
            results[f"{name}_bias"] = float(np.mean((p - t) / np.maximum(np.abs(t), 1e-9)))

    # does the quality depend on the size of the object (sqrt of the true box area)?
    gt_size, gt_found = np.concatenate(gt_size), np.concatenate(gt_found)
    matched_size, matched_correct = np.concatenate(matched_size), np.concatenate(matched_correct)
    if kpt_err:
        err_norm_obj = err_norm.mean(axis=1)
        length_ape = ape(pred[:, 0], true[:, 0])
    for name, (lo, hi) in SIZE_BINS.items():
        in_bin, matched_in_bin = (gt_size >= lo) & (gt_size < hi), (matched_size >= lo) & (matched_size < hi)
        results[f"n_objects_{name}"] = int(in_bin.sum())
        results[f"det_recall_{name}"] = float(gt_found[in_bin].mean()) if in_bin.any() else -1.0
        results[f"cls_accuracy_{name}"] = float(matched_correct[matched_in_bin].mean()) if matched_in_bin.any() else -1.0
        if kpt_err and matched_in_bin.any():
            results[f"kpt_err_norm_{name}"] = float(err_norm_obj[matched_in_bin].mean())
            results[f"length_mdape_{name}"] = float(np.median(length_ape[matched_in_bin]))

    results["count_mae"] = float(np.mean(np.abs(count_err)))
    results["count_bias"] = float(np.mean(count_err))
    for c, name in enumerate(CLASS_NAMES):
        results[f"count_mae_{name}"] = float(np.mean(np.abs(np.asarray(count_err_class)[:, c])))
    return results


def report(results):
    """Readable summary of evaluate()."""
    get = lambda key: results.get(key, float("nan"))
    lines = [
        f"Detection (class-agnostic): AP50 {get('det_ap50'):.4f}, AP {get('det_ap'):.4f} | at the threshold: "
        f"precision {get('det_precision'):.4f}, recall {get('det_recall'):.4f}, F1 {get('det_f1'):.4f} "
        f"(TP {get('det_tp')}, FP {get('det_fp')}, FN {get('det_fn')})",
        f"Classification of the matched objects: accuracy {get('cls_accuracy'):.4f}, "
        f"macro F1 {get('cls_macro_f1'):.4f}, F1 " + ", ".join(f"{n} {get(f'cls_f1_{n}'):.4f}" for n in CLASS_NAMES),
        "  confusion (rows true, columns predicted: " + ", ".join(CLASS_NAMES) + "): " + str(get("cls_confusion")),
        f"Keypoints: error {get('kpt_err_px'):.2f} px, {get('kpt_err_norm'):.4f} of the box diagonal, "
        f"PCK@0.05 {get('kpt_pck_05'):.4f}, PCK@0.1 {get('kpt_pck_10'):.4f}",
        "  error per keypoint (diagonal): " + str([round(v, 4) for v in results.get("kpt_err_norm_per_kpt", [])]),
        f"Size (relative error, mean / median / bias): length {get('length_mape'):.3f} / {get('length_mdape'):.3f} / "
        f"{get('length_bias'):+.3f}, width {get('width_mape'):.3f} / {get('width_mdape'):.3f} / "
        f"{get('width_bias'):+.3f}, biomass {get('mass_mape'):.3f} / {get('mass_mdape'):.3f} / {get('mass_bias'):+.3f}",
        f"Count per image: MAE {get('count_mae'):.2f}, bias {get('count_bias'):+.2f}, MAE "
        + ", ".join(f"{n} {get(f'count_mae_{n}'):.2f}" for n in CLASS_NAMES),
        "Per object size (sqrt of the box area in px): size | objects | detection AP | recall | class accuracy | "
        "keypoint error (diagonal) | length median error",
    ]
    for name, (lo, hi) in SIZE_BINS.items():
        lines.append(f"  {name} [{lo}, {hi}) | {get(f'n_objects_{name}')} | {get(f'det_ap_{name}'):.4f} | "
                     f"{get(f'det_recall_{name}'):.4f} | {get(f'cls_accuracy_{name}'):.4f} | "
                     f"{get(f'kpt_err_norm_{name}'):.4f} | {get(f'length_mdape_{name}'):.3f}")
    return "\n".join(lines)
