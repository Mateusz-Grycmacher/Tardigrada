import contextlib
import io
import logging
import os
import random
from collections import OrderedDict

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

seed = 123
np.random.seed(seed)


def tensor2rgb(img):
    img = (img[0].numpy() * 255).astype(np.uint8)
    img = np.swapaxes(img, 0, 1)
    return np.swapaxes(img, 1, 2)


def calc_dist(pt1, pt2, tensor=False):
    if tensor:
        return torch.sqrt(torch.sum(torch.square(pt1 - pt2)))

    return np.sqrt(np.sum(np.square(pt1 - pt2)))


def calc_dimensions(length_pts, width_pts, scale_ratio, tensor=False):
    if not tensor:
        width_pts = np.asarray(width_pts, dtype=np.float64)

    right, left = width_pts
    width = calc_dist(left, right, tensor=tensor) * scale_ratio
    len_parts = [calc_dist(length_pts[i], length_pts[i + 1], tensor=tensor) for i in range(len(length_pts) - 1)]

    if tensor:
        length = torch.sum(torch.tensor(len_parts)) * scale_ratio
    else:
        length = np.sum(np.asarray(len_parts)) * scale_ratio

    return length, width


def assign_prediction2ground_truth(pred_bboxes, targets_bboxes, iou_thresh=0.5):
    out = torch.full((targets_bboxes.shape[0],), -1, dtype=torch.long)
    ious = box_iou(pred_bboxes, targets_bboxes)

    for i in range(targets_bboxes.shape[0]):
        max_arg = torch.argmax(ious)
        row = (torch.div(max_arg, targets_bboxes.shape[0], rounding_mode='floor')).item()
        col = (max_arg - (row * targets_bboxes.shape[0])).item()

        if ious[row, col].item() > iou_thresh:
            out[col] = row

        ious[row, :] = 0
        ious[:, col] = 0

    return out


def get_assigned_data(prediction, target):
    idx = assign_prediction2ground_truth(prediction["boxes"], target["boxes"])

    prediction_assigned = {
        "keypoints": prediction["keypoints"][:, :, :2][idx[idx >= 0], :, :],
        "boxes": prediction["boxes"][idx[idx >= 0], :],
        "scores": prediction["scores"][idx[idx >= 0]]
    }

    target_assigned = {
        "keypoints": target["keypoints"][:, :, :2][idx >= 0],
        "boxes": target["boxes"][idx >= 0]
    }
    return prediction_assigned, target_assigned


def calc_oks(predictions, targets, img_sizes, kappa=0.1):
    """Object keypoint similarity (COCO style, s^2 = box area), averaged over all ground truth keypoints.
    Missed objects count as 0. img_sizes is kept for compatibility."""
    oks_sum = 0.0
    total_pts = 0
    for prediction, target in zip(predictions, targets):
        total_pts += target["keypoints"][:, :, 0].numel()
        if len(prediction["boxes"]) == 0 or len(target["boxes"]) == 0:
            continue
        pred, targ = get_assigned_data(prediction, target)
        if len(targ["boxes"]) == 0:
            continue
        targ_boxes = targ["boxes"].float()
        areas = (targ_boxes[:, 2] - targ_boxes[:, 0]).abs() * (targ_boxes[:, 3] - targ_boxes[:, 1]).abs()
        distances_sq = (pred["keypoints"].float() - targ["keypoints"].float()).pow(2).sum(2)
        oks_sum += torch.exp(-distances_sq / (2 * areas.unsqueeze(1) * kappa ** 2 + 1e-9)).sum().item()

    return oks_sum / total_pts if total_pts > 0 else 0.0


def calc_keypoint_ap(predictions, targets, max_dets=300):
    """COCO keypoint AP@[.5:.95] and AP@.5, set up like the YOLO pose validation
    (sigma = 1 / keypoints number, object area = 0.53 * box area), so the two models can be compared."""
    gt = {"images": [], "annotations": [], "categories": []}
    detections, labels = [], set()
    for img_id, (prediction, target) in enumerate(zip(predictions, targets)):
        gt["images"].append({"id": img_id})
        for box, label, kpts in zip(target["boxes"].tolist(), target["labels"].tolist(), target["keypoints"].tolist()):
            w, h = box[2] - box[0], box[3] - box[1]
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": img_id, "category_id": label,
                                      "bbox": [box[0], box[1], w, h], "area": 0.53 * w * h, "iscrowd": 0,
                                      "keypoints": [v for x, y, *_ in kpts for v in (x, y, 2)],
                                      "num_keypoints": len(kpts)})
            labels.add(label)
        for label, kpts, score in zip(prediction["labels"].tolist(), prediction["keypoints"].tolist(),
                                      prediction["scores"].tolist()):
            detections.append({"image_id": img_id, "category_id": label, "score": score,
                               "keypoints": [v for x, y, *_ in kpts for v in (x, y, 1)]})
    if not detections or not gt["annotations"]:
        return 0.0, 0.0
    num_kpts = len(gt["annotations"][0]["keypoints"]) // 3
    gt["categories"] = [{"id": label} for label in sorted(labels | {d["category_id"] for d in detections})]

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_eval = COCOeval(coco_gt, coco_gt.loadRes(detections), "keypoints")
        coco_eval.params.kpt_oks_sigmas = np.ones(num_kpts) / num_kpts
        coco_eval.params.maxDets = [max_dets]
        coco_eval.params.catIds = sorted(labels)
        coco_eval.evaluate()
        coco_eval.accumulate()

    precision = coco_eval.eval["precision"][:, :, :, 0, 0]  # IoU thresholds, recall, classes (area: all)
    valid = precision > -1
    ap = precision[valid].mean() if valid.any() else 0.0
    ap_50 = precision[0][valid[0]].mean() if valid[0].any() else 0.0
    return float(ap), float(ap_50)


def load_checkpoint(path, map_location="cpu"):
    """A training checkpoint (dict with "model", "optimizer", ...). Loaded with weights_only=True (the default from
    torch 2.6); checkpoints saved before the losses were stored as floats also hold numpy arrays, so they are loaded
    with weights_only=False (only for our own, trusted files)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        logging.warning(f"{path}: an older checkpoint, loaded with weights_only=False")
        return torch.load(path, map_location=map_location, weights_only=False)


def set_reproducibility_params():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    seed = 123
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # no torch.use_deterministic_algorithms: it makes torchvision roi_align fall back to a
    # torch.compile implementation that runs out of memory on 6 GB GPUs


def create_losses_dict():
    names = [
        "loss_total",
        "loss_classifier",
        "loss_box_reg",
        "loss_keypoint",
        "loss_objectness",
        "loss_rpn_box_reg"
    ]
    losses_names = [stage + name for stage in ["train_", "val_"] for name in names]
    losses = OrderedDict({key: [] for key in losses_names})

    return losses_names, losses


def random_bbox_crop_roi(bboxes, img_shape, side_len=800):
    if img_shape[0] < side_len or img_shape[1] < side_len:
        return np.array([0, 0, img_shape[1], img_shape[0]])

    bbox = bboxes[random.randint(0, bboxes.shape[0] - 1)]
    half_len = (side_len // 2)

    x_center = np.mean([bbox[[0, 2]]])
    y_center = np.mean([bbox[[1, 3]]])

    crop = np.array([x_center - half_len,
                     y_center - half_len,
                     x_center + half_len,
                     y_center + half_len], dtype=int)

    d_x_left = min([0, crop[0]])
    d_x_right = min([0, img_shape[1] - crop[2]])
    d_y_top = min([0, crop[1]])
    d_y_bot = min([0, img_shape[0] - crop[3]])

    crop[[0, 2]] += abs(d_x_left) - abs(d_x_right)
    crop[[1, 3]] += abs(d_y_top) - abs(d_y_bot)

    return crop
