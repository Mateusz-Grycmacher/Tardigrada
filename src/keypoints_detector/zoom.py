"""Zoom augmentation of the training photos: a closer look at one tardigrade and its neighbours, as at a higher
magnification of the microscope (many photos of other microscopes show the tardigrades much larger than dataset_270).
Used during training only: by the data loader of Keypoint R-CNN (kpt_rcnn/dataset.py) and by the YOLO dataset
(yolo/train.py). HRNet does not need it, each tardigrade is scaled to its 256 x 256 crop anyway."""
import cv2
import numpy as np

import keypoints_detector.config as cfg


def zoom_window(boxes, width, height, rng, factor_range=cfg.ZOOM_RANGE, max_fill=0.8):
    """A window (x0, y0, x1, y1) of the photo, with its aspect ratio, that enlarged to the size of the photo zooms in
    factor times (drawn from factor_range) around a tardigrade, the larger ones more often; the tardigrade still fits
    in max_fill of the window (so the factor may be smaller). boxes: (N, 4) xyxy in pixels. None if there are no boxes
    or the factor would be below 1.05."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return None
    sizes = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]).clip(min=1)
    x1, y1, x2, y2 = boxes[rng.choice(len(boxes), p=sizes / sizes.sum())]
    fit = max_fill * min(width / max(x2 - x1, 1), height / max(y2 - y1, 1))
    factor = min(rng.uniform(*factor_range), fit)
    if factor < 1.05:
        return None
    w, h = width / factor, height / factor
    cx = (x1 + x2) / 2 + rng.normal(0, 0.1) * w  # the tardigrade not always in the middle
    cy = (y1 + y2) / 2 + rng.normal(0, 0.1) * h
    x0, y0 = float(np.clip(cx - w / 2, 0, width - w)), float(np.clip(cy - h / 2, 0, height - h))
    return x0, y0, x0 + w, y0 + h


def zoom(image, boxes, keypoints, window, min_visibility=0.8):
    """The window of the image enlarged to the size of the image, with the labels moved into it. boxes: (N, 4) xyxy,
    keypoints: (N, K, 3) x, y, visibility, in pixels. A box is clipped to the frame and kept if at least
    min_visibility of its area is in the window; its keypoints outside the frame get visibility 0.
    Returns the image, the boxes, the keypoints and the mask of the kept objects."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = window
    sx, sy = width / (x1 - x0), height / (y1 - y0)
    matrix = np.float32([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]])
    zoomed = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    boxes = (np.asarray(boxes, dtype=np.float64).reshape(-1, 4) - [x0, y0, x0, y0]) * [sx, sy, sx, sy]
    clipped = boxes.clip(0, [width, height, width, height])
    area = lambda b: (b[:, 2] - b[:, 0]).clip(min=0) * (b[:, 3] - b[:, 1]).clip(min=0)
    keep = area(clipped) >= min_visibility * area(boxes).clip(min=1e-9)
    keypoints = np.array(keypoints, dtype=np.float64).reshape(len(boxes), -1, 3)
    keypoints[..., :2] = (keypoints[..., :2] - [x0, y0]) * [sx, sy]
    outside = (keypoints[..., 0] < 0) | (keypoints[..., 0] >= width) | (keypoints[..., 1] < 0) | \
              (keypoints[..., 1] >= height)
    keypoints[outside, 2] = 0
    return zoomed, clipped[keep], keypoints[keep], keep
