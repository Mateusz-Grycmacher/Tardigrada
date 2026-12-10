"""Evaluation of YOLO + HRNet with metrics.py, comparable with yolo/test.py and kpt_rcnn/test.py.

    python test.py --split val --boxes gt     # keypoints on the true boxes: the quality of the keypoint model alone
    python test.py --split test --boxes roi   # the whole pipeline: boxes and classes from the ROI detector
"""
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg
from keypoints_detector.hrnet.predict import TopDownKeypointDetector
from keypoints_detector.metrics import coco_targets, evaluate, report


def evaluate_split(split="val", pose_model_path=None, roi_model_path=cfg.ROI_MODEL_PATH, boxes="roi",
                   spline_method="quadratic"):
    detector = TopDownKeypointDetector(roi_model_path, pose_model_path)
    names = [name for name in (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines() if name]
    targets = coco_targets(names)
    paths = [Path(cfg.IMAGES_PATH) / name for name in names]
    predictions = []
    if boxes == "gt":
        for path, target in zip(paths, targets):
            keypoints, _ = detector.keypoints(cv2.imread(str(path)), target["boxes"])
            predictions.append({"boxes": target["boxes"], "labels": target["labels"],
                                "scores": np.ones(len(target["boxes"])), "keypoints": keypoints})
    else:
        # all boxes for the box AP; the keypoints only where the app computes them (scores >= the threshold)
        detections = [detector.detect(cv2.imread(str(path)), conf=0.001) for path in paths]
        detector.release_roi_model()
        for path, detected in zip(paths, detections):
            keep = detected["scores"] >= cfg.YOLO_CONF_THRESH
            keypoints = np.zeros((len(keep), cfg.KEYPOINTS, 2), dtype=np.float32)
            keypoints[keep], _ = detector.keypoints(cv2.imread(str(path)), detected["boxes"][keep])
            predictions.append(dict(detected, keypoints=keypoints, labels=cfg.to_training_labels(detected["labels"])))
    return evaluate(predictions, targets, score_thresh=cfg.YOLO_CONF_THRESH, spline_method=spline_method)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--boxes", default="roi", choices=["roi", "gt"], help="boxes of the ROI detector or the true ones")
    parser.add_argument("-m", "--model", default=None, help="keypoint model: .pth (with its .py) or .onnx")
    parser.add_argument("-r", "--roi_model", default=cfg.ROI_MODEL_PATH, help="YOLO weights of the ROI detector")
    args = parser.parse_args()
    print(report(evaluate_split(args.split, args.model, args.roi_model, args.boxes)))
