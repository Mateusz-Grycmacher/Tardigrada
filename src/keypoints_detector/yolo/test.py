from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

import keypoints_detector.config as cfg
from keypoints_detector.metrics import coco_targets, evaluate, report
from keypoints_detector.yolo.predict import load_model, predict
from keypoints_detector.yolo.train import YOLO_DIR, dataset_yaml


def test(split="val", model_path=cfg.YOLO_MODEL_PATH):
    """Box and keypoint mAP of the YOLO model (ultralytics validation, FP16 on a GPU, as during training)."""
    params = yaml.safe_load((YOLO_DIR / "params.yaml").read_text())
    model = YOLO(model_path, task="pose")
    imgsz = model.overrides.get("imgsz") or params["imgsz"]  # the image size of the weights
    return model.val(data=dataset_yaml(), split=split, imgsz=imgsz, batch=params["batch"], half=True,
                     project=YOLO_DIR / "runs", name="val", exist_ok=True)


def evaluate_split(split="val", model_path=cfg.YOLO_MODEL_PATH):
    """metrics.evaluate on a split with the predictions of the app (predict.load_model / predict): detection,
    classification, keypoint, size and count metrics, comparable with kpt_rcnn/test.py."""
    model = load_model(str(model_path))  # the image size of the weights, as in the app
    names = [name for name in (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines() if name]
    predictions = []
    for name in names:
        out = predict(model, cv2.imread(str(Path(cfg.IMAGES_PATH) / name)), conf=0.001)  # the whole PR curve for AP
        predictions.append({"boxes": out["bboxes"], "labels": cfg.to_training_labels(out["labels"]), "scores": out["scores"],
                            "keypoints": out["keypoints"].reshape(-1, cfg.KEYPOINTS, 2)})
    return evaluate(predictions, coco_targets(names), score_thresh=cfg.YOLO_CONF_THRESH)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("-m", "--model", default=cfg.YOLO_MODEL_PATH, help=".pt weights or their .onnx export")
    args = parser.parse_args()
    test(args.split, args.model)
    print(report(evaluate_split(args.split, args.model)))
