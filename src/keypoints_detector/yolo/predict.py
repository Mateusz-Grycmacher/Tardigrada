import numpy as np
from ultralytics import YOLO

import keypoints_detector.config as cfg


def load_model(model_path=None):
    """YOLO from the .pt weights, or from their ONNX export (cfg.inference_model_path) on the CPU. Ultralytics reads
    the image size of an export from its metadata, runs ONNX Runtime on the physical cores and letterboxes a dynamic
    export with minimal padding, as the .pt weights."""
    return YOLO(model_path or cfg.inference_model_path(cfg.YOLO_MODEL_PATH), task="pose")


def predict(model, img, conf=cfg.YOLO_CONF_THRESH):
    result = model(img, conf=conf, max_det=cfg.DETECTIONS_PER_IMG, verbose=False)[0]
    output = {
        "image": result.plot(),
        "keypoints": result.keypoints.xy.detach().cpu().numpy(),
        "bboxes": result.boxes.xyxy.detach().cpu().numpy(),
        "labels": result.boxes.cls.detach().cpu().numpy().astype(np.int8) + 1,  # YOLO doesn't have a background class
        "scores": result.boxes.conf.detach().cpu().numpy(),
        "kpt_scores": result.keypoints.conf.detach().cpu().numpy()
    }

    return output
