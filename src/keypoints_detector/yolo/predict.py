import numpy as np
from ultralytics import YOLO

import keypoints_detector.config as cfg


def load_model(model_path=None):
    """YOLO from the .pt weights, or from their ONNX export (cfg.inference_model_path) on the CPU. Ultralytics reads
    the image size of an export from its metadata, runs ONNX Runtime on the physical cores and letterboxes a dynamic
    export with minimal padding, as the .pt weights."""
    return YOLO(model_path or cfg.inference_model_path(cfg.YOLO_MODEL_PATH), task="pose")


def annotation_labels(result):
    """The classes of a YOLO result (without a background class, named in the weights) as indices of
    cfg.ANNOTATION_CLASSES, so the old 3-class weights and the 2-class ones give the same kind of labels."""
    names = ["__background__"] + [result.names[i] for i in range(len(result.names))]
    return cfg.to_annotation_labels(result.boxes.cls.detach().cpu().numpy().astype(int) + 1, names)


def predict(model, img, conf=cfg.YOLO_CONF_THRESH):
    result = model(img, conf=conf, max_det=cfg.DETECTIONS_PER_IMG, verbose=False)[0]
    output = {
        "image": result.plot(),
        "keypoints": result.keypoints.xy.detach().cpu().numpy(),
        "bboxes": result.boxes.xyxy.detach().cpu().numpy(),
        "labels": annotation_labels(result).astype(np.int8),
        "scores": result.boxes.conf.detach().cpu().numpy(),
        "kpt_scores": result.keypoints.conf.detach().cpu().numpy()
    }

    return output
