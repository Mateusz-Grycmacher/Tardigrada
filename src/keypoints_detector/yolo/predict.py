import ast

import numpy as np
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

import keypoints_detector.config as cfg


def load_model(model_path=None):
    """YOLO from the .pt weights, or from their ONNX export (cfg.inference_model_path) on the CPU."""
    model_path = model_path or cfg.inference_model_path(cfg.YOLO_MODEL_PATH)
    model = YOLO(model_path, task="pose")
    if model_path.endswith(".onnx"):
        from keypoints_detector.onnx_utils import cpu_session
        session = cpu_session(model_path)
        # this ultralytics version doesn't read the image size of an export from its metadata
        model.overrides["imgsz"] = ast.literal_eval(session.get_modelmeta().custom_metadata_map["imgsz"])
        # ultralytics creates the onnxruntime session with the default threads (all logical cores), which is
        # slower than PyTorch; the session is created on the first call, so it is replaced after a warm-up
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
        predictor = model.predictor
        predictor.model.session = session
        # minimal padding as for the .pt weights (ultralytics pads exports to a square), the export is dynamic
        letterbox = LetterBox(predictor.imgsz, auto=True, stride=int(predictor.model.stride))
        predictor.pre_transform = lambda images: [letterbox(image=image) for image in images]
    return model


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
