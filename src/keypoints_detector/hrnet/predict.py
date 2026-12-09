"""YOLO + HRNet: a YOLO model finds the tardigrades (boxes, classes, scores), the top-down keypoint model (HRNet,
trained with MMPose) places the keypoints in a crop of each box.

The keypoint model runs from its MMPose checkpoint (.pth with the config next to it, needs MMPose) or from its ONNX
export (export_onnx.py, needs only onnxruntime); both use the same crops and decoding (topdown.py). The two models
can run one after the other on all photos (predict_paths), so only one of them is in the GPU memory at a time."""
import ast
import gc
from pathlib import Path

import cv2
import numpy as np
import torch

import keypoints_detector.config as cfg
from keypoints_detector.hrnet.topdown import crop_boxes, flip_back, keypoints_to_image


def default_pose_model_path(model_path=None):
    """The ONNX export without a GPU (or without MMPose), else the MMPose checkpoint, as cfg.inference_model_path.
    model_path: the MMPose checkpoint of the keypoint model (default HRNet, cfg.DINOV2_MODEL_PATH for DINOv2)."""
    path = Path(cfg.inference_model_path(model_path or cfg.HRNET_MODEL_PATH))
    if path.suffix != ".onnx":
        try:
            import mmpose  # noqa: F401
        except ImportError:
            path = path.with_suffix(".onnx")
    return str(path)


class TopDownKeypointDetector:
    def __init__(self, roi_model_path=cfg.ROI_MODEL_PATH, pose_model_path=None, device=cfg.DEVICE,
                 flip_test=True, batch_size=32, conf=cfg.YOLO_CONF_THRESH, separate_pairs=True, structured=True):
        self.roi_model_path = str(roi_model_path)
        self.pose_model_path = str(pose_model_path or default_pose_model_path())
        self.device = device
        self.flip_test = flip_test
        self.separate_pairs = separate_pairs  # topdown.separate_axis_pairs
        self.structured = structured  # topdown.structured_decode: the skeleton prior, within the box
        self.last_suspect = np.zeros(0, dtype=bool)  # skeletons of the last keypoints() call that break the geometry
        self.batch_size = batch_size
        self.conf = conf
        self.roi_model = None
        self.pose_model = None
        self.input_size, self.padding = (256, 256), 1.25

    # stage 1: boxes
    def load_roi_model(self):
        if self.roi_model is None:
            from keypoints_detector.yolo.predict import load_model
            self.roi_model = load_model(self.roi_model_path)
        return self.roi_model

    def release_roi_model(self):
        self.roi_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def detect(self, img, conf=None):
        from keypoints_detector.yolo.predict import annotation_labels
        result = self.load_roi_model()(img, conf=self.conf if conf is None else conf,
                                       max_det=cfg.DETECTIONS_PER_IMG, verbose=False)[0]
        return {"boxes": result.boxes.xyxy.cpu().numpy(),
                "labels": annotation_labels(result),  # indices of cfg.ANNOTATION_CLASSES
                "scores": result.boxes.conf.cpu().numpy()}

    # stage 2: keypoints
    def load_pose_model(self):
        if self.pose_model is not None:
            return self.pose_model
        if self.pose_model_path.endswith(".onnx"):
            import onnxruntime as ort
            from keypoints_detector.onnx_utils import cpu_session
            if self.device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
                self.pose_model = ort.InferenceSession(self.pose_model_path, providers=["CUDAExecutionProvider",
                                                                                        "CPUExecutionProvider"])
            else:
                self.pose_model = cpu_session(self.pose_model_path)
            metadata = self.pose_model.get_modelmeta().custom_metadata_map
            self.input_size = tuple(ast.literal_eval(metadata["input_size"]))
            self.padding = float(metadata["padding"])
        else:
            from mmpose.apis import init_model
            config = Path(self.pose_model_path).with_suffix(".py")
            self.pose_model = init_model(str(config), self.pose_model_path, device=self.device).eval()
            self.input_size = tuple(self.pose_model.cfg.codec.input_size)
            self.padding = next(t.get("padding", 1.0) for t in self.pose_model.cfg.val_pipeline
                                if t["type"] == "GetBBoxCenterScale")
        return self.pose_model

    def release_pose_model(self):
        self.pose_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _heatmaps(self, crops):
        model = self.load_pose_model()
        if self.pose_model_path.endswith(".onnx"):
            return model.run(None, {"crops": crops})[0]
        with torch.no_grad():
            tensor = torch.from_numpy(crops).to(self.device)
            return model.head.forward(model.extract_feat(tensor)).float().cpu().numpy()

    def heatmaps(self, crops):
        """Heatmaps of the crops, averaged with the ones of the flipped crops (flip test)."""
        out = []
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start:start + self.batch_size]
            heatmaps = self._heatmaps(batch)
            if self.flip_test:
                heatmaps = 0.5 * (heatmaps + flip_back(self._heatmaps(np.ascontiguousarray(batch[..., ::-1]))))
            out.append(heatmaps)
        return np.concatenate(out) if out else np.zeros((0, 7, 1, 1), dtype=np.float32)

    def keypoints(self, img, boxes):
        """Keypoints (N, 7, 2) and their scores (N, 7) of the boxes (N, 4, xyxy) of one photo (BGR)."""
        self.load_pose_model()
        if len(boxes) == 0:
            self.last_suspect = np.zeros(0, dtype=bool)
            return np.zeros((0, cfg.KEYPOINTS, 2), dtype=np.float32), np.zeros((0, cfg.KEYPOINTS), dtype=np.float32)
        crops, centers, scales = crop_boxes(img, boxes, self.input_size, self.padding)
        keypoints, scores, self.last_suspect = keypoints_to_image(self.heatmaps(crops), centers, scales,
                                                                  self.separate_pairs, self.structured, boxes)
        return keypoints, scores

    def __call__(self, img, conf=None):
        """Both stages on one photo (both models stay loaded)."""
        detected = self.detect(img, conf)
        detected["keypoints"], detected["keypoints_scores"] = self.keypoints(img, detected["boxes"])
        detected["suspect"] = self.last_suspect
        return detected

    def predict_paths(self, paths, conf=None):
        """Both stages on many photos, one after the other: the boxes of all photos, then the detector leaves the
        GPU memory and the keypoint model places the keypoints. Yields (path, image, prediction)."""
        detections = [self.detect(cv2.imread(str(path)), conf) for path in paths]
        self.release_roi_model()
        for path, detected in zip(paths, detections):
            img = cv2.imread(str(path))
            detected["keypoints"], detected["keypoints_scores"] = self.keypoints(img, detected["boxes"])
            detected["suspect"] = self.last_suspect
            yield path, img, detected


def draw(img, predicted):
    img = img.copy()
    for i, (label, box, points) in enumerate(zip(predicted["labels"], predicted["boxes"], predicted["keypoints"])):
        x1, y1, x2, y2 = box.astype(int)
        img = cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        img = cv2.putText(img, f"{cfg.ANNOTATION_CLASSES[label]}{i}", (x1, y1), cv2.FONT_HERSHEY_SIMPLEX,
                          fontScale=0.7, color=(255, 0, 0), thickness=2)
        for j, (x, y) in enumerate(points):
            color = (0, 255, 0) if j in (0, cfg.KEYPOINTS - 3) else (255, 0, 255)
            img = cv2.circle(img, (int(round(x)), int(round(y))), radius=4, color=color, thickness=4)
    return img


def predict(model, img, detected=None):
    """The prediction of the app for one photo (as yolo/predict.predict): both stages, or the keypoints of the boxes
    detected before (TopDownKeypointDetector.detect)."""
    if detected is None:
        predicted = model(img)
    else:
        predicted = dict(detected)
        if "keypoints" not in predicted:
            predicted["keypoints"], predicted["keypoints_scores"] = model.keypoints(img, predicted["boxes"])
            predicted["suspect"] = model.last_suspect
    return {"image": draw(img, predicted),
            "keypoints": predicted["keypoints"],
            "bboxes": predicted["boxes"],
            "labels": predicted["labels"].astype(np.int8),
            "scores": predicted["scores"],
            "kpt_scores": predicted["keypoints_scores"],
            "suspect": predicted.get("suspect", np.zeros(len(predicted["boxes"]), dtype=bool))}
