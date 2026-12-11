import sys
from pathlib import Path

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REPO_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_FILE_PATH = str(REPO_ROOT / "src/keypoints_detector/datasets/dataset_270/Tardigrada_270.json")
IMAGES_PATH = str(REPO_ROOT / "src/keypoints_detector/datasets/dataset_270/images")
SPLITS_DIR = str(REPO_ROOT / "src/keypoints_detector/splits")
YOLO_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/yolo/runs/pose/train/weights/best.pt")
# YOLO + HRNet: the detector of the boxes (the YOLO26-pose model of the app) and the top-down keypoint model
ROI_MODEL_PATH = YOLO_MODEL_PATH
HRNET_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/hrnet/checkpoints/hrnet_best.pth")
# YOLO + DINOv2: the same detector, DINOv2 ViT-S/14 with a DPT neck and a heatmap head as the top-down keypoint model
DINOV2_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/dinov2/checkpoints/dinov2_best.pth")
# installed executable (PyInstaller, packaging/): a ready product with the ONNX exports of the models only, in models/
# next to it, run with onnxruntime on the CPU (no training).
FROZEN = getattr(sys, "frozen", False)
MODELS_DIR = Path(sys.executable).parent / "models"
if FROZEN:
    YOLO_MODEL_PATH = ROI_MODEL_PATH = str(MODELS_DIR / "yolo26m_pose.onnx")
    HRNET_MODEL_PATH = str(MODELS_DIR / "hrnet_best.onnx")
    DINOV2_MODEL_PATH = str(MODELS_DIR / "dinov2_best.onnx")
# without a GPU the app runs the .onnx file next to the weights (export_onnx.py) with onnxruntime, when it exists
USE_ONNX = True


def inference_model_path(model_path):
    onnx_path = Path(model_path).with_suffix(".onnx")
    use_onnx = USE_ONNX and (FROZEN or DEVICE == "cpu")
    return str(onnx_path) if use_onnx and onnx_path.is_file() else str(model_path)


KEYPOINTS = 7
# classes of the annotations (the numbers in the json files of the app and the category ids of the COCO files). New
# classes go only at the end, so the old files keep their meaning. The prefix tells Eutardigrada (eutar) from
# Heterotardigrada (heter), which have another equation; the suffix is a finer group that only a person assigns.
ANNOTATION_CLASSES = ['__background__', 'eutar_bla', 'heter_ech', 'eutar_tra', 'heter_aquatic', 'heter_other',
                      'eutar', 'heter']
# classes the models learn: only the prefix, cut when the training data is prepared (training_class)
INSTANCE_CATEGORY_NAMES = ['__background__', 'eutar', 'heter']
CLASSES_NUMBER = len(INSTANCE_CATEGORY_NAMES)
# photos with these annotations are left out of the training data (an unlabelled tardigrade would be learned as
# background); the evaluation counts them by their prefix
EXCLUDED_FROM_TRAINING = {'heter_aquatic', 'heter_other'}


def is_heterotardigrada(class_name):
    return class_name.startswith("heter")


def training_class(class_name):
    """'eutar_bla' -> 'eutar', 'heter_ech' -> 'heter'; the background stays."""
    return class_name if class_name == "__background__" else class_name.split("_")[0]


def to_training_labels(labels, class_names=ANNOTATION_CLASSES):
    """Labels (indices of class_names) -> indices of INSTANCE_CATEGORY_NAMES."""
    lookup = np.array([INSTANCE_CATEGORY_NAMES.index(training_class(name)) for name in class_names])
    return lookup[np.asarray(labels, dtype=int)]


def to_annotation_labels(labels, class_names):
    """Labels of a model (indices of its class_names) -> indices of ANNOTATION_CLASSES."""
    lookup = np.array([ANNOTATION_CLASSES.index(name) for name in class_names])
    return lookup[np.asarray(labels, dtype=int)]


# DATASET SPLIT (split_dataset.py)
TEST_RATIO = 0.1
VAL_RATIO = 0.1
# repeat factor sampling of the train images (as in LVIS), 0 turns it off: an image is repeated
# max(1, sqrt(REPEAT_THRESH / f)) times, f = fraction of train images with its rarest class (heter_ech: ~2x)
REPEAT_THRESH = 0.3
# zoom augmentation (zoom.py, training only): a share of the training photos is enlarged around a tardigrade and its
# neighbours, as at a higher magnification
ZOOM_RANGE = (1.5, 4.0)
YOLO_ZOOM_PROB = 0.3
# INFERENCE
YOLO_CONF_THRESH = 0.25  # the ultralytics default for predictions
DETECTIONS_PER_IMG = 300
