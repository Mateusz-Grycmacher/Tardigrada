import sys
from pathlib import Path

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REPO_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_FILE_PATH = str(REPO_ROOT / "src/keypoints_detector/datasets/dataset_270/Tardigrada_270.json")
IMAGES_PATH = str(REPO_ROOT / "src/keypoints_detector/datasets/dataset_270/images")
SPLITS_DIR = str(REPO_ROOT / "src/keypoints_detector/splits")
RCNN_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/kpt_rcnn/checkpoints/keypoints_detector_best.pth")
YOLO_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/yolo/runs/pose/train/weights/best.pt")
# YOLO + HRNet: the detector of the boxes (the YOLO26-pose model of the app) and the top-down keypoint model
ROI_MODEL_PATH = YOLO_MODEL_PATH
HRNET_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/hrnet/checkpoints/hrnet_best.pth")
# YOLO + DINOv2: the same detector, DINOv2 ViT-S/14 with a DPT neck and a heatmap head as the top-down keypoint model
DINOV2_MODEL_PATH = str(REPO_ROOT / "src/keypoints_detector/dinov2/checkpoints/dinov2_best.pth")
# installed executable (PyInstaller, packaging/): a ready product with the ONNX exports of the models only, in models/
# next to it, run with onnxruntime on the CPU (no training). Keypoint R-CNN is not part of the app since 1.1.0,
# kpt_rcnn/ is kept for training and comparisons.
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
# the classes of the models trained before (black and translucent Eutardigrada, Echiniscus), still loaded by the app
LEGACY_MODEL_CLASSES = ['__background__', 'eutar_bla', 'heter_ech', 'eutar_tra']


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


def model_class_names(num_classes):
    """The class names of a Keypoint R-CNN with num_classes outputs (with the background)."""
    return LEGACY_MODEL_CLASSES if num_classes == len(LEGACY_MODEL_CLASSES) else INSTANCE_CATEGORY_NAMES


LOSS_WEIGHTS = {
    "loss_classifier": 1.0,
    "loss_box_reg": 1.0,
    "loss_keypoint": 1.0,
    "loss_objectness": 1.0,
    "loss_rpn_box_reg": 1.0
}
RANDOM_LOSS_WEIGHTS = False
CHECKPOINT_SAVE_INTERVAL = 20

# OPTIMIZER
LR_PER_IMAGE = 0.02 / 16  # torchvision: 0.02 per 16 images; the learning rate is LR_PER_IMAGE * BATCH_SIZE
MOMENTUM = 0.9
DAMPENING = 0.0
WEIGHT_DECAY = 0.0001
NESTEROV = False
# SCHEDULER
GAMMA = 0.1
MILESTONES = [35, 45]
WARMUP_EPOCHS = 1
EPOCHS = 50
# DATALOADERS
BATCH_SIZE = 1  # 6 GB GPU at MIN_SIZE 1024; the learning rate follows it (LR_PER_IMAGE)
TEST_RATIO = 0.1
VAL_RATIO = 0.1
NUM_WORKERS = 10
TRANSFORM_TRAIN = True
SHUFFLE_TRAIN = True
# repeat factor sampling of the train images (as in LVIS), 0 turns it off: an image is repeated
# max(1, sqrt(REPEAT_THRESH / f)) times, f = fraction of train images with its rarest class (heter_ech: ~2x)
REPEAT_THRESH = 0.3
# zoom augmentation (zoom.py, training only): a share of the training photos is enlarged around a tardigrade and its
# neighbours, as at a higher magnification; Keypoint R-CNN crops around a tardigrade with KPT_RCNN_ZOOM_PROB
ZOOM_RANGE = (1.5, 4.0)
YOLO_ZOOM_PROB = 0.3
KPT_RCNN_ZOOM_PROB = 0.5
# DATASET
MIN_SIZE = 1024  # images are resized to this shorter side, objects are small
MAX_SIZE = 1600
# objects are ~23-120 px (5-95 %) after resizing, so the torchvision anchors (32-512) are shifted one octave down
ANCHOR_SIZES = (16, 32, 64, 128, 256)
ANCHOR_ASPECT_RATIOS = (0.33, 0.5, 1.0, 2.0, 3.0)  # h / w of the objects: 0.31-3.22 (1-99 %)
# not used by the model, the COCO weights expect the ImageNet normalisation
DATASET_MEAN = [0.5991888642311096, 0.6207686066627502, 0.6249600052833557]
DATASET_STD = [0.1923711895942688, 0.19484581053256989, 0.2025023251771927]
# FREEZE
FREEZE_EPOCHS = []  # after these epochs selected layers will be frozen
UNFREEZE_EPOCHS = []  # after these epochs selected layers will be unfrozen
FREEZE_LAYERS = ["backbone", "rpn", "roi_heads.box_head", "roi_heads.box_predictor"]
# INFERENCE
RPN_SCORE_THRESH = 0.5
BOX_SCORE_THRESH = 0.7
YOLO_CONF_THRESH = 0.25  # the ultralytics default for predictions
BOX_NMS_THRESH = 0.5
DETECTIONS_PER_IMG = 300
