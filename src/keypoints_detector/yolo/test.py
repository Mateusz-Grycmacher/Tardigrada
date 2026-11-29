from ultralytics import YOLO

import keypoints_detector.config as cfg
from keypoints_detector.yolo.train import YOLO_DIR, dataset_yaml


def test(split="val"):
    """Box and keypoint mAP of the YOLO model (FP16, as validated during training)."""
    model = YOLO(cfg.YOLO_MODEL_PATH)
    return model.val(data=dataset_yaml(), split=split, imgsz=640, batch=4, half=True,
                     project=YOLO_DIR / "runs", name="val", exist_ok=True)


if __name__ == "__main__":
    test()
