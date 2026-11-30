from argparse import ArgumentParser

import yaml
from ultralytics import YOLO

import keypoints_detector.config as cfg
from keypoints_detector.yolo.train import YOLO_DIR, dataset_yaml


def test(split="val"):
    """Box and keypoint mAP of the YOLO model (FP16, as validated during training)."""
    params = yaml.safe_load((YOLO_DIR / "params.yaml").read_text())
    model = YOLO(cfg.YOLO_MODEL_PATH)
    return model.val(data=dataset_yaml(), split=split, imgsz=params["imgsz"], batch=params["batch"], half=True,
                     project=YOLO_DIR / "runs", name="val", exist_ok=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    test(parser.parse_args().split)
