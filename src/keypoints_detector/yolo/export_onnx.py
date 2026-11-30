"""Export the YOLOv8-pose weights to ONNX (FP32) for CPU inference with onnxruntime.
The .onnx file is saved next to the .pt file and can be loaded with YOLO(path, task="pose")."""
from argparse import ArgumentParser
from pathlib import Path

import yaml
from ultralytics import YOLO

import keypoints_detector.config as cfg
from keypoints_detector.onnx_utils import simplify
from keypoints_detector.yolo.train import YOLO_DIR


def export(model_path=cfg.YOLO_MODEL_PATH, opset=17):
    model = YOLO(model_path)
    # the image size the weights were trained with, which the .pt model also predicts with
    imgsz = model.overrides.get("imgsz") or yaml.safe_load((YOLO_DIR / "params.yaml").read_text())["imgsz"]
    # dynamic height and width: predict.load_model letterboxes with minimal padding as for the .pt weights
    # (a 2560x1920 photo becomes 1280x960 instead of 1280x1280)
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=False, dynamic=True,
                                  half=False, device="cpu"))
    simplify(onnx_path)
    return onnx_path


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default=cfg.YOLO_MODEL_PATH, help="YOLO .pt weights")
    path = export(parser.parse_args().model)
    print(f"{path} ({path.stat().st_size / 2 ** 20:.1f} MB)")
