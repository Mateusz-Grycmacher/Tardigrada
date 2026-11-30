"""CPU comparison of the YOLO .pt weights and their ONNX variants (export_onnx.py): file size, time per image as in
the app (predict.load_model / predict) and box / pose mAP on a split. Run with CUDA_VISIBLE_DEVICES="" to keep
PyTorch on the CPU."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import psutil
import torch
import yaml
from ultralytics import YOLO

import keypoints_detector.config as cfg
from keypoints_detector.onnx_utils import cpu_session
from keypoints_detector.yolo.predict import load_model, predict
from keypoints_detector.yolo.train import YOLO_DIR, dataset_yaml


def benchmark(model_path=cfg.YOLO_MODEL_PATH, split="test", threads=None, images=10):
    threads = threads or psutil.cpu_count(logical=False)
    torch.set_num_threads(threads)
    # the image size the weights were trained with (the .pt model predicts with it, the export uses it)
    imgsz = YOLO(model_path).overrides.get("imgsz") or yaml.safe_load((YOLO_DIR / "params.yaml").read_text())["imgsz"]
    onnx_path = Path(model_path).with_suffix(".onnx")
    variants = {"torch": Path(model_path), "onnx": onnx_path}
    names = [n for n in (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines() if n][:images]
    test_images = [cv2.imread(str(Path(cfg.IMAGES_PATH) / name)) for name in names]

    rows = []
    for name, path in variants.items():
        if not path.is_file():
            print(f"skipping {name}: {path} not found (run export_onnx.py)")
            continue
        model = load_model(str(path))
        if path.suffix == ".onnx":
            model.predictor.model.session = cpu_session(path, threads=threads)
        predict(model, test_images[0])  # warm-up
        start = perf_counter()
        for img in test_images:
            predict(model, img)
        seconds = (perf_counter() - start) / len(test_images)

        metrics = YOLO(str(path), task="pose").val(data=dataset_yaml(), split=split, imgsz=imgsz, batch=1,
                                                    device="cpu", half=False, plots=False, verbose=False,
                                                    project=YOLO_DIR / "runs", name="benchmark", exist_ok=True)
        rows.append((name, path.stat().st_size / 2 ** 20, seconds, metrics.box.map50, metrics.box.map,
                     metrics.pose.map50, metrics.pose.map))

    print(f"\n{threads} threads, time on {len(test_images)} {split} images, mAP on the {split} split")
    print("model | MB | s / image | box mAP50 | box mAP | pose mAP50 | pose mAP")
    for row in rows:
        print(f"{row[0]} | {row[1]:.1f} | {row[2]:.2f} | " + " | ".join(f"{v:.4f}" for v in row[3:]))
    return rows


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default=cfg.YOLO_MODEL_PATH, help="YOLO .pt weights")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threads", type=int, default=None, help="default: the number of physical cores")
    parser.add_argument("-n", "--images", type=int, default=10, help="number of images for the time")
    args = parser.parse_args()
    benchmark(args.model, args.split, args.threads, args.images)
