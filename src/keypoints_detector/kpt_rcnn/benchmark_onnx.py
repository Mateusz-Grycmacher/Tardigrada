"""CPU comparison of the Keypoint R-CNN checkpoint and its ONNX variants (export_onnx.py): file size,
time per image, agreement with PyTorch and box / keypoint AP on the test split."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import psutil
import torch
from torchvision.ops import box_iou

import keypoints_detector.config as cfg
from keypoints_detector.kpt_rcnn.dataset import create_dataloaders
from keypoints_detector.kpt_rcnn.model import KeypointDetector
from keypoints_detector.kpt_rcnn.test import test
from keypoints_detector.kpt_rcnn.utils import tensor2rgb
from keypoints_detector.onnx_utils import cpu_session


def agreement(reference, predicted):
    """Share of the reference detections matched by a detection of the same class (IoU > 0.9),
    and the mean box and keypoint distance of the matches in pixels."""
    if len(reference["boxes"]) == 0:
        return float(len(predicted["boxes"]) == 0), 0.0, 0.0
    if len(predicted["boxes"]) == 0:
        return 0.0, float("nan"), float("nan")
    iou, idx = box_iou(reference["boxes"], predicted["boxes"]).max(dim=1)
    matched = (iou > 0.9) & (reference["labels"] == predicted["labels"][idx])
    if not matched.any():
        return 0.0, float("nan"), float("nan")
    box_err = (reference["boxes"][matched] - predicted["boxes"][idx[matched]]).abs().mean().item()
    kpt_err = (reference["keypoints"][matched, :, :2] - predicted["keypoints"][idx[matched], :, :2]).norm(dim=-1)
    return matched.float().mean().item(), box_err, kpt_err.mean().item()


def benchmark(model_path=cfg.RCNN_MODEL_PATH, tiling=True, images=None, threads=None):
    """Speed and agreement with PyTorch of the app exports (export_onnx.py), and the AP of PyTorch and of the
    export for the evaluation (export_onnx.py -t 0.05 -s _eval), if it exists."""
    threads = threads or psutil.cpu_count(logical=False)
    torch.set_num_threads(threads)
    onnx_path = Path(model_path).with_suffix(".onnx")
    variants = {"torch": Path(model_path), "onnx": onnx_path}
    test_images = [tensor2rgb([img]) for imgs, _ in create_dataloaders(batch_size=1)["test"] for img in imgs]
    test_images = test_images[:images]

    rows, reference = [], None
    for name, path in variants.items():
        if not path.is_file():
            print(f"skipping {name}: {path} not found (run export_onnx.py)")
            continue
        detector = KeypointDetector(model_path=str(path), device="cpu", tiling=tiling)
        if detector.backend == "onnx":
            detector.model = cpu_session(path, threads=threads)
        detector(test_images[0])  # warm-up
        start = perf_counter()
        outputs = [detector(img) for img in test_images]
        seconds = (perf_counter() - start) / len(test_images)
        reference = reference or outputs
        match = [agreement(ref, out) for ref, out in zip(reference, outputs)]
        rows.append((name, path.stat().st_size / 2 ** 20, seconds, *[sum(m[i] for m in match) / len(match)
                                                                     for i in range(3)]))

    print(f"\ntiling={tiling}, {threads} threads, {len(test_images)} test images")
    print("model | MB | s / image | match | box err px | kpt err px")
    for row in rows:
        print(f"{row[0]} | {row[1]:.1f} | {row[2]:.2f} | {row[3]:.3f} | {row[4]:.2f} | {row[5]:.2f}")

    eval_path = onnx_path.with_name(onnx_path.stem + "_eval.onnx")
    print("\nmodel | map_50 | map | kpt_map_50 | kpt_map")
    for name, path in {"torch": Path(model_path), "onnx (_eval)": eval_path}.items():
        if not path.is_file():
            print(f"skipping {name}: {path} not found (export_onnx.py -t 0.05 -s _eval)")
            continue
        detector = KeypointDetector(model_path=str(path), device="cpu", tiling=tiling)
        metrics = test(detector, create_dataloaders(batch_size=1)["test"], device="cpu", tile_detector=True)[0]
        print(f"{name} | {float(metrics['map_50']):.4f} | {float(metrics['map']):.4f} | "
              f"{metrics['kpt_map_50']:.4f} | {metrics['kpt_map']:.4f}")
    return rows


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", default=cfg.RCNN_MODEL_PATH, help="Keypoint R-CNN .pth checkpoint")
    parser.add_argument("--no_tiling", action="store_true", help="predict on the whole images only")
    parser.add_argument("-n", "--images", type=int, default=None, help="number of test images (default all)")
    parser.add_argument("--threads", type=int, default=None, help="default: the number of physical cores")
    args = parser.parse_args()
    benchmark(args.model, tiling=not args.no_tiling, images=args.images, threads=args.threads)
