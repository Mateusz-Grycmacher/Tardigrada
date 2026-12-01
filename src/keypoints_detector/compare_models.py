"""Comparison of the three keypoint approaches with the same evaluation (metrics.py) on the predictions of the app:
Keypoint R-CNN (with tiling), YOLO26-pose and YOLO26 + HRNet (top-down), and HRNet on the true boxes (the keypoint
model alone). One table per group of objects (all, sizes, crowding) with the models as columns, the time per photo
and the GPU memory; all metrics in a CSV file.

    python compare_models.py --split val          # choosing / checking the models
    python compare_models.py --split test -o ../../results/comparison   # once, at the end
"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

import keypoints_detector.config as cfg
from keypoints_detector.metrics import GROUPS

# (row name, metric key, format): what the biomass estimation depends on first
ROWS = [("objects", "n_objects", "{:.0f}"),
        ("detection AP (no classes)", "det_ap", "{:.3f}"), ("detection recall", "det_recall", "{:.3f}"),
        ("detection precision", "det_precision", "{:.3f}"),
        ("class accuracy", "cls_accuracy", "{:.3f}"), ("class macro F1", "cls_macro_f1", "{:.3f}"),
        ("keypoint error / box diagonal", "kpt_err_norm", "{:.4f}"), ("PCK@0.1", "kpt_pck_10", "{:.3f}"),
        ("keypoint error, either axis end", "kpt_err_norm_unordered", "{:.4f}"),
        ("axis reversed (head <-> end)", "axis_reversed_rate", "{:.3f}"), ("axis keypoints mixed", "axis_mixed_rate", "{:.3f}"),
        ("width position along axis / L", "width_position_err", "{:.4f}"),
        ("width points across axis / L", "width_across_err", "{:.4f}"),
        ("length error median", "length_mdape", "{:.3f}"), ("length bias", "length_bias", "{:+.3f}"),
        ("width error median", "width_mdape", "{:.3f}"), ("width bias", "width_bias", "{:+.3f}"),
        ("biomass error median", "mass_mdape", "{:.3f}"), ("biomass error mean", "mass_mape", "{:.3f}"),
        ("biomass bias", "mass_bias", "{:+.3f}"), ("count per photo MAE", "count_mae", "{:.2f}")]


def split_images(split):
    names = [n for n in (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines() if n]
    return [Path(cfg.IMAGES_PATH) / name for name in names]


def evaluate_models(split, rcnn_path, yolo_path, hrnet_path):
    from keypoints_detector.hrnet.test import evaluate_split as evaluate_hrnet
    from keypoints_detector.kpt_rcnn.dataset import create_dataloaders
    from keypoints_detector.kpt_rcnn.model import KeypointDetector
    from keypoints_detector.kpt_rcnn.test import test as test_rcnn
    from keypoints_detector.yolo.test import evaluate_split as evaluate_yolo

    results = {}
    if Path(rcnn_path).is_file():
        detector = KeypointDetector(model_path=str(rcnn_path), tiling=True)
        results["Keypoint R-CNN"] = test_rcnn(detector, create_dataloaders(batch_size=1)[split], tile_detector=True)[0]
        del detector
        torch.cuda.empty_cache()
    if Path(yolo_path).is_file():
        results["YOLO26-pose"] = evaluate_yolo(split, str(yolo_path))
        if Path(hrnet_path).is_file():
            results["YOLO26 + HRNet"] = evaluate_hrnet(split, str(hrnet_path), str(yolo_path), boxes="roi")
    if Path(hrnet_path).is_file():
        results["HRNet, true boxes"] = evaluate_hrnet(split, str(hrnet_path), boxes="gt")
    return results


def time_models(split, rcnn_path, yolo_path, hrnet_path, images=10):
    """Mean time per photo (after a warm-up) and peak GPU memory of each approach, as the app runs it."""
    from keypoints_detector.hrnet.predict import TopDownKeypointDetector
    from keypoints_detector.kpt_rcnn.model import KeypointDetector
    from keypoints_detector.yolo.predict import load_model, predict

    photos = [cv2.imread(str(path)) for path in split_images(split)[:images]]
    runners = {}
    if Path(rcnn_path).is_file():
        runners["Keypoint R-CNN"] = lambda: KeypointDetector(model_path=str(rcnn_path), tiling=True)
    if Path(yolo_path).is_file():
        runners["YOLO26-pose"] = lambda: (lambda model: (lambda img: predict(model, img)))(load_model(str(yolo_path)))
        if Path(hrnet_path).is_file():
            runners["YOLO26 + HRNet"] = lambda: TopDownKeypointDetector(str(yolo_path), str(hrnet_path))
    timing = {}
    for name, make in runners.items():
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        run = make()
        run(photos[0])
        start = perf_counter()
        for img in photos:
            run(img)
        seconds = (perf_counter() - start) / len(photos)
        memory = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else float("nan")
        timing[name] = {"s_per_photo": seconds, "gpu_memory_gb": memory}
        del run
    return timing


def tables(results, timing=None):
    """Markdown tables: one per group, the models as columns."""
    out = []
    for group, suffix in {"all": "", **{name: f"_{name}" for name in GROUPS}}.items():
        lines = [f"### {group}", "", "| metric | " + " | ".join(results) + " |",
                 "|---|" + "---|" * len(results)]
        for name, key, fmt in ROWS:
            cells = [fmt.format(r[key + suffix]) if isinstance(r.get(key + suffix), (int, float))
                     and np.isfinite(r[key + suffix]) else "-" for r in results.values()]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        out.append("\n".join(lines))
    if timing:
        out.append("### speed (" + cfg.DEVICE + ")\n\n| model | s / photo | GPU memory GB |\n|---|---|---|\n" + "\n".join(
            f"| {name} | {t['s_per_photo']:.2f} | {t['gpu_memory_gb']:.2f} |" for name, t in timing.items()))
    return "\n\n".join(out)


def compare(split="val", rcnn_path=cfg.RCNN_MODEL_PATH, yolo_path=cfg.YOLO_MODEL_PATH,
            hrnet_path=cfg.HRNET_MODEL_PATH, out=None, timing_images=10):
    results = evaluate_models(split, rcnn_path, yolo_path, hrnet_path)
    timing = time_models(split, rcnn_path, yolo_path, hrnet_path, timing_images) if timing_images else None
    text = f"## Comparison on the {split} split\n\n" + tables(results, timing)
    print(text)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"comparison_{split}.md").write_text(text + "\n")
        flat = {name: {k: v for k, v in r.items() if np.size(v) == 1} for name, r in results.items()}
        pd.DataFrame(flat).to_csv(out / f"comparison_{split}.csv")
    return results, timing


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--rcnn", default=cfg.RCNN_MODEL_PATH)
    parser.add_argument("--yolo", default=cfg.YOLO_MODEL_PATH)
    parser.add_argument("--hrnet", default=cfg.HRNET_MODEL_PATH, help=".pth (with its .py) or .onnx")
    parser.add_argument("-o", "--out", default=None, help="directory for the Markdown table and the CSV")
    parser.add_argument("-t", "--timing_images", type=int, default=10, help="photos for the speed (0: none)")
    args = parser.parse_args()
    compare(args.split, args.rcnn, args.yolo, args.hrnet, args.out, args.timing_images)
