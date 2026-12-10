"""Realism check of synthetic scenes: the YOLO + HRNet model of the app (trained on real photos only) on the scenes,
with the metrics of the evaluation, separately for the pasted tardigrades and for the real ones of the same photos.
Pasted tardigrades that are detected and measured as well as the real ones look real to the model; much worse
results would point to artefacts (edges, colours, scale).

    python -m synthetic.check_realism -d datasets/synthetic_v3 -n 50
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg
import keypoints_detector.metrics as metrics
from keypoints_detector.hrnet.predict import TopDownKeypointDetector
from synthetic.compose import OUT_DIR


def main(args):
    data = Path(args.dataset)
    coco = json.loads((data / "annotations.json").read_text())
    names = [i["file_name"] for i in coco["images"]][:args.n]
    targets = metrics.coco_targets(names, data / "annotations.json")
    by_image = {i["id"]: [] for i in coco["images"]}
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann["source"] != "photo")
    pasted = np.concatenate([by_image[i["id"]] for i in coco["images"][:args.n]])
    detector = TopDownKeypointDetector(cfg.ROI_MODEL_PATH, None)
    images = [cv2.imread(str(data / "images" / name)) for name in names]
    detections = [detector.detect(image, conf=0.001) for image in images]
    detector.release_roi_model()
    predictions = []
    for image, detected in zip(images, detections):
        keep = detected["scores"] >= cfg.YOLO_CONF_THRESH
        kpts = np.zeros((len(keep), cfg.KEYPOINTS, 2), dtype=np.float32)
        kpts[keep], _ = detector.keypoints(image, detected["boxes"][keep])
        predictions.append(dict(detected, keypoints=kpts, labels=cfg.to_training_labels(detected["labels"])))
    captured = {}
    original = metrics.operating_point_metrics

    def capture(objects, false_detections, counts, group=None):
        if group is None:
            captured.update(objects)
        return original(objects, false_detections, counts, group)

    metrics.operating_point_metrics = capture
    metrics.evaluate(predictions, targets, score_thresh=cfg.YOLO_CONF_THRESH)
    objects = captured
    print("| | objects | recall | class accuracy | length error | width error | biomass error | keypoint error / diag |")
    print("|---|---|---|---|---|---|---|---|")
    for name, group in (("real (photo)", ~pasted), ("pasted", pasted)):
        for size_name, size_mask in (("all", np.ones_like(group)), ("small", objects["size"] < 75),
                                     ("medium+large", objects["size"] >= 75)):
            sel = group & size_mask
            found = sel & objects["found"]
            ok = found & np.isfinite(objects["mass_pred"]) & np.isfinite(objects["mass_true"])
            rel = lambda key: np.median(np.abs(objects[f"{key}_pred"][ok] / objects[f"{key}_true"][ok] - 1))
            print(f"| {name}, {size_name} | {sel.sum()} | {objects['found'][sel].mean():.3f} | "
                  f"{(objects['pred_label'][found] == objects['true_label'][found]).mean():.3f} | "
                  f"{rel('length'):.3f} | {rel('width'):.3f} | {rel('mass'):.3f} | "
                  f"{np.nanmean(objects['kpt_err_norm'][ok]):.4f} |")
    # per microscope profile and background (synthetic_v3): recall and class accuracy of the pasted tardigrades
    image_info = coco["images"][:args.n]
    if "microscope" in image_info[0]:
        per_object = np.concatenate([[(i["microscope"], "synthetic" if i["background"] == "synthetic" else "real")]
                                     * len(by_image[i["id"]]) for i in image_info])
        print("\n| profile | background | pasted | recall | class accuracy |\n|---|---|---|---|---|")
        for key in sorted({tuple(p) for p in per_object}):
            sel = pasted & (per_object[:, 0] == key[0]) & (per_object[:, 1] == key[1])
            found = sel & objects["found"]
            if sel.sum():
                print(f"| {key[0]} | {key[1]} | {sel.sum()} | {objects['found'][sel].mean():.3f} | "
                      f"{(objects['pred_label'][found] == objects['true_label'][found]).mean():.3f} |")
    classes = range(1, cfg.CLASSES_NUMBER)
    for name, group in (("real (photo)", ~pasted), ("pasted", pasted)):
        found = group & objects["found"]
        true, pred = objects["true_label"][found], objects["pred_label"][found]
        print(f"\n{name}: confusion (rows true, columns predicted: {', '.join(cfg.INSTANCE_CATEGORY_NAMES[1:])})")
        print(np.array([[int(((true == t) & (pred == p)).sum()) for p in classes] for t in classes]))
        print("recall per class:", {cfg.INSTANCE_CATEGORY_NAMES[t]: round(float(objects["found"][group & (objects[
            "true_label"] == t)].mean()), 3) for t in classes})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-d", "--dataset", default=str(OUT_DIR))
    parser.add_argument("-n", type=int, default=50, help="number of scenes")
    main(parser.parse_args())
