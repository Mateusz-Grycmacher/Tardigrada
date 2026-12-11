#!/usr/bin/env python3
import argparse
import logging
import time
import traceback
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import ujson

import keypoints_detector.config as cfg
from keypoints_detector.morphometry import biomass, calc_dimensions, spline_points
from keypoints_detector.hrnet.predict import TopDownKeypointDetector, default_pose_model_path, \
    predict as predict_yolo_hrnet
from keypoints_detector.yolo.predict import load_model as load_yolo, predict as predict_yolo
from scale_detector.scale_detector import read_scale
from version import VERSION


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", type=Path, default="./keypoints_detector/datasets/test",
                        help="Input images directory.")
    parser.add_argument("-o", "--output_dir", type=Path, default="../results/",
                        help="Outputs directory.")

    return parser.parse_args()


def fit_spline(bbox, points, keypoints_num, queue, method="quadratic", num_pts_inter=30):
    try:
        pts = spline_points(points, keypoints_num, method=method, num_pts_inter=num_pts_inter)
    except:
        error = "\nBspline error! No points correction added!\n" + traceback.format_exc()
        logging.error(error)
        queue.put(error)
        box = np.array(bbox)
        pts = np.reshape(box, ((box.size // 2), 2))

    return pts


def calculate_mass(predicted, scale, img_path, curve_fit_algorithm="quadratic", queue=None):
    """'Curve fit algorithms: [slinear', 'quadratic', 'cubic]'"""

    if len(scale["bbox"]) == 0 or max(abs(scale["bbox"][0] - scale["bbox"][2]),
                                      abs(scale["bbox"][1] - scale["bbox"][3])) == 0:
        error = f"[Error!] Empty scale bbox or scale length equals zero for image {img_path}"
        logging.error(error)
        if queue is not None:
            queue.put(str(error) + "\n")
        return pd.DataFrame(columns=["img_path", "id", "class", "length", "width", "biomass"]), []

    # the bar is the longer side of its box: a level bar or a vertical one
    x1, y1, x2, y2 = scale["bbox"]
    scale_ratio = scale["um"] / max(abs(x1 - x2), abs(y1 - y2))
    results = []
    lengths_points = []

    for i, (bbox, points) in enumerate(zip(predicted["bboxes"], predicted["keypoints"])):
        length_pts = fit_spline(bbox, points, cfg.KEYPOINTS, queue, method=curve_fit_algorithm)
        lengths_points.append(length_pts)
        length, width = calc_dimensions(length_pts, points[-2:], scale_ratio)
        class_name = cfg.ANNOTATION_CLASSES[predicted["labels"][i]]

        if np.isfinite(length) and np.isfinite(width) and width > 0:
            # Heterotardigrada have a different equation
            mass = float(biomass(length, width, cfg.is_heterotardigrada(class_name)))  # [ug]

            info = {
                "id": i,
                "img_path": img_path,
                "class": class_name,
                "group": cfg.training_class(class_name),
                "length": length,
                "width": width,
                "biomass": mass,
                "score": float(predicted["scores"][i]) if "scores" in predicted else np.nan,
                "suspect": bool(predicted["suspect"][i]) if "suspect" in predicted else False,
                "um_per_px": scale_ratio,
                "spline": curve_fit_algorithm,
                "fitted_points": length_pts.tolist()
            }

            results.append(info)

    return pd.DataFrame(results), lengths_points


def prepare_paths(args):
    args.output_dir.mkdir(exist_ok=True, parents=True)
    images_extensions = ("png", "tif", "jpg", "jpeg")

    images_paths = []
    for ext in images_extensions:
        ext_paths = list(args.input_dir.glob(f"*.{ext}"))
        images_paths.extend(ext_paths)

    return images_paths


def log_error_and_queue(queue, info):
    logging.error(info)
    queue.put(str(info) + "\n")


TOP_DOWN = ("yolo_hrnet", "yolo_dinov2")  # YOLO boxes, then a keypoint model in a crop of each box


def run_inference(args, queue, stop, model_name="yolo_hrnet", image_scale=None, scale_method="classifier",
                  structured=True):
    """structured: the top-down models decode the heatmaps with the skeleton prior (hrnet/topdown.structured_decode)."""
    images_paths = prepare_paths(args)

    inference_params = {
        "yolo": {
            "model": load_yolo,
            "function": predict_yolo
        },

        "yolo_hrnet": {
            "model": partial(TopDownKeypointDetector, structured=structured),
            "function": predict_yolo_hrnet
        },

        "yolo_dinov2": {
            "model": partial(TopDownKeypointDetector, structured=structured,
                             pose_model_path=default_pose_model_path(cfg.DINOV2_MODEL_PATH)),
            "function": predict_yolo_hrnet
        }
    }

    model = inference_params[model_name]["model"]()

    detections = {}
    if model_name in TOP_DOWN:
        # two stages: the boxes of all photos first, then the detector leaves the GPU memory for the keypoint model
        for i, img_path in enumerate(images_paths, start=1):
            if stop():
                break
            detections[img_path] = model.detect(cv2.imread(str(img_path), 1))
            queue.put(f"[{i}/{len(images_paths)}] Objects detected: {str(img_path)}\n")
        model.release_roi_model()

    for i, img_path in enumerate(images_paths, start=1):
        if stop():
            queue.put("Processing stopped.\n")
            break

        try:
            img = cv2.imread(str(img_path), 1)

            # each image can have a different magnification, so the scale is read per image
            if image_scale is not None:
                scale = image_scale
            else:
                scale = read_scale(img, device=cfg.DEVICE, method=scale_method)[0]

            if img_path in detections:
                predicted = inference_params[model_name]["function"](model, img, detections[img_path])
            else:
                predicted = inference_params[model_name]["function"](model, img)

            out_dict = {
                "path": str(img_path),
                "scale_bbox": scale["bbox"],
                "scale_value": scale["um"],
                # how the photo was processed, for the report
                "inference": {"version": VERSION, "model": model_name,
                              "skeleton_prior": structured if model_name in TOP_DOWN else None,
                              "scale_method": "given" if image_scale is not None else scale_method},
                "annotations": []
            }

            for j in range(len(predicted["labels"])):
                result_dict = {
                    "label": int(predicted["labels"][j]),
                    "bbox": predicted["bboxes"][j].tolist(),
                    "keypoints": predicted["keypoints"][j].tolist(),
                    "score": float(predicted["scores"][j])
                }
                if "suspect" in predicted:  # YOLO + HRNet: a skeleton that breaks the usual geometry, to be checked
                    result_dict["suspect"] = bool(predicted["suspect"][j])
                out_dict["annotations"].append(result_dict)

            out_path = args.output_dir / (img_path.stem + ".json")
            ujson.dump(out_dict, out_path.open("w"))
            queue.put(f"[{i}/{len(images_paths)}] Image inferenced: {str(img_path)}\n")

        except:
            log_error_and_queue(queue, traceback.format_exc())

    if not stop():
        queue.put(f"Inference finished.\n")


def run_calc_mass(args, queue, stop, curve_fit_algorithm="quadratic"):
    json_paths = list(args.output_dir.glob(f"*.json"))
    frames = []

    for i, json_path in enumerate(json_paths, start=1):
        if stop():
            queue.put("Processing stopped.\n")
            break

        try:
            annotation_dict = ujson.load(json_path.open("r"))
            img_path = Path(annotation_dict["path"])
        except Exception as e:  # not a file of the inference (or broken): skip it
            log_error_and_queue(queue, f"[Error!] Skipping {json_path}: {e}")
            continue
        image_scale = {
            "um": annotation_dict.get("scale_value") or 0.0,
            "bbox": annotation_dict.get("scale_bbox") or []
        }
        predicted = {"keypoints": [], "bboxes": [], "labels": [], "scores": [], "suspect": []}

        for annot in annotation_dict["annotations"]:
            predicted["keypoints"].append(annot["keypoints"])
            predicted["bboxes"].append(annot["bbox"])
            predicted["labels"].append(annot["label"])
            predicted["scores"].append(annot.get("score", np.nan))  # nan: added by hand in the correction tool
            predicted["suspect"].append(annot.get("suspect", False))

        predicted["keypoints"] = np.round(predicted["keypoints"], 0)
        results_df, lengths_points = calculate_mass(predicted, image_scale, str(img_path),
                                                    curve_fit_algorithm, queue)
        frames.append(results_df)
        queue.put(f"[{i}/{len(json_paths)}] Mass calculated: {str(img_path)}\n")

    # photos without tardigrades give empty frames, which pandas does not want in a concat (FutureWarning)
    filled = [frame for frame in frames if not frame.empty]
    df = pd.concat(filled) if filled else (frames[0] if frames else pd.DataFrame())
    df.to_csv(args.output_dir / "results.csv", index=False)

    if not stop():
        queue.put(f"Mass calculation finished.\n")


def visualize(args):
    images_paths = prepare_paths(args)
    model = TopDownKeypointDetector()

    for img_path in images_paths:
        try:
            start = time.time()
            img = cv2.imread(str(img_path), 1)
            image_scale, img = read_scale(img, device="cpu", visualize=True, method="classifier")
            predicted = predict_yolo_hrnet(model, img, model.detect(img))
            results_df, lengths_points = calculate_mass(predicted, image_scale, img_path)

            img = predicted["image"]

            if not results_df.empty:
                mass_total = results_df["biomass"].sum()
                mass_mean = results_df["biomass"].mean()
                mass_std = results_df["biomass"].std()

                print(f"image path: {img_path}\n"
                      f"Image scale: {image_scale}\n"
                      f"Image total mass: {mass_total} ug\n"
                      f"{'-' * 50}")
                print(F"Image processed: {str(img_path)}\n")
                shift, dec = 50, 5  # shift the text from the border, round to 5 decimal places
                info_dict = {"scale": (f"Scale: {image_scale['um']} um", (shift, shift)),
                             "number": (f"Animal number: {predicted['bboxes'].shape[0]}", (shift, 100)),
                             "mass": (f"Total biomass: {round(mass_total, dec)} ug", (shift, 150)),
                             "mean": (f"Animal mass mean: {round(mass_mean, dec)} ug", (shift, 200)),
                             "std": (f"Animal mass std: {round(mass_std, dec)} ug", (shift, 250))}

                for text, position in info_dict.values():
                    img = cv2.putText(img, text, position,
                                      cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

                for pts in lengths_points:
                    pts_round = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
                    img = cv2.polylines(img, [pts_round], False, (0, 255, 255), 2)

                for pts in predicted["keypoints"]:
                    width_points = pts[-2:].astype(np.int32)
                    img = cv2.line(img, tuple(width_points[0]), tuple(width_points[1]),
                                   color=(0, 255, 255), thickness=2)

            else:
                print(f"{'-' * 50}"
                      f"Mass calculation results empty for file: {str(img_path)}"
                      f"{'-' * 50}")

            print(f"\nInference time: {time.time() - start}\n")

            # results_df.to_csv(args.output_dir / f"{img_path.stem}_results.csv")
            # cv2.imwrite(str(args.output_dir / f"{img_path.stem}_results.jpg"), img)

            cv2.imshow('predicted', cv2.resize(img, (1400, 700)))
            cv2.waitKey(20000)

        except Exception as e:
            print(traceback.format_exc())

    print(f"\nProcessing finished.\n")


if __name__ == '__main__':
    visualize(parse_args())
