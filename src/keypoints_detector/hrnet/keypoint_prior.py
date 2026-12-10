"""The geometry of the annotated skeletons, for topdown.PRIOR (structured decoding): fitted on the train split.

    python -m keypoints_detector.hrnet.keypoint_prior      # prints the values to copy to topdown.PRIOR
"""
import json
from pathlib import Path

import numpy as np

import keypoints_detector.config as cfg


def fit_prior(annotation_file=cfg.ANNOTATION_FILE_PATH, split_file=Path(cfg.SPLITS_DIR) / "train.txt"):
    coco = json.loads(Path(annotation_file).read_text())
    names = set(Path(split_file).read_text().splitlines()) - {""}
    image_names = {img["id"]: img["file_name"] for img in coco["images"]}
    kpts = np.array([np.array(a["keypoints"], dtype=np.float64).reshape(-1, 3)[:, :2] for a in coco["annotations"]
                     if image_names[a["image_id"]] in names])
    segments = np.linalg.norm(np.diff(kpts[:, :5], axis=1), axis=2)
    length = segments.sum(1)
    shares = segments / length[:, None]
    width = np.linalg.norm(kpts[:, 5] - kpts[:, 6], axis=1)
    tangent = kpts[:, 4] - kpts[:, 2]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    centre = (kpts[:, 5] + kpts[:, 6]) / 2
    offset = centre - kpts[:, 3]
    along = (offset * tangent).sum(1) / width
    across = (tangent[:, 0] * offset[:, 1] - tangent[:, 1] * offset[:, 0]) / width
    side = np.sign(tangent[:, 0] * (kpts[:, 5] - centre)[:, 1] - tangent[:, 1] * (kpts[:, 5] - centre)[:, 0])
    log_ratio = np.log(width / length)
    return {"segments_mean": shares.mean(0).round(3).tolist(), "segments_sd": shares.std(0).round(3).tolist(),
            "log_ratio_mean": round(float(log_ratio.mean()), 3), "log_ratio_sd": round(float(log_ratio.std()), 3),
            "centre_along_mean": round(float(along.mean()), 3), "centre_along_sd": round(float(along.std()), 3),
            "centre_across_mean": round(float(across.mean()), 3), "centre_across_sd": round(float(across.std()), 3),
            "side_6": int(np.sign(side.sum()))}


if __name__ == "__main__":
    print(fit_prior())
