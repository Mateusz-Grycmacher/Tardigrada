"""The bar candidates (bar_detector.candidates) of a set of images with their features, as a CSV for training the
scale bar classifier (train_classifier.py).

    python scale_detector/collect_candidates.py synthetic OUT.csv [DATASET_DIR]
        synthetic scales (synthetic/scale_bars.py); label 1: a candidate on a drawn bar (style bar or box_270)
    python scale_detector/collect_candidates.py dirs OUT.csv DIR [DIR ...]
        any images, no labels (label empty)
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_detector import MASK_NAMES as MASKS, candidates  # noqa: E402

FEATURES = ["length_rel", "thickness_rel", "straight", "caps", "ticks", "contrast", "bar_std", "ring_std", "end_ext",
            "edge_width", "halo", "flat", "drawn", "n_similar", "n_text", "edge_dist", "corner_dist", "axis_angle"]
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def ends_match(bar, gt):
    """Both ends within max(4 px, 4% of the length) of the drawn ends, in either order"""
    p1, p2, g1, g2 = (np.array(v, float) for v in (bar["p1"], bar["p2"], gt["p1"], gt["p2"]))
    tol = max(4.0, 0.04 * np.linalg.norm(g2 - g1))
    d = min(max(np.linalg.norm(p1 - g1), np.linalg.norm(p2 - g2)),
            max(np.linalg.norm(p1 - g2), np.linalg.norm(p2 - g1)))
    return d <= tol, d


def row(path, bar, label, style):
    r = {"file": str(path), "style": style, "label": label}
    r.update({f: float(bar[f]) for f in FEATURES})
    r.update({f"mask_{m}": int(bar["mask"] == m) for m in MASKS})
    r.update({"x1": bar["p1"][0], "y1": bar["p1"][1], "x2": bar["p2"][0], "y2": bar["p2"][1]})
    return r


def from_synthetic(args):
    root, rec = args
    path = root / "images" / rec["file"]
    scales = rec["scales"]
    style = scales[0]["type"] if scales else "none"
    rows, hit = [], False
    for bar in candidates(cv2.imread(str(path))):
        on = style in ("bar", "box_270") and ends_match(bar, scales[0])[0]
        hit |= on
        rows.append(row(path, bar, int(on), style))
    return rows, style, hit


def from_dir(path):
    img = cv2.imread(str(path))
    return [] if img is None else [row(path, bar, "", "") for bar in candidates(img)]


def write(rows, out):
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    with Pool() as pool:
        if mode == "synthetic":
            root = Path(sys.argv[3]) if len(sys.argv) > 3 else \
                Path(__file__).resolve().parents[1] / "keypoints_detector/datasets/synthetic_scale"
            records = json.loads((root / "annotations.json").read_text())["images"]
            res = pool.map(from_synthetic, [(root, r) for r in records], chunksize=8)
            rows = [r for rs, _, _ in res for r in rs]
            for style in ("bar", "box_270"):
                n = sum(s == style for _, s, _ in res)
                print(f"{style}: the drawn bar among the candidates in {sum(h for _, s, h in res if s == style)} / {n}")
        else:
            files = sorted(p for d in sys.argv[3:] for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)
            rows = [r for rs in pool.map(from_dir, files, chunksize=8) for r in rs]
    write(rows, out)
    print(f"{len(rows)} candidates -> {out}")


if __name__ == "__main__":
    main()
