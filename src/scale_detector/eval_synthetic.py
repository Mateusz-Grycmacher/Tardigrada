"""Recall and false detections of the bar detector on the synthetic scales (synthetic/scale_bars.py), per style.

A detection (the best one of an image; rules: score >= THRESHOLD, classifier: probability >= its threshold) is a
hit when both its ends are within max(4 px, 4% of the length) of the ends of a drawn scale, in either order.

    python scale_detector/eval_synthetic.py [--classifier] [DATASET_DIR]      # default datasets/synthetic_scale
--classifier: classify_bars (the trained model) instead of detect_bars (the hand set rules)
"""
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_detector import classify_bars, detect_bars  # noqa: E402
from collect_candidates import ends_match  # noqa: E402

THRESHOLD = 2.0
DEFAULT = Path(__file__).resolve().parents[1] / "keypoints_detector/datasets/synthetic_scale"


def run(args):
    root, rec, use_classifier = args
    img = cv2.imread(str(root / "images" / rec["file"]))
    bars = classify_bars(img) if use_classifier else [b for b in detect_bars(img) if b["score"] >= THRESHOLD]
    style = rec["scales"][0]["type"] if rec["scales"] else "none"
    best = bars[0] if bars else None
    hit, err = False, None
    if best is not None and rec["scales"]:
        hit, err = ends_match(best, rec["scales"][0])
    return {"file": rec["file"], "style": style, "found": best is not None, "hit": hit,
            "end_err_px": None if err is None else round(float(err), 1),
            "score": None if best is None else round(best["score"], 2),
            "length_rel": round(float(np.linalg.norm(np.subtract(rec["scales"][0]["p2"], rec["scales"][0]["p1"]))
                                      / max(rec["width"], rec["height"])), 3) if rec["scales"] else None}


def main():
    args = [a for a in sys.argv[1:] if a != "--classifier"]
    use_classifier = "--classifier" in sys.argv
    root = Path(args[0]) if args else DEFAULT
    records = json.loads((root / "annotations.json").read_text())["images"]
    with Pool() as pool:
        rows = pool.map(run, [(root, r, use_classifier) for r in records], chunksize=8)
    with open(root / f"eval_{'classifier' if use_classifier else 'bar_detector'}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["style"]].append(r)
    print(f"{'style':12s} {'n':>5s} {'found':>7s} {'hit':>7s} {'wrong':>7s}   (found: any detection; hit: on the scale;"
          f" wrong: a detection elsewhere)")
    for style, rs in by.items():
        n = len(rs)
        found = sum(r["found"] for r in rs)
        hit = sum(r["hit"] for r in rs)
        print(f"{style:12s} {n:5d} {found / n:7.1%} {hit / n:7.1%} {(found - hit) / n:7.1%}")
    name = "classifier" if use_classifier else "bar_detector"
    print(f"-> {root / f'eval_{name}.csv'}")


if __name__ == "__main__":
    main()
