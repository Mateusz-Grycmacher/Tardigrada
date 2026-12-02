"""Real scale bars cut from dataset_270 (a white box with a black bar and its value in a corner), to be pasted by
scale_bars.py, and the background rectangles of its photos without a scale.

    python -m synthetic.scale_assets            # datasets/scale_assets_270/{boxes/*.png,assets.json}

Each box: the white field around the bar found by scale_detector.bar_detector, with the bar end points inside it.
The values were read by eye from the boxes (scale_values_270.json, source photo -> um)."""
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/scale_detector"))
from bar_detector import detect_bars  # noqa: E402

DATASET = REPO / "src/keypoints_detector/datasets/dataset_270/images"
OUT = REPO / "src/keypoints_detector/datasets/scale_assets_270"
VALUES = Path(__file__).with_name("scale_values_270.json")  # source photo -> scale value [um], read by eye


def find_box(img, bar):
    """The light box around the bar: the bright connected region next to it; None if it is not a small box"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p1, p2 = np.array(bar["p1"]), np.array(bar["p2"])
    e1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    e2 = np.array([-e1[1], e1[0]])
    light = (gray > 200).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    for s in (1, -1):
        x, y = np.round((p1 + p2) / 2 + s * e2 * (bar["thickness"] / 2 + 3)).astype(int)
        if not (0 <= x < img.shape[1] and 0 <= y < img.shape[0]) or labels[y, x] == 0:
            continue
        bx, by, bw, bh, _ = stats[labels[y, x]]
        if bw < 0.3 * img.shape[1] and bh < 0.3 * img.shape[0] and bw >= bar["length"]:
            return int(bx), int(by), int(bw), int(bh)
    return ink_box(gray, bar, p1, p2, e2)


def ink_box(gray, bar, p1, p2, e2):
    """When the box merges with a white background: the bar and the dark text next to it, with a margin"""
    L, H, W = bar["length"], gray.shape[0], gray.shape[1]
    pts = [p1, p2, p1 + e2 * 0.6 * L, p2 + e2 * 0.6 * L, p1 - e2 * 0.6 * L, p2 - e2 * 0.6 * L]
    x0, y0 = np.clip(np.min(pts, axis=0).astype(int), 0, [W, H])
    x1, y1 = np.clip(np.max(pts, axis=0).astype(int), 0, [W, H])
    ink = (gray[y0:y1, x0:x1] < 128).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = [s for s in stats[1:] if s[4] >= 5 and max(s[2], s[3]) < 0.5 * L or max(s[2], s[3]) >= 0.9 * L]
    if not keep:
        return None
    ks = np.array(keep)
    bx0, by0 = ks[:, 0].min() + x0, ks[:, 1].min() + y0
    bx1, by1 = (ks[:, 0] + ks[:, 2]).max() + x0, (ks[:, 1] + ks[:, 3]).max() + y0
    m = int(0.08 * L)
    bx0, by0, bx1, by1 = max(0, bx0 - m), max(0, by0 - m), min(W, bx1 + m), min(H, by1 + m)
    if bx1 - bx0 > 0.3 * W or by1 - by0 > 0.3 * H:
        return None
    return int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0)


def main():
    parser = ArgumentParser()
    parser.add_argument("-o", "--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    (out / "boxes").mkdir(parents=True, exist_ok=True)

    values = json.loads(VALUES.read_text()) if VALUES.is_file() else {}
    boxes, backgrounds = [], []
    for path in sorted(p for p in DATASET.iterdir() if p.suffix.lower() in (".jpg", ".tif", ".tiff", ".png")):
        img = cv2.imread(str(path))
        bars = [b for b in detect_bars(img) if b["score"] >= 2.0]
        box = find_box(img, bars[0]) if bars else None
        H, W = img.shape[:2]
        if box is None:
            # no scale: the whole photo is a background (checked by eye: the photos without a found bar have none)
            if not bars:
                backgrounds.append({"file": path.name, "rect": [0, 0, W, H]})
            continue
        bx, by, bw, bh = box
        m = 2
        x0, y0, x1, y1 = max(0, bx - m), max(0, by - m), min(W, bx + bw + m), min(H, by + bh + m)
        crop = img[y0:y1, x0:x1]
        p1, p2 = np.array(bars[0]["p1"]) - [x0, y0], np.array(bars[0]["p2"]) - [x0, y0]
        name = f"{len(boxes):03d}.png"
        cv2.imwrite(str(out / "boxes" / name), crop)
        boxes.append({"box": name, "source": path.name, "p1": p1.round(1).tolist(), "p2": p2.round(1).tolist(),
                      "thickness": round(bars[0]["thickness"], 1), "image_size": [W, H],
                      "value_um": values.get(path.name)})
        # the photo above the box (boxes sit in a bottom corner) is a background without a scale
        backgrounds.append({"file": path.name, "rect": [0, 0, W, max(0, y0 - 4)]})

    mark_duplicates(boxes, out)
    (out / "assets.json").write_text(json.dumps({"boxes": boxes, "backgrounds": backgrounds}, indent=1))
    print(f"{len(boxes)} boxes ({sum(b['value_um'] is None for b in boxes)} without a value, "
          f"{sum(b['keep'] for b in boxes)} kept in {len({b['look'] for b in boxes})} looks), "
          f"{len(backgrounds)} backgrounds -> {out}")


def mark_duplicates(boxes, out, per_look=2):
    """Boxes of one look (the same value, shape of the box, bar length in its photo and picture) are mostly one
    microscope setting repeated over a series of photos: keep at most per_look of each (b['keep'])"""
    looks = []  # (value, aspect, rel length, picture vector)
    for b in boxes:
        img = cv2.cvtColor(cv2.imread(str(out / "boxes" / b["box"])), cv2.COLOR_BGR2GRAY)
        v = cv2.resize(img, (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        v = (v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-6)
        aspect = img.shape[1] / img.shape[0]
        rel = np.linalg.norm(np.subtract(b["p2"], b["p1"])) / b["image_size"][0]
        for k, (val, a, r, c) in enumerate(looks):
            if val == b["value_um"] and abs(a - aspect) < 0.1 * a and abs(r - rel) < 0.1 * r and float(v @ c) > 0.9:
                b["look"] = k
                break
        else:
            b["look"] = len(looks)
            looks.append((b["value_um"], aspect, rel, v))
    counts = {}
    for b in boxes:
        counts[b["look"]] = counts.get(b["look"], 0) + 1
        b["keep"] = counts[b["look"]] <= per_look


if __name__ == "__main__":
    main()
