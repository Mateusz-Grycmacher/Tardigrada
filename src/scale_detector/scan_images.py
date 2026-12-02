"""Scan folders of images for scale bars and write a CSV and contact sheets of the found ones for review.

python scan_images.py [--classifier] OUT_DIR DIR [DIR ...]
--classifier: classify_bars (the trained model) instead of detect_bars (the hand set rules)"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_detector import classify_bars, detect_bars  # noqa: E402

USE_CLASSIFIER = "--classifier" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--classifier"]

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def scan(path):
    img = cv2.imread(str(path))
    if img is None:
        return str(path), []
    try:
        return str(path), classify_bars(img) if USE_CLASSIFIER else detect_bars(img)
    except Exception as e:  # one bad file must not stop the scan
        print(f"{path}: {e}", file=sys.stderr)
        return str(path), []


def tile(path, bar, size=450):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    p1, p2 = (np.array(bar["p1"]) * s).astype(int), (np.array(bar["p2"]) * s).astype(int)
    cv2.line(img, tuple(p1), tuple(p2), (0, 255, 0), 3)
    cv2.circle(img, tuple(p1), 6, (0, 0, 255), 2)
    cv2.circle(img, tuple(p2), 6, (0, 0, 255), 2)
    t = np.full((size + 30, size, 3), 255, np.uint8)
    t[30:30 + img.shape[0], :img.shape[1]] = img
    label = f"{Path(path).name} s={bar['score']:.2f} txt={bar['n_text']}"
    cv2.putText(t, label, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def contact_sheets(rows, out_dir, prefix, per_sheet=20, cols=5):
    for k in range(0, len(rows), per_sheet):
        tiles = [tile(path, bar) for path, bar in rows[k:k + per_sheet]]
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(out_dir / f"{prefix}_{k // per_sheet:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    out_dir = Path(ARGS[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for d in ARGS[1:] for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)
    with Pool() as pool:
        results = pool.map(scan, files, chunksize=8)

    found = []
    with open(out_dir / "scan.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "found", "score", "n_text", "caps", "ticks", "length_px", "thickness_px", "mask",
                     "x1", "y1", "x2", "y2"])
        for path, bars in results:
            if not bars:
                wr.writerow([path, 0] + [""] * 11)
                continue
            b = bars[0]
            wr.writerow([path, 1, f"{b['score']:.3f}", b["n_text"], int(b["caps"]), b["ticks"], f"{b['length']:.1f}",
                         f"{b['thickness']:.1f}", b["mask"], *np.round(b["p1"]).astype(int),
                         *np.round(b["p2"]).astype(int)])
            found.append((path, b))
    found.sort(key=lambda r: -r[1]["score"])
    contact_sheets(found, out_dir, "found")
    print(f"{len(found)} / {len(files)} images with a scale bar candidate -> {out_dir}")


if __name__ == "__main__":
    main()
