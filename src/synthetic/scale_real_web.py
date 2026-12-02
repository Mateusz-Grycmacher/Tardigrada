"""A small set of real scale bars of the internet photos (open_web), without the repeats of one series: the photos on
which the scale detector found a bar (results/scale_scan, checked by eye), grouped by the author of the photo and the
colour of the bar (one author mostly keeps one microscope and one program for the scale); at most PER_LOOK of each
group are kept. A real check of what was tuned on the synthetic scales (scale_bars.py): the bars are the found ones,
so it measures false detections and the accuracy of the end points, not the missed bars.

    python -m synthetic.scale_real_web      # datasets/scale_assets_270/real_web.json and a contact sheet
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCAN = REPO / "results/scale_scan"
OPEN_WEB = REPO / "src/keypoints_detector/datasets/open_web"
OUT = REPO / "src/keypoints_detector/datasets/scale_assets_270"
# found, but not scale bars (checked by eye): a needle and the controls of a phone screenshot
NOT_BARS = {"inat_750289561.jpg", "inat_179403225.jpg", "inat_551657417.jpg", "inat_256556671.jpg",
            "inat_497356528.jpg"}
PER_LOOK = 2


def main():
    with open(SCAN / "scan_found.csv") as f:
        rows = [r for r in csv.DictReader(f) if float(r["score"]) >= 2.0 and Path(r["file"]).name not in NOT_BARS]
    with open(OPEN_WEB / "manifest.csv") as f:
        author = {r["file"]: r["author"] for r in csv.DictReader(f)}
    groups, kept = defaultdict(int), []
    for r in rows:
        key = (author.get(r["file"], r["file"]), r["mask"])
        groups[key] += 1
        if groups[key] <= PER_LOOK:
            kept.append({"file": r["file"], "p1": [float(r["x1"]), float(r["y1"])],
                         "p2": [float(r["x2"]), float(r["y2"])], "value_um": None,
                         "look": list(groups).index(key)})
    (OUT / "real_web.json").write_text(json.dumps(kept, indent=1))

    tiles = []
    for k in kept:
        img = cv2.imread(str(OPEN_WEB / k["file"]))
        c = (np.array(k["p1"]) + k["p2"]) / 2
        h = int(max(40, np.linalg.norm(np.subtract(k["p2"], k["p1"]))))
        x0, y0 = int(max(0, c[0] - h)), int(max(0, c[1] - h))
        crop = img[y0:int(c[1] + h), x0:int(c[0] + h)]
        s = 180 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s)
        t = np.full((200, 180, 3), 255, np.uint8)
        t[20:20 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f"g{k['look']} {Path(k['file']).stem[5:]}", (2, 14), 0, 0.4, (0, 0, 0), 1)
        tiles.append(t)
    while len(tiles) % 10:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(str(OUT / "real_web.jpg"), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
    print(f"{len(rows)} found bars, {len(groups)} looks, {len(kept)} kept -> {OUT / 'real_web.json'}")


if __name__ == "__main__":
    main()
