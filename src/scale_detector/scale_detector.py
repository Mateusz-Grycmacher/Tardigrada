import re
from functools import lru_cache

import cv2
import numpy as np
from easyocr import Reader

import keypoints_detector.config as cfg


@lru_cache(maxsize=2)
def get_reader(gpu=False):
    # the executable has the OCR models in models/easyocr, so it works offline; otherwise ~/.EasyOCR (downloaded once)
    if cfg.FROZEN:
        return Reader(['en'], gpu=gpu, model_storage_directory=str(cfg.MODELS_DIR / "easyocr"), download_enabled=False)
    return Reader(['en'], gpu=gpu)


def change_to_um(text):
    """Scale text (e.g. "200 um", "0,5 mm", "1000 m" when the OCR missed the "µ") in um, None if it is not a scale"""
    scales = {"um": 1, "µm": 1, "mm": 1000, "cm": 10000, "m": 1}  # a single "m" after a number: "µ" not read
    text = "".join(text.split()).replace(",", ".")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(um|µm|mm|cm|m)", text)
    if match is None:
        return None
    return float(match.group(1)) * scales[match.group(2)]


def calc_overlap_perc(bbox1, bbox2):
    x11, x12, y11, y12 = bbox1
    x21, x22, y21, y22 = bbox2
    s1 = (abs(x11 - x12) * abs(y11 - y12))
    si = max(0, min(x12, x22) - max(x11, x21)) * max(0, min(y12, y22) - max(y11, y21))
    su = s1 - si
    return 1 if su == 0 else si / su


def filter_cnts(cnts, scale_pts):
    cnts_filtered = []
    bboxes_fit = []
    bboxes = []
    p1, p2, p3, p4, = scale_pts
    l, h = abs(p1[0] - p2[0]), abs(p1[1] - p4[1])
    text_len = max(l, h)

    for cnt in cnts:
        rect = cv2.boundingRect(cnt)
        bbox_len = rect[2] if text_len == l else rect[3]
        if bbox_len < text_len:
            continue

        bbox1 = [p1[0], p2[0], p1[1], p4[1]]
        bbox2 = [rect[0], rect[0] + rect[2], rect[1], rect[1] + rect[3]]
        overlap_perc = calc_overlap_perc(bbox1, bbox2)
        if overlap_perc > 0.5:
            continue

        rect_tilted = cv2.minAreaRect(cnt)
        if rect_tilted[1][0] == 0 or rect_tilted[1][1] == 0:
            continue

        if 0.5 < rect_tilted[1][0] / rect_tilted[1][1] < 2:
            continue

        bboxes.append(rect)
        cnts_filtered.append(cnt)
        bboxes_fit.append(rect_tilted)

    return cnts_filtered, bboxes_fit, bboxes


def simple_segmenter(img, scale_pts):
    """Contours of the scale bar near the text: a bright field around the bar (the usual style), else a dark bar"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for thresh_type in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, thresh = cv2.threshold(gray, 150 if thresh_type == cv2.THRESH_BINARY else 100, 255, thresh_type)
        cnts, hier = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        cnts, bboxes_fit, bboxes = filter_cnts(cnts, scale_pts)
        if bboxes:
            break

    return cnts, bboxes_fit, bboxes, thresh


def select_bbox(bboxes, scale_pts, img):
    p1, p2, p3, p4 = scale_pts
    x_c = abs(p1[0] - p2[0]) / 2 + p1[0]
    y_c = abs(p1[1] - p4[1]) / 2 + p1[1]
    text_center = np.array([x_c, y_c])

    def calc_dist(bbox):
        x, y, w, h = bbox
        bbox_center = np.array([round(x + w / 2), round(y + h / 2)])
        return np.power(np.sum((bbox_center - text_center) ** 2), 0.5)

    return min(bboxes, key=calc_dist)



def read_scale(img, device="cpu", visualize=False, method="contours"):
    """The scale of the image: {"um": value, "bbox": [x1, y1, x2, y2] of the bar} ({"um": 0, "bbox": []} if not
    found) and the image with the scale drawn when visualize (else None).
    method: "contours" (the value text first, then a contour near it) or "classifier" (the bar first, found by the
    model of bar_detector at any angle, colour and style, then its value read next to it)"""
    if method == "classifier":
        return read_scale_bar(img, device=device, visualize=visualize)
    reader = get_reader(gpu=device in ("gpu", "cuda"))
    result = reader.readtext(img,
                             allowlist=["u", "m", "c", ".", ","] + [str(i) for i in range(10)],
                             slope_ths=5,
                             width_ths=5)

    text_threshold = 0.8

    # the texts that are a scale value with a unit
    result = [res for res in result if res[2] >= text_threshold and change_to_um(res[1]) is not None]

    if len(result) == 0:
        return {"um": 0, "bbox": []}, img

    cnts, bboxes_fit, bboxes, thresh = simple_segmenter(img, result[0][0])
    if len(bboxes) == 0:
        return {"um": 0, "bbox": []}, img

    scale_value = change_to_um(result[0][1])
    x, y, w, h = select_bbox(bboxes, result[0][0], img)
    output = {"um": scale_value, "bbox": [x, y, x + w, y + h]}

    if visualize:
        img = cv2.rectangle(img.copy(), (x, y), (x + w, y + h), (0, 0, 255), 2)
        img = cv2.putText(img, 'scale', (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        return output, img

    return output, None


def bar_window(img, bar):
    """The surroundings of a bar rotated so that the bar is level (its value is above, below, beside or inside it),
    and the scale factor from the image to the window"""
    p1, p2 = np.array(bar["p1"], float), np.array(bar["p2"], float)
    if p2[0] < p1[0]:
        p1, p2 = p2, p1
    L = np.linalg.norm(p2 - p1)
    angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    # the text is about as tall as a fifth of the bar or less; small bars are enlarged for the OCR
    k = float(np.clip(400 / L, 1.0, 4.0))
    half_w, half_h = 1.1 * L, 0.5 * L + bar["thickness"]
    c = (p1 + p2) / 2
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), angle, k)
    M[:, 2] += np.array([half_w, half_h]) * k - c
    size = (int(2 * half_w * k), int(2 * half_h * k))
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def read_bar_value(img, bar, reader, min_conf=0.4):
    """The value in um written next to a bar, None if not read"""
    window = bar_window(img, bar)
    best = None
    for w in (window, cv2.rotate(window, cv2.ROTATE_180)):  # a vertical bar may have its text either way up
        for _, text, conf in reader.readtext(w, allowlist=list("umcµ.,0123456789 "), slope_ths=0.5, width_ths=1.0):
            value = change_to_um(text)
            if value is not None and value > 0 and conf >= min_conf and (best is None or conf > best[1]):
                best = (value, conf)
        if best is not None:
            break
    return None if best is None else best[0]


def read_scale_bar(img, device="cpu", visualize=False, max_bars=3):
    """The scale from the bar found by the classifier (bar_detector.classify_bars) and the value next to it; the
    bbox spans the bar, so its longer side is the bar length"""
    from scale_detector.bar_detector import classify_bars

    reader = get_reader(gpu=device in ("gpu", "cuda"))
    for bar in classify_bars(img)[:max_bars]:
        value = read_bar_value(img, bar, reader)
        if value is None:
            continue
        (x1, y1), (x2, y2) = bar["p1"], bar["p2"]
        t = bar["thickness"] / 2
        x, y = int(round(min(x1, x2))), int(round(min(y1, y2) - t))
        xe, ye = int(round(max(x1, x2))), int(round(max(y1, y2) + t))
        output = {"um": value, "bbox": [x, y, xe, ye]}
        if not visualize:
            return output, None
        vis = cv2.line(img.copy(), (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
        vis = cv2.putText(vis, f"scale {value:g} um", (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1,
                          (255, 0, 0), 2, cv2.LINE_AA)
        return output, vis
    return {"um": 0, "bbox": []}, img if visualize else None
