"""Synthetic scales on microscope photos without one, with exact labels (bar end points, value), to measure and tune
the scale detection (scale_detector) on the styles seen on the internet photos:

- box_270: a real scale box of dataset_270 (scale_assets.py), white with a black bar with caps and "200 um"; at most
  two of each look (the boxes of a series of photos are the same);
- bar: a bar drawn by software: black, white or coloured, thin to thick, plain, with end caps or with ticks, on its
  own or on a filled box (white, black, grey, see-through, with a frame), with its value above, below, beside or
  inside it ("200 um", "200µm", "0,5 mm", "100" ...) in several fonts, sometimes another line of text ("Bright field
  40x Objective"); mostly horizontal in a corner, also vertical, at any angle or in the middle;
- reticle: an eyepiece scale seen through the microscope (thin dark lines, a little blurred): a graduated line at any
  angle, sometimes a crosshair with a second one and a circle; its value is unknown (value_um null), the label gives
  the first and the last tick and the number of divisions;
- edge_ruler: the ruler of a camera software along the bottom (and left) edge, with "1 DIV: 0.01mm";
- none: no scale, to count false detections.

The classes (STYLES) are equally many: image i gets STYLES[i % 5].

Backgrounds: the photos of dataset_270 without their scale box (scale_assets.py) and procedural ones
(background.py). Not the internet photos (open_web): they are only for checking.

    python -m synthetic.scale_bars -n 24 --preview -o /tmp/scale_preview     # a contact sheet to check first
    python -m synthetic.scale_bars -n 3000                                   # datasets/synthetic_scale/
"""
import json
import multiprocessing as mp
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from synthetic.background import synthetic_background

REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / "src/keypoints_detector/datasets"
ASSETS = DATASETS / "scale_assets_270"

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/lato/Lato-Regular.ttf", "/usr/share/fonts/truetype/lato/Lato-Bold.ttf",
         "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
         "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"]
FONTS = [f for f in FONTS if Path(f).is_file()]

# equal numbers of each class: image i gets STYLES[i % len(STYLES)]
STYLES = ["bar", "box_270", "reticle", "edge_ruler", "none"]
BACKGROUNDS = {"dataset_270": 0.6, "synthetic": 0.4}
VALUES_UM = [5, 10, 20, 25, 30, 40, 50, 60, 80, 100, 100, 200, 200, 250, 300, 500, 500, 1000, 2000]
COLOURS = {"black": (0, 0, 0), "white": (255, 255, 255), "red": (0, 0, 230), "blue": (230, 40, 20),
           "yellow": (0, 230, 255), "magenta": (200, 0, 200), "green": (0, 200, 0), "grey": (90, 90, 90)}
EXTRA_TEXT = ["Bright field   40x Objective", "Polarizing filters", "SBBG-SR_000224", "Oblique illumination",
              "10x Objective", "DIC 100x", "Fig. 2", "scale bar"]
SS = 3  # supersampling of the drawn scales (anti-aliased edges like the ones of the software)


# ---------------------------------------------------------------------------------------------------- backgrounds

class Backgrounds:
    def __init__(self):
        assets = json.loads((ASSETS / "assets.json").read_text())
        self.rects = [(DATASETS / "dataset_270/images" / b["file"], b["rect"]) for b in assets["backgrounds"]
                      if b["rect"][3] - b["rect"][1] > 300]

    def sample(self, rng):
        kind = rng.choice(list(BACKGROUNDS), p=list(BACKGROUNDS.values()))
        if kind == "synthetic":
            side = int(rng.uniform(1200, 2560))
            img = synthetic_background(rng, size=(int(side * rng.choice([0.75, 0.5625, 1.0])), side))
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.dtype != np.uint8 else img
            return kind, "procedural", img
        path, (x0, y0, x1, y1) = self.rects[rng.integers(len(self.rects))]
        img = cv2.imread(str(path))[y0:y1, x0:x1]
        # a random crop of most of it, the longer side 1000-2560 px
        h, w = img.shape[:2]
        f = rng.uniform(0.7, 1.0)
        ch, cw = int(h * f), int(w * f)
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        img = img[y:y + ch, x:x + cw]
        s = rng.uniform(1000, 2560) / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        return kind, str(path.relative_to(REPO)), img


# ---------------------------------------------------------------------------------------------------- drawing

def value_text(value_um, rng):
    """The label of a value as written on scale bars"""
    form = rng.choice(["um", "um_nospace", "greek", "ascii", "mm", "number"], p=[0.4, 0.15, 0.12, 0.13, 0.12, 0.08])
    if form == "mm" and value_um >= 100:
        v = value_um / 1000
        num = f"{v:g}"
        return (num.replace(".", ",") if rng.random() < 0.4 else num) + rng.choice([" mm", "mm"])
    num = str(value_um)
    return {"um": f"{num} µm", "um_nospace": f"{num}µm", "greek": f"{num} μm", "ascii": f"{num} um",
            "mm": f"{num} µm", "number": num}[form]


def contrast_colour(bg_bgr, rng, allow_colour=True):
    """A bar colour that stands out of the mean background colour"""
    names = list(COLOURS) if allow_colour else ["black", "white", "grey"]
    weights = np.array([{"black": 4, "white": 3, "grey": 0.5}.get(n, 1) for n in names], float)
    order = rng.permutation(len(names))
    for i in sorted(order, key=lambda k: -weights[k] * rng.random()):
        c = np.array(COLOURS[names[i]], float)
        gray = lambda v: 0.114 * v[0] + 0.587 * v[1] + 0.299 * v[2]  # noqa: E731
        if abs(gray(c) - gray(bg_bgr)) >= 70 or np.linalg.norm(c - bg_bgr) >= 180:
            return names[i], tuple(int(v) for v in c)
    return ("black", (0, 0, 0)) if np.mean(bg_bgr) > 128 else ("white", (255, 255, 255))


def bar_sprite(L, t, colour, rng, value_text_str, text_colour, box):
    """A horizontal scale drawn at SS x: RGBA image and the bar end points in it (outer ends of the bar, centre line).
    box: None or dict(fill BGR, alpha, frame BGR or None)"""
    ends = rng.choice(["plain", "caps", "ticks"], p=[0.55, 0.3, 0.15])
    L, t = L * SS, max(1.0, t) * SS
    # caps and ticks in proportion to the bar, as drawn by the software: not taller than a fifth of it
    cap_h = min(t * rng.uniform(2.5, 5), 0.2 * L) if ends == "caps" else 0
    tick_h = min(t * rng.uniform(2.5, 6), 0.2 * L) if ends == "ticks" else 0
    tick_w = max(SS, min(t, 0.012 * L))
    if (ends == "caps" and cap_h < 1.6 * t) or (ends == "ticks" and tick_h < 1.6 * t):
        ends, cap_h, tick_h = "plain", 0, 0
    n_ticks = int(rng.integers(4, 11))
    font_px = int(max(11, min(rng.uniform(0.12, 0.35) * L / SS, rng.uniform(14, 60))) * SS)
    font = ImageFont.truetype(FONTS[rng.integers(len(FONTS))], font_px)
    where = rng.choice(["above", "below", "inside", "side", "none"], p=[0.45, 0.35, 0.05, 0.08, 0.07]) \
        if value_text_str else "none"
    if where == "inside" and t < font_px * 1.2:
        font_px = int(min(font_px, L / 7 / 1.35))
        font = ImageFont.truetype(FONTS[rng.integers(len(FONTS))], font_px)
        t = font_px * 1.35  # a thick bar with the text in it, still long and thin
    extra = EXTRA_TEXT[rng.integers(len(EXTRA_TEXT))] if box is not None and rng.random() < 0.2 else None
    efont = ImageFont.truetype(FONTS[rng.integers(len(FONTS))], max(9 * SS, int(font_px * rng.uniform(0.4, 0.7))))

    # layout in a frame with the bar centre line on y = 0, from x = 0 to x = L
    items = []  # (kind, bbox x0 y0 x1 y1, extra)
    items.append(("bar", (0, -t / 2, L, t / 2)))
    if ends == "caps":
        side = rng.choice(["both", "up"], p=[0.7, 0.3])
        y0, y1 = (-cap_h / 2, cap_h / 2) if side == "both" else (-cap_h, t / 2)
        cw = max(SS, min(t, 0.03 * L))
        items += [("rect", (0, y0, cw, y1)), ("rect", (L - cw, y0, L, y1))]
    if ends == "ticks":
        for k in range(n_ticks + 1):
            x = min(L - tick_w, k * (L - tick_w) / n_ticks)
            h = tick_h * (1.0 if k in (0, n_ticks) else rng.choice([0.6, 1.0]) if k % 5 else 1.0)
            items.append(("rect", (x, -t / 2 - h, x + tick_w, t / 2)))
    gap = max(2 * SS, 0.25 * font_px)
    tb = font.getbbox(value_text_str) if where != "none" else (0, 0, 0, 0)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    top = min(b[1] for _, b in items)
    bottom = max(b[3] for _, b in items)
    if where == "above":
        tx, ty = L / 2 - tw / 2, top - gap - th
    elif where == "below":
        tx, ty = L / 2 - tw / 2, bottom + gap
    elif where == "inside":
        tx, ty = L / 2 - tw / 2, -th / 2
    elif where == "side":
        tx, ty = (L + gap, -th / 2) if rng.random() < 0.7 else (-gap - tw, -th / 2)
    if where != "none":
        items.append(("text", (tx, ty, tx + tw, ty + th), (value_text_str, font, tb)))
    if extra:
        eb = efont.getbbox(extra)
        ew, eh = eb[2] - eb[0], eb[3] - eb[1]
        y = max(b[3] for _, b, *_ in items) + gap
        x = L / 2 - ew / 2 if rng.random() < 0.5 else min(0, L / 2 - ew / 2)
        items.append(("text", (x, y, x + ew, y + eh), (extra, efont, eb)))

    xs0 = min(b[0] for _, b, *_ in items)
    ys0 = min(b[1] for _, b, *_ in items)
    xs1 = max(b[2] for _, b, *_ in items)
    ys1 = max(b[3] for _, b, *_ in items)
    pad = (rng.uniform(0.15, 0.6) * font_px if box is not None else 0) + 2 * SS
    ox, oy = pad - xs0, pad - ys0
    W, H = int(np.ceil(xs1 - xs0 + 2 * pad)), int(np.ceil(ys1 - ys0 + 2 * pad))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rgb = lambda c, a=255: (int(c[2]), int(c[1]), int(c[0]), int(a))  # noqa: E731  BGR -> RGBA
    if box is not None:
        frame = box.get("frame")
        draw.rectangle([0, 0, W - 1, H - 1], fill=rgb(box["fill"], 255 * box["alpha"]),
                       outline=rgb(frame) if frame is not None else None,
                       width=max(SS, int(SS * box.get("frame_w", 1))))
    for kind, b, *rest in items:
        x0, y0, x1, y1 = b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy
        if kind in ("bar", "rect"):
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=rgb(colour))
        else:
            text, f, tb = rest[0]
            c = text_colour
            if where == "inside" and text == value_text_str:
                c = (255, 255, 255) if np.mean(colour) < 128 else (0, 0, 0)
            draw.text((x0 - tb[0], y0 - tb[1]), text, font=f, fill=rgb(c))
    sprite = np.array(layer)  # RGBA
    p1, p2 = np.array([ox, oy], float), np.array([ox + L, oy], float)
    style = {"ends": ends, "text_pos": where, "font_px": font_px / SS, "thickness": t / SS, "extra_text": extra}
    return sprite, p1, p2, style


def rotate_sprite(sprite, p1, p2, angle):
    """Rotate an RGBA sprite by angle [deg] about its centre on an expanded canvas, with its points"""
    h, w = sprite.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(sprite, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    tp = lambda p: M[:, :2] @ p + M[:, 2]  # noqa: E731
    return out, tp(p1), tp(p2)


def paste(img, sprite_rgba, x, y):
    """Alpha-composite an RGBA sprite (RGB order) at (x, y) into a BGR image"""
    h, w = sprite_rgba.shape[:2]
    roi = img[y:y + h, x:x + w].astype(np.float32)
    a = sprite_rgba[..., 3:4].astype(np.float32) / 255
    bgr = sprite_rgba[..., [2, 1, 0]].astype(np.float32)
    img[y:y + h, x:x + w] = np.clip(roi * (1 - a) + bgr * a, 0, 255).astype(np.uint8)


def place(img_shape, size, rng, corner_p=0.7):
    """Top-left of a sprite: mostly in a corner (bottom right most), else anywhere"""
    H, W = img_shape[:2]
    h, w = size
    m = int(rng.uniform(0.005, 0.04) * max(H, W))
    if rng.random() < corner_p:
        c = rng.choice(["br", "bl", "tr", "tl", "bc"], p=[0.5, 0.2, 0.1, 0.1, 0.1])
        x = {"r": W - w - m, "l": m, "c": (W - w) // 2}[c[1]]
        y = H - h - m if c[0] == "b" else m
    else:
        x, y = rng.integers(0, max(1, W - w)), rng.integers(0, max(1, H - h))
    return int(np.clip(x, 0, max(0, W - w))), int(np.clip(y, 0, max(0, H - h)))


def draw_bar(img, rng):
    H, W = img.shape[:2]
    side = max(H, W)
    value = int(rng.choice(VALUES_UM))
    L = rng.uniform(0.04, 0.35) * W
    t = max(1.0, rng.choice([rng.uniform(0.0008, 0.004), rng.uniform(0.004, 0.012), rng.uniform(0.012, 0.03)],
                            p=[0.35, 0.45, 0.2]) * side)
    # bars of the software are long and thin: on the web photos the length is >= 8.7 thicknesses in 95% of them
    t = min(t, L / rng.uniform(7, 12))
    orient = rng.choice(["h", "v", "diag"], p=[0.84, 0.08, 0.08])
    angle = {"h": 0.0, "v": float(rng.choice([90, -90])), "diag": float(rng.uniform(-60, 60))}[orient]
    box = None
    if rng.random() < 0.4:
        fill = rng.choice(["white", "black", "grey"], p=[0.55, 0.25, 0.2])
        box = {"fill": COLOURS[fill] if fill != "grey" else (70, 75, 80),
               "alpha": rng.choice([1.0, rng.uniform(0.5, 0.9)]),
               "frame": COLOURS["black"] if fill == "white" and rng.random() < 0.4 else None,
               "frame_w": rng.uniform(1, 3)}
        colour_name, colour = contrast_colour(np.array(box["fill"], float), rng, allow_colour=rng.random() < 0.3)
    else:
        # the colour against the mean of the region where it will mostly go (bottom right)
        bg = img[int(0.6 * H):, int(0.5 * W):].reshape(-1, 3).mean(axis=0)
        colour_name, colour = contrast_colour(bg, rng)
    text = value_text(value, rng) if rng.random() < 0.93 else ""
    text_colour = colour if rng.random() < 0.8 or box is None else contrast_colour(
        np.array(box["fill"], float), rng, allow_colour=False)[1]
    sprite, p1, p2, style = bar_sprite(L, t, colour, rng, text, text_colour, box)
    if angle:
        sprite, p1, p2 = rotate_sprite(sprite, p1, p2, angle)
    small = cv2.resize(sprite, None, fx=1 / SS, fy=1 / SS, interpolation=cv2.INTER_AREA)
    p1, p2 = p1 / SS, p2 / SS
    if small.shape[0] >= H or small.shape[1] >= W:
        return None
    x, y = place(img.shape, small.shape[:2], rng, corner_p=0.7 if orient == "h" else 0.4)
    if box is None:
        # the colour against the background where it really goes (a bar and its text in one colour)
        drawn = small[..., 3] > 0
        local = img[y:y + small.shape[0], x:x + small.shape[1]][drawn].reshape(-1, 3).mean(axis=0)
        new_name, new = contrast_colour(local, rng)
        if new_name != colour_name and not (abs(np.mean(local) - np.mean(colour)) >= 70):
            small[..., :3][drawn] = new[::-1]
            colour_name = new_name
    paste(img, small, x, y)
    style.update({"colour": colour_name, "box": None if box is None else {"fill": list(box["fill"]),
                  "alpha": round(float(box["alpha"]), 2), "frame": box["frame"] is not None}, "angle": angle})
    return {"type": "bar", "p1": (p1 + [x, y]).round(2).tolist(), "p2": (p2 + [x, y]).round(2).tolist(),
            "value_um": value, "text": text, "style": style}


def draw_box_270(img, rng, boxes):
    H, W = img.shape[:2]
    b = boxes[rng.integers(len(boxes))]
    crop = cv2.imread(str(ASSETS / "boxes" / b["box"]))
    L0 = np.linalg.norm(np.subtract(b["p2"], b["p1"]))
    # its own size relative to its photo, a little scaled
    s = (L0 / b["image_size"][0]) * W / L0 * rng.uniform(0.7, 1.4)
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if crop.shape[0] >= H or crop.shape[1] >= W:
        return None
    rgba = np.dstack([crop[..., ::-1], np.full(crop.shape[:2], 255, np.uint8)])
    x, y = place(img.shape, crop.shape[:2], rng, corner_p=0.85)
    paste(img, rgba, x, y)
    p1, p2 = np.array(b["p1"]) * s + [x, y], np.array(b["p2"]) * s + [x, y]
    return {"type": "box_270", "p1": p1.round(2).tolist(), "p2": p2.round(2).tolist(), "value_um": b["value_um"],
            "text": None, "style": {"source": b["source"]}}


def draw_reticle(img, rng):
    """An eyepiece scale in the optical path: drawn dark into the image, blurred a little"""
    H, W = img.shape[:2]
    n = int(rng.choice([50, 100, 100]))
    span = rng.uniform(0.4, 0.85) * min(H, W) if rng.random() < 0.7 else rng.uniform(0.5, 1.2) * min(H, W)
    step = span / n
    if step < 3:
        n, step = 50, span / 50
    angle = np.deg2rad(rng.uniform(-90, 90) if rng.random() < 0.7 else rng.choice([0, 90]) + rng.normal(0, 2))
    e1 = np.array([np.cos(angle), np.sin(angle)])
    e2 = np.array([-e1[1], e1[0]])
    centre = np.array([W / 2, H / 2]) + rng.normal(0, 0.1, 2) * [W, H]
    p0 = centre - e1 * span / 2
    lw = max(1, int(round(rng.uniform(0.0006, 0.0018) * max(H, W))))
    th = step * rng.uniform(1.5, 3.5)
    layer = np.zeros((H, W), np.float32)

    def line(a, b, w=lw):
        cv2.line(layer, tuple(np.round(a * 4).astype(int)), tuple(np.round(b * 4).astype(int)), 1.0, w, cv2.LINE_AA, 2)

    def scale(p0, e1, e2):
        line(p0, p0 + e1 * span)
        for k in range(n + 1):
            h = th * (2.0 if k % 10 == 0 else 1.5 if k % 5 == 0 else 1.0)
            a = p0 + e1 * k * step
            line(a, a + e2 * h)
            if k % 10 == 0:
                pos = a + e2 * (h + th * 1.2)
                cv2.putText(layer, str(k // 10), tuple(np.round(pos - [th * 0.4, -th * 0.4]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, max(0.4, th / 18), 1.0, max(1, lw), cv2.LINE_AA)

    scale(p0, e1, e2)
    cross = rng.random() < 0.35
    if cross:
        scale(centre - e2 * span / 2, e2, -e1)
        if rng.random() < 0.6:
            cv2.circle(layer, tuple(np.round(centre * 4).astype(int)), int(span / 2 * rng.uniform(0.5, 0.8) * 4), 1.0,
                       lw, cv2.LINE_AA, 2)
    sigma = rng.uniform(0.4, 1.6)
    layer = cv2.GaussianBlur(layer, (0, 0), sigma)
    strength = rng.uniform(0.45, 0.9)
    # dark lines on a light field; on a dark field (where dark lines would not be seen) light ones
    under = img[layer > 0.3].astype(np.float32).mean() if (layer > 0.3).any() else 128
    ink = np.array([rng.uniform(0, 40) if under >= 90 else rng.uniform(190, 255)] * 3, np.float32)
    out = img.astype(np.float32) * (1 - strength * layer[..., None]) + ink * strength * layer[..., None]
    img[:] = np.clip(out, 0, 255).astype(np.uint8)
    return {"type": "reticle", "p1": p0.round(2).tolist(), "p2": (p0 + e1 * span).round(2).tolist(), "value_um": None,
            "text": None, "style": {"divisions": n, "tick_px": round(float(step), 2), "crosshair": bool(cross),
                                    "blur": round(float(sigma), 2)}}


def draw_edge_ruler(img, rng):
    """A camera software ruler: a dark strip along the bottom with ticks every division and labels every 10"""
    H, W = img.shape[:2]
    sh = int(rng.uniform(0.035, 0.06) * H)
    div_um = float(rng.choice([1, 2, 10, 10, 10]))
    step = rng.uniform(4, 14) * W / 2048
    x0 = int(rng.uniform(0.08, 0.2) * W)
    n = int((W - x0 - 0.02 * W) / step) // 10 * 10
    if n < 10:
        return None
    fill = np.array([rng.uniform(0, 40), rng.uniform(0, 40), rng.uniform(0, 60)])
    img[H - sh:] = (img[H - sh:] * rng.uniform(0, 0.3) + fill * 0.8).astype(np.uint8)
    col = (255, 255, 255) if rng.random() < 0.6 else (60, 200, 230)
    lw = max(1, int(W / 1500))
    ytop = H - sh
    for k in range(n + 1):
        x = int(round(x0 + k * step))
        h = sh * (0.45 if k % 10 == 0 else 0.3 if k % 5 == 0 else 0.18)
        cv2.line(img, (x, ytop), (x, int(ytop + h)), col, lw, cv2.LINE_AA)
        if k % 10 == 0 and k:
            label = f"{k * div_um / 1000:.2f}".rstrip("0").rstrip(".") if div_um < 10 else f"{k * div_um / 1000:.1f}"
            cv2.putText(img, label, (x - int(sh * 0.25), H - int(sh * 0.15)), cv2.FONT_HERSHEY_SIMPLEX, sh / 90,
                        (255, 255, 255), max(1, lw), cv2.LINE_AA)
    cv2.putText(img, f"1 DIV : {div_um / 1000:g}mm", (int(0.005 * W), H - int(sh * 0.55)), cv2.FONT_HERSHEY_SIMPLEX,
                sh / 110, (255, 255, 255), max(1, lw), cv2.LINE_AA)
    return {"type": "edge_ruler", "p1": [float(x0), float(ytop)], "p2": [float(x0 + n * step), float(ytop)],
            "value_um": n * div_um, "text": f"1 DIV : {div_um / 1000:g}mm",
            "style": {"divisions": n, "tick_px": round(float(step), 2), "div_um": div_um}}


def camera(img, scales, rng):
    """The photo saved and uploaded: sometimes downscaled, JPEG"""
    if rng.random() < 0.5:
        s = rng.uniform(0.5, 1.0)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for sc in scales:
            sc["p1"] = (np.array(sc["p1"]) * s).round(2).tolist()
            sc["p2"] = (np.array(sc["p2"]) * s).round(2).tolist()
    q = int(rng.uniform(60, 96))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), q


# ---------------------------------------------------------------------------------------------------- dataset

_BG = None
_BOXES = None


def make(i, seed, out_dir):
    global _BG, _BOXES
    if _BG is None:
        _BG = Backgrounds()
        # a few of each look only: the boxes of one series of photos are the same
        _BOXES = [b for b in json.loads((ASSETS / "assets.json").read_text())["boxes"] if b["value_um"] and b["keep"]]
    rng = np.random.default_rng([seed, i])
    style = STYLES[i % len(STYLES)]
    for _ in range(10):
        bg_kind, bg_src, img = _BG.sample(rng)
        img = np.ascontiguousarray(img)
        scale = {"bar": lambda: draw_bar(img, rng), "box_270": lambda: draw_box_270(img, rng, _BOXES),
                 "reticle": lambda: draw_reticle(img, rng), "edge_ruler": lambda: draw_edge_ruler(img, rng),
                 "none": lambda: "none"}[style]()
        if scale is not None:
            break
    scales = [] if scale == "none" else [scale]
    img, q = camera(img, scales, rng)
    name = f"{i:05d}.jpg"
    cv2.imwrite(str(out_dir / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return {"file": name, "width": img.shape[1], "height": img.shape[0], "background": bg_kind,
            "background_source": bg_src, "jpeg_quality": q, "scales": scales}


def preview(records, out_dir, cols=4, size=480):
    tiles = []
    for r in records:
        img = cv2.imread(str(out_dir / "images" / r["file"]))
        s = size / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for sc in r["scales"]:
            p1, p2 = (np.array(sc["p1"]) * s).astype(int), (np.array(sc["p2"]) * s).astype(int)
            cv2.circle(img, tuple(p1), 7, (0, 0, 255), 1)
            cv2.circle(img, tuple(p2), 7, (0, 0, 255), 1)
        t = np.full((size + 26, size, 3), 255, np.uint8)
        t[26:26 + img.shape[0], :img.shape[1]] = img
        sc = r["scales"][0] if r["scales"] else {"type": "none", "value_um": None, "text": None}
        label = f"{r['file'][:-4]} {sc['type']} {sc.get('value_um') or ''} {r['background'][:7]}"
        cv2.putText(t, label, (3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    for k in range(0, len(rows), 3):
        cv2.imwrite(str(out_dir / f"preview_{k // 3}.jpg"), np.vstack(rows[k:k + 3]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    parser = ArgumentParser()
    parser.add_argument("-n", type=int, default=24)
    parser.add_argument("-o", "--out", default=str(DATASETS / "synthetic_scale"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    parser.add_argument("--preview", action="store_true", help="also contact sheets with the labelled end points")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    with mp.Pool(args.workers) as pool:
        records = pool.starmap(make, [(i, args.seed, out) for i in range(args.n)])
    (out / "annotations.json").write_text(json.dumps({"images": records}, indent=1, ensure_ascii=False))
    if args.preview:
        preview(records, out)
    print(f"{len(records)} images -> {out}")


if __name__ == "__main__":
    main()
