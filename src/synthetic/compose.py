"""Synthetic scenes: real tardigrades (skins.py) re-posed (repose.py) and pasted on synthetic or real backgrounds, the
whole scene then seen through a simulated microscope (optics.py), labelled in the COCO format of dataset_270.

    python -m synthetic.compose -n 12 --preview -o /tmp/examples   # a few scenes to check first
    python -m synthetic.compose -n 2000                            # datasets/synthetic_v2/{images,annotations.json}
    python -m synthetic.compose -n 2000 --workers 8                # parallel processes (default: all cores but 2)

The model must not be able to tell the class by the background, so:
- background: synthetic (--synthetic_background share): procedural (background.py, any colour from white to almost
  black, texture, much debris, algae cells and filaments) or a photo of other organisms of the same samples
  (rotifers, nematodes, ciliates, desmids..., download_other.py, --other_background share: look-alikes that must not be
  detected), on which the skins of every class are pasted regardless of the photo they come from; or a real
  train photo with its own annotated tardigrades, where only skins from photos with a similar background colour are
  pasted (Lab distance < --max_bg_distance), and the whole scene then gets a colour transform;
- skins: a moderate photometric augmentation only (brightness, contrast, gamma, hue, saturation): a black and a
  translucent tardigrade differ by their brightness, Echiniscus by its colour, so a strong one would make the class
  labels wrong. Overexposed skins (a white blob without texture, as in their photos) may go on any background;
  --max_clipped limits them to real backgrounds like their own. All tardigrades pasted into a scene are tinted a
  little towards its background colour (colour only, not brightness); the sharpness and noise of a skin are matched
  to the place it is pasted to; the colours of its edge are taken from its interior (no rim of the original
  background) and the edge softened; the outline is not moved, so that the width of the animal does not change
  against its width keypoints;
- one colour transform per scene (the strong one of a real background, or the camera's), so that they do not add
  up; the training adds its own (YOLO: hue +-0.01, saturation +-0.3, value +-0.2), so check the class accuracy of the
  pasted tardigrades with check_realism.py (per microscope profile) before training on a large set;
- microscope and illumination: one of the profiles of optics.py per scene (stereomicroscope with incident or
  transmitted light, compound bright field, phase contrast, DIC, phone through the eyepiece) with
  lens distortion (labels moved with it), camera resolution, noise, white balance, JPEG.

Classes are balanced over all objects of the scenes (also the real ones of the real backgrounds) towards
--class_targets of the classes the models learn (cfg.training_class: Heterotardigrada more than Eutardigrada): each
pasted tardigrade is of the class furthest below its target share, and the real backgrounds are drawn less often the
more Eutardigrada they have. A pasted tardigrade keeps the finer class of its skin in the annotations. The skins may
come from several datasets (skins.py --dataset): dataset_270 and the annotated internet photos.

Each pasted tardigrade: the pose is the total bend of a random train annotation of its class (and its S-shape share),
mirrored at random, any rotation; the size of a random train annotation of the class (only by scaling down, at most
MAX_UPSCALE up); the place free of the other tardigrades, or partly over one of them (--overlap share; box IoU
0.05-0.3, not over its keypoints). It is discarded if its length or width (from the keypoints, as in the evaluation)
changed by more than 2 %, if the area of its mask changed by more than 10 % (a fold or a smear) or if the mask was cut
by the edge of the mapped band, or if it can hardly be seen against the background (MIN_CONTRAST). Only the train
split is used (base photos and skins), so val and test stay independent.
The pasted tardigrades keep away from the edge of the frame (EDGE_MARGIN); the real ones are where they are.
A share of the scenes (--zoom) is seen closer: one tardigrade and its neighbours enlarged up to 4x, as at a higher
magnification of the microscope.
Tardigrades with a keypoint outside the frame have no label: their biomass can't be measured.
"""
import json
import multiprocessing as mp
import os
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import keypoints_detector.config as cfg
from keypoints_detector.metrics import body_measurements
from synthetic import morphology as morph
from synthetic.background import synthetic_background
from synthetic.optics import simulate
from synthetic.repose import repose
from synthetic.skins import OUT_DIR as SKINS_DIR, background_colour

OUT_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets/synthetic_v2"
OTHER_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets/open_web_other"  # download_other.py
MAX_UPSCALE = 1.15
EDGE_MARGIN = 0.07  # of the frame on each side left free by the pasted tardigrades (the lens distortion cuts it)
MIN_CONTRAST = 15  # mean Lab distance of a pasted tardigrade from the background around it
CHUNK = 10  # scenes generated in one process with a common class balance
CLASS_TARGETS = {"heter": 0.6, "eutar": 0.4}  # shares of the classes the models learn (cfg.training_class)


def total_bend(kpts):
    """Total turn of the body axis through the 5 axis keypoints [rad] and whether it bends both ways (S)."""
    seg = np.diff(kpts[:5], axis=0)
    turn = np.diff(np.unwrap(np.arctan2(seg[:, 1], seg[:, 0])))
    s_shape = bool((np.sign(turn[:-1]) * np.sign(turn[1:]) < 0).any() and np.abs(turn).min() > np.radians(10))
    return abs(turn.sum()), s_shape


def train_statistics(coco, train_ids):
    """Per class the models learn: bends, S-shapes and sizes of the train annotations; per photo: its annotations."""
    stats = defaultdict(lambda: {"bend": [], "s": [], "size": []})
    per_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] not in train_ids:
            continue
        per_image[ann["image_id"]].append(ann)
        kpts = np.array(ann["keypoints"], dtype=np.float64).reshape(cfg.KEYPOINTS, 3)[:, :2]
        bend, s_shape = total_bend(kpts)
        x, y, w, h = ann["bbox"]
        cls = training_class(ann["category_id"])
        stats[cls]["bend"].append(bend)
        stats[cls]["s"].append(s_shape)
        stats[cls]["size"].append(np.sqrt(w * h))
    return stats, per_image


def training_class(category_id):
    return cfg.training_class(cfg.ANNOTATION_CLASSES[category_id])


def iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    boxes = np.asarray(boxes, dtype=np.float64)
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area - inter, 1e-9)


# --------------------------------------------------------------------------------------------- photometric changes
def augment_skin(piece, rng):
    """Moderate, class-preserving photometric augmentation of the RGB of an RGBA piece."""
    rgb = piece[..., :3].astype(np.float32) / 255
    opaque = piece[..., 3] > 127
    mean = rgb[opaque].mean(axis=0) if opaque.any() else rgb.reshape(-1, 3).mean(axis=0)
    rgb = (rgb - mean) * rng.uniform(0.85, 1.15) + mean
    rgb = np.clip(rgb * rng.uniform(0.88, 1.12), 0, 1) ** rng.uniform(0.85, 1.15)
    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 1)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    piece = piece.copy()
    piece[..., :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return piece


def clipped_share(image):
    """Share of pixels with no detail left: some channel (almost) white, or all of them black."""
    return float(((image.max(axis=2) >= 250) | (image.max(axis=2) <= 5)).mean())


def augment_scene_colours(image, rng):
    """Colour transform of a whole real scene (background and tardigrades together): white balance, brightness,
    contrast, gamma, a small hue shift; moderate, because the training adds its own on top. Drawn again if it burns
    out or blackens a visible part of the scene: translucent tardigrades would vanish there, with their labels left."""
    before = clipped_share(image)
    for _ in range(10):
        img = image.astype(np.float32) / 255
        img = img * rng.uniform(0.8, 1.2, 3).astype(np.float32)
        img = (img - img.mean()) * rng.uniform(0.75, 1.25) + img.mean() * rng.uniform(0.75, 1.25)
        img = np.clip(img, 0, 1) ** rng.uniform(0.8, 1.25)
        hsv = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 360
        out = (np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0, 1) * 255).astype(np.uint8)
        if clipped_share(out) <= before + 0.02:
            return out
    return image


def noise_level(image):
    """Noise of an image region: the standard deviation of its finest detail (median-based, robust)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    return float(np.median(np.abs(detail)) / 0.6745)


def decontaminate_edge(piece):
    """Colours of the edge of a piece taken from its interior: the pixels near the outline of the mask (and outside
    it) get the colour of the nearest interior pixel, so that no rim of the background of the original photo (or a
    glow of an overexposed one) is pasted along with the tardigrade. The band is a quarter of the half width of the
    body, 1-4 px."""
    mask = (piece[..., 3] > 200).astype(np.uint8)
    half_width = cv2.distanceTransform(mask, cv2.DIST_L2, 5).max()
    band = int(np.clip(round(0.25 * half_width), 1, 4))
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=band)
    if core.sum() < 10:
        return piece
    _, labels = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(core)  # the zero pixels of 1 - core, in raster order, as the labels count them
    nearest_y, nearest_x = ys[labels - 1], xs[labels - 1]
    out = piece.copy()
    edge = core == 0
    out[edge, :3] = piece[nearest_y[edge], nearest_x[edge], :3]
    return out


def scene_tint(scene, rng):
    """One tint for all tardigrades pasted into a scene: channel gains towards the background colour (normalised to a
    mean of 1, so the colour changes, not the brightness) and its strength."""
    small = cv2.resize(scene, (128, 96), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    colour = np.median(small, axis=0) + 1
    return colour / colour.mean(), rng.uniform(0.15, 0.35)


def match_to_place(piece, scene, x, y, rng, tint=None):
    """The piece's sharpness, noise, colour and edge matched to where it is pasted: tinted with the background colour
    of the scene (tint: gains and strength, the same for all pasted tardigrades), the colours of its edge taken from
    its interior (no rim of the old background) and the edge softened. The outline is not moved: its distance from the
    width keypoints must not depend on the background or the size."""
    h, w = piece.shape[:2]
    region = scene[max(0, y):y + h, max(0, x):x + w]
    if region.size == 0:
        return piece
    piece = piece.copy()
    if rng.random() < 0.5 and min(h, w) > 75:  # another focal plane (not on small ones: the camera blurs them
        # already, and a few pixels of blur more would wipe out their shape)
        piece[..., :3] = cv2.GaussianBlur(piece[..., :3], (0, 0), rng.uniform(0.3, 1.2))
    missing = noise_level(region) ** 2 - noise_level(piece[..., :3]) ** 2
    if missing > 0:
        noise = rng.normal(0, np.sqrt(missing), piece[..., :3].shape)
        piece[..., :3] = np.clip(piece[..., :3] + noise, 0, 255).astype(np.uint8)
    if tint is not None:
        gains, strength = tint
        rgb = piece[..., :3].astype(np.float32) * ((1 - strength) + strength * gains)
        piece[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    # no rim of the background of the original photo: edge colours from the interior, then a soft edge (scaled with the
    # size, 0.5-1.5 px)
    piece = decontaminate_edge(piece)
    sigma = float(np.clip(rng.uniform(0.6, 1.5) * min(h, w) / 100, 0.5, 1.5))
    piece[..., 3] = cv2.GaussianBlur(piece[..., 3], (0, 0), sigma)
    return piece


def paste(scene, piece, x, y):
    """Alpha-blends the RGBA piece into the scene with its top left corner at (x, y) (clipped to the scene)."""
    h, w = piece.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(scene.shape[1], x + w), min(scene.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    part = piece[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    alpha = part[..., 3:] / 255
    region = scene[y0:y1, x0:x1].astype(np.float32)
    scene[y0:y1, x0:x1] = np.clip(part[..., :3] * alpha + region * (1 - alpha), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------------ specimens
def make_specimen(skin, skin_image, cls_stats, rng, colour_aug=True):
    """The skin scaled to a size of the class, re-posed with a bend of the class, mirrored and rotated at random,
    photometrically augmented. Returns the RGBA piece, its keypoints and its box (annotation-like), or None if the
    labels would not be exact or the skin was folded, smeared or cut."""
    target_size = rng.choice(cls_stats["size"])
    scale = min(target_size / skin["size"], MAX_UPSCALE)
    kpts = np.array(skin["keypoints"]) * scale
    image = cv2.resize(skin_image, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    index = rng.integers(len(cls_stats["bend"]))
    spec = morph.sample_specimen("eutar_black", "s" if cls_stats["s"][index] else "bent", rng, view="dorsal")
    spec.bend = cls_stats["bend"][index] * rng.choice([-1, 1])
    piece, new_kpts, quality = repose(image, kpts, spec, flip=bool(rng.random() < 0.5),
                                      rotation=rng.uniform(0, 2 * np.pi))
    if abs(quality["area_ratio"] - 1) > 0.1 or quality["edge_cut"] > 0.3:
        return None
    old_l, old_w, _ = body_measurements(kpts[None], np.zeros((1, 4)))
    new_l, new_w, _ = body_measurements(new_kpts[None], np.zeros((1, 4)))
    if abs(new_l[0] / old_l[0] - 1) > 0.02 or abs(new_w[0] / old_w[0] - 1) > 0.02:
        return None
    ys, xs = np.nonzero(piece[..., 3] > 127)
    if len(xs) == 0:
        return None
    # the annotated boxes are a little larger than the mask; the mean of the sides, because the piece is rotated
    margin = float(np.mean(skin["box_margin"])) * scale
    box = np.array([xs.min() - margin, ys.min() - margin, xs.max() + 1 + margin, ys.max() + 1 + margin])
    return (augment_skin(piece, rng) if colour_aug else piece), new_kpts, box


def next_class(counts, targets, rng, allowed=None):
    """The class furthest below its target share of all objects so far (ties broken at random), among the allowed
    classes; None if they all have their share."""
    total = sum(counts.values()) + 1
    deficit = {c: share * total - counts[c] for c, share in targets.items() if allowed is None or c in allowed}
    best = max(deficit.values())
    if best <= 0:
        return None
    tied = [c for c, d in deficit.items() if d >= best - 1e-9]
    return tied[rng.integers(len(tied))]


def contrast(piece, scene, x, y):
    """Mean Lab distance of the opaque pixels of the piece from the median colour of the place it is pasted to."""
    h, w = piece.shape[:2]
    opaque = piece[..., 3] > 127
    if not opaque.any():
        return 0.0
    lab = cv2.cvtColor(piece[..., :3], cv2.COLOR_BGR2LAB)[opaque].astype(np.float32)
    region = cv2.cvtColor(scene[max(0, y):y + h, max(0, x):x + w], cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return float(np.linalg.norm(lab - np.median(region, axis=0), axis=1).mean())


def covers_keypoint(piece, x, y, labels, margin=2):
    """Whether the piece pasted at (x, y) would hide a keypoint of a tardigrade that is there already."""
    alpha = cv2.dilate((piece[..., 3] > 64).astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    kpts = np.array([label["keypoints"] for label in labels], dtype=np.float64).reshape(-1, 3)[:, :2]
    local = np.round(kpts - [x, y]).astype(int)
    inside = ((local >= 0) & (local < [piece.shape[1], piece.shape[0]])).all(axis=1)
    return bool(alpha[local[inside, 1], local[inside, 0]].any())


def place(piece, box, boxes, labels, scene_shape, overlap, rng):
    """A place for the piece in the scene, free or partly over another tardigrade but not over its keypoints."""
    frame = np.array([scene_shape[1], scene_shape[0]])
    for _ in range(40):
        if overlap:  # next to one of the tardigrades, partly over it
            other = np.array(boxes[rng.integers(len(boxes))])
            centre = (other[:2] + other[2:]) / 2 + rng.normal(0, 0.5, 2) * (other[2:] - other[:2])
            x, y = (centre - (box[:2] + box[2:]) / 2).astype(int)
        else:
            low = (EDGE_MARGIN * frame - box[:2]).astype(int)
            high = ((1 - EDGE_MARGIN) * frame - box[2:]).astype(int)
            x, y = (int(v) for v in rng.integers(low, np.maximum(low, high) + 1))
        placed = box + [x, y, x, y]
        if (placed[:2] < EDGE_MARGIN * frame).any() or (placed[2:] > (1 - EDGE_MARGIN) * frame).any():
            continue
        ious = iou(placed, boxes)
        if overlap and 0.05 < ious.max(initial=0) < 0.3 and not covers_keypoint(piece, x, y, labels) \
                or not overlap and ious.max(initial=0) == 0:
            return x, y, placed
    return None


def compose_scene(base, base_anns, synthetic, skins, skin_images, stats, counts, rng, args):
    scene = base.copy()
    labels = [dict(category_id=a["category_id"], bbox=list(a["bbox"]), keypoints=list(a["keypoints"]),
                   source="photo") for a in base_anns]
    for label in labels:
        counts[training_class(label["category_id"])] += 1
    boxes = [[x, y, x + w, y + h] for x, y, w, h in (label["bbox"] for label in labels)]
    bg = np.array(background_colour(base))
    # skins that may be pasted here, per class: on a synthetic background any but the overexposed ones (a white blob
    # without texture there, though natural on its own dark background), on a real one only from photos with a
    # similar background
    usable = defaultdict(list)
    for key, skin in skins.items():
        cls = training_class(skin["category_id"])
        if cfg.ANNOTATION_CLASSES[skin["category_id"]] in cfg.EXCLUDED_FROM_TRAINING or cls not in stats:
            continue
        if synthetic:
            if skin["clipped"] <= args.max_clipped:
                usable[cls].append(key)
        elif np.linalg.norm(np.array(skin["background"]) - bg) < args.max_bg_distance:
            usable[cls].append(key)
    if not usable:
        return scene, labels
    tint = scene_tint(scene, rng)
    n_new = rng.integers(args.min_new, args.max_new + 1)
    attempts = 0
    while n_new > 0 and attempts < 4 * args.max_new:
        attempts += 1
        cls = next_class(counts, args.class_targets, rng, allowed=set(usable))
        if cls is None:  # only classes that there are enough of fit this real background
            break
        candidates = usable[cls]
        key = candidates[rng.integers(len(candidates))]
        made = make_specimen(skins[key], skin_images(key), stats[cls], rng, colour_aug=not args.no_colour_aug)
        if made is None:
            continue
        piece, kpts, box = made
        spot = place(piece, box, boxes, labels, scene.shape, rng.random() < args.overlap and boxes, rng)
        if spot is None:
            continue
        x, y, placed = spot
        piece = match_to_place(piece, scene, x, y, rng, tint)
        if contrast(piece, scene, x, y) < MIN_CONTRAST:  # can't be seen there: a label on nothing
            continue
        paste(scene, piece, x, y)
        boxes.append(placed.tolist())
        x0, y0, x1, y1 = placed.tolist()
        keypoints = np.column_stack([kpts + [x, y], np.full(cfg.KEYPOINTS, 2)])
        labels.append(dict(category_id=skins[key]["category_id"], bbox=[x0, y0, x1 - x0, y1 - y0],
                           keypoints=[round(float(v), 2) for v in keypoints.ravel()], source=f"skin {key}"))
        counts[cls] += 1
        n_new -= 1
    return scene, labels


def other_background(path, rng, size=(1920, 2560)):
    """A photo of other organisms (download_other.py) as the background: a random 4:3 part of it (60-100 %), mirrored
    or turned at random, at the size of the scenes. None if it can't be read."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    if rng.random() < 0.5:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rng.random() < 0.5:
        image = image[:, ::-1]
    h, w = image.shape[:2]
    crop_w = min(w, h * size[1] / size[0]) * np.sqrt(rng.uniform(0.6, 1.0))
    crop_h = crop_w * size[0] / size[1]
    x0, y0 = rng.uniform(0, w - crop_w), rng.uniform(0, h - crop_h)
    crop = image[int(y0):int(y0 + crop_h), int(x0):int(x0 + crop_w)]
    return cv2.resize(crop, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)


def zoom(scene, labels, rng, min_factor=1.5, max_factor=4.0, max_fill=0.8):
    """A closer look at one tardigrade and its neighbours (a higher magnification of the microscope): a window of the
    scene, enlarged min_factor-max_factor times to the size of the scene, around a tardigrade (the larger ones more
    often), which still fits in max_fill of the frame. The labels are moved with it; tardigrades with a keypoint
    outside the window lose their label (cut by the edge of the frame)."""
    if not labels:
        return scene, labels, 1.0
    h, w = scene.shape[:2]
    sizes = np.array([max(label["bbox"][2], label["bbox"][3]) for label in labels], dtype=np.float64)
    anchor = labels[rng.choice(len(labels), p=sizes / sizes.sum())]
    x, y, bw, bh = anchor["bbox"]
    fit = max_fill * min(w / max(bw, 1), h / max(bh, 1))
    factor = float(min(rng.uniform(min_factor, max_factor), fit))
    if factor <= 1.05:
        return scene, labels, 1.0
    size = w / factor  # the window width, 4:3 as the scene
    cx, cy = x + bw / 2 + rng.normal(0, 0.1) * size, y + bh / 2 + rng.normal(0, 0.1) * size * h / w
    x0 = float(np.clip(cx - size / 2, 0, w - size))
    y0 = float(np.clip(cy - size * h / w / 2, 0, h - size * h / w))
    window = scene[int(y0):int(np.ceil(y0 + size * h / w)), int(x0):int(np.ceil(x0 + size))]
    matrix = np.float32([[factor, 0, -(x0 - int(x0)) * factor], [0, factor, -(y0 - int(y0)) * factor]])
    zoomed = cv2.warpAffine(window, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    moved = []
    for label in labels:
        kpts = np.array(label["keypoints"], dtype=np.float64).reshape(-1, 3)
        kpts[:, :2] = (kpts[:, :2] - [x0, y0]) * factor
        if (kpts[:, :2] < 0).any() or (kpts[:, 0] >= w).any() or (kpts[:, 1] >= h).any():
            continue
        bx, by, bw_, bh_ = label["bbox"]
        x1, y1 = max(0.0, (bx - x0) * factor), max(0.0, (by - y0) * factor)
        x2, y2 = min(w, (bx + bw_ - x0) * factor), min(h, (by + bh_ - y0) * factor)
        moved.append(dict(label, bbox=[x1, y1, x2 - x1, y2 - y1],
                          keypoints=[round(float(v), 2) for v in kpts.ravel()]))
    return zoomed, moved, factor


def draw_preview(scene, labels):
    preview = scene.copy()
    for label in labels:
        x, y, w, h = map(int, label["bbox"])
        colour = (0, 200, 0) if label["source"] == "photo" else (0, 140, 255)
        cv2.rectangle(preview, (x, y), (x + w, y + h), colour, 2)
        for i, (kx, ky, _) in enumerate(np.array(label["keypoints"]).reshape(-1, 3)):
            cv2.circle(preview, (int(kx), int(ky)), 4, (0, 0, 255) if i < 5 else (255, 128, 0), -1)
    return preview


def add_clipped_share(skins, skins_dir):
    """Share of overexposed pixels (any channel >= 250) of each skin's mask, cached in clipped.json next to the
    skins."""
    cache_path = skins_dir / "clipped.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for key, skin in skins.items():
        if key not in cache:
            image = cv2.imread(str(skins_dir / skin["file"]), cv2.IMREAD_UNCHANGED)
            mask = image[..., 3] > 200
            cache[key] = float((image[..., :3][mask].max(axis=1) >= 250).mean()) if mask.any() else 0.0
        skin["clipped"] = cache[key]
    cache_path.write_text(json.dumps(cache))


# data shared by the worker processes (loaded once in main, inherited by fork)
DATA = {}


def read_skin(path):
    """RGBA of a skin, without the 1 px dilation of skins.py: the outline of SAM, before any scaling."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    image[..., 3] = cv2.erode(image[..., 3], np.ones((3, 3), np.uint8))
    return image


def skin_image(key):
    cache = DATA.setdefault("cache", {})
    if key not in cache:
        cache[key] = read_skin(Path(DATA["args"].skins) / DATA["skins"][key]["file"])
    return cache[key]


def generate_chunk(indices):
    """Scenes with the given numbers (one worker process): each with its own random generator (seed, scene number),
    and the chunks do not depend on the number of workers, so neither does the result; the class balance is kept
    within the chunk and counts only the tardigrades that keep their label."""
    cv2.setNumThreads(1)
    args, images, per_image, stats, skins = (DATA[k] for k in ("args", "images", "per_image", "stats", "skins"))
    out = Path(args.out_dir)
    image_ids = list(images)
    others = sorted((Path(args.other_dir) / "images").rglob("*.jpg")) if args.other_background > 0 else []
    # photos with many Eutardigrada less often: they would raise the share of the most common class
    weights = np.array([1 / (1 + sum(training_class(a["category_id"]) == "eutar" for a in per_image[i]))
                        for i in image_ids])
    weights /= weights.sum()
    counts = Counter({c: 0 for c in args.class_targets})
    scenes = []
    for n in indices:
        rng = np.random.default_rng([args.seed, n])
        synthetic = rng.random() < args.synthetic_background
        base = None
        if synthetic and others and rng.random() < args.other_background / args.synthetic_background:
            path = others[rng.integers(len(others))]
            base, base_anns, base_name = other_background(path, rng), [], f"other:{path.name}"
        if synthetic and base is None:
            base, base_anns, base_name = synthetic_background(rng, clutter=True), [], "synthetic"
        if not synthetic:
            base_id = image_ids[rng.choice(len(image_ids), p=weights)]
            base_name = images[base_id]["file_name"]
            base, base_anns = cv2.imread(str(Path(cfg.IMAGES_PATH) / base_name)), per_image[base_id]
        scene, labels = compose_scene(base, base_anns, synthetic, skins, skin_image, stats, counts, rng, args)
        if not synthetic and not args.no_colour_aug:
            scene = augment_scene_colours(scene, rng)
        before = Counter(training_class(label["category_id"]) for label in labels)
        factor = 1.0
        if rng.random() < args.zoom:
            scene, labels, factor = zoom(scene, labels, rng)
        # one colour transform per scene: the strong one of the real backgrounds or the camera's, not both
        scene, labels, profile = simulate(scene, labels, rng, colour=synthetic and not args.no_colour_aug)
        counts.subtract(before - Counter(training_class(label["category_id"]) for label in labels))  # cut by the edge, not visible
        name = f"synthetic_{n:05d}.jpg"
        cv2.imwrite(str(out / "images" / name), scene, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if args.preview:
            cv2.imwrite(str(out / "preview" / name), draw_preview(scene, labels), [cv2.IMWRITE_JPEG_QUALITY, 85])
        scenes.append(dict(n=n, file_name=name, width=scene.shape[1], height=scene.shape[0], background=base_name,
                           microscope=profile, zoom=round(factor, 3), labels=labels))
    return scenes


def main(args):
    coco = json.loads(Path(cfg.ANNOTATION_FILE_PATH).read_text())
    train_names = set((Path(cfg.SPLITS_DIR) / "train.txt").read_text().splitlines()) - {""}
    images = {i["id"]: i for i in coco["images"] if i["file_name"] in train_names}
    stats, per_image = train_statistics(coco, set(images))
    skins = json.loads((Path(args.skins) / "skins.json").read_text())
    add_clipped_share(skins, Path(args.skins))
    print(f"{len(skins)} skins {dict(Counter(cfg.ANNOTATION_CLASSES[s['category_id']] for s in skins.values()))}, "
          f"from {dict(Counter(s.get('dataset', 'dataset_270') for s in skins.values()))}, {len(images)} base photos")
    DATA.update(args=args, images=images, per_image=per_image, stats=dict(stats), skins=skins)
    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if args.preview:
        (out / "preview").mkdir(exist_ok=True)
    workers = max(1, min(args.workers, args.n))
    size = CHUNK
    chunks = [list(range(i, min(args.n, i + size))) for i in range(0, args.n, size)]
    scenes = []
    if workers == 1:
        for chunk in chunks:
            scenes += generate_chunk(chunk)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for done in pool.imap_unordered(generate_chunk, chunks):
                scenes += done
                print(f"{len(scenes)} / {args.n} scenes", flush=True)
    result = {"images": [], "annotations": [],
              "categories": [{"id": i, "name": name, "supercategory": "tardigrade"}
                             for i, name in enumerate(cfg.ANNOTATION_CLASSES) if i > 0]}
    for scene in sorted(scenes, key=lambda s: s["n"]):
        image_id = scene["n"] + 1
        result["images"].append(dict(id=image_id, file_name=scene["file_name"], width=scene["width"],
                                     height=scene["height"], background=scene["background"],
                                     microscope=scene["microscope"], zoom=scene["zoom"]))
        for label in scene["labels"]:
            x, y, w, h = label["bbox"]
            result["annotations"].append(dict(id=len(result["annotations"]) + 1, image_id=image_id,
                                              category_id=label["category_id"], bbox=[x, y, w, h], area=w * h,
                                              iscrowd=False, keypoints=label["keypoints"],
                                              num_keypoints=cfg.KEYPOINTS, source=label["source"]))
    (out / "annotations.json").write_text(json.dumps(result))
    final = Counter(training_class(a["category_id"]) for a in result["annotations"])
    total = sum(final.values())
    print(f"{args.n} scenes in {out}")
    print("objects:", {c: f"{v} ({v / total:.0%})" for c, v in sorted(final.items())},
          dict(Counter(cfg.ANNOTATION_CLASSES[a["category_id"]] for a in result["annotations"])))
    print("microscopes:", dict(Counter(i["microscope"] for i in result["images"])))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-n", type=int, default=12, help="number of scenes")
    parser.add_argument("--min_new", type=int, default=6)
    parser.add_argument("--max_new", type=int, default=20)
    parser.add_argument("--synthetic_background", type=float, default=0.85, help="share of synthetic backgrounds")
    parser.add_argument("--other_background", type=float, default=0.3,
                        help="share of the scenes on photos of other organisms (part of --synthetic_background)")
    parser.add_argument("--other_dir", default=str(OTHER_DIR))
    parser.add_argument("--zoom", type=float, default=0.25, help="share of the scenes seen closer (one tardigrade "
                                                                  "or a group enlarged)")
    parser.add_argument("--overlap", type=float, default=0.2, help="share of pasted tardigrades over another one")
    parser.add_argument("--max_bg_distance", type=float, default=12.0,
                        help="Lab distance of the backgrounds (real backgrounds only)")
    parser.add_argument("--class_targets", type=json.loads, default=CLASS_TARGETS,
                        help='share of each class the models learn over all objects, e.g. \'{"heter": 0.6, "eutar": 0.4}\'')
    parser.add_argument("--max_clipped", type=float, default=1.0,
                        help="skins with a larger share of overexposed pixels only on real backgrounds (default 1: "
                             "no limit, overexposed tardigrades occur in the photos too; e.g. 0.3 to limit them)")
    parser.add_argument("--no_colour_aug", action="store_true",
                        help="without the colour changes (skins, scenes, camera): to check their effect")
    parser.add_argument("--skins", default=str(SKINS_DIR))
    parser.add_argument("-o", "--out_dir", default=str(OUT_DIR))
    parser.add_argument("--preview", action="store_true", help="also images with the labels drawn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="parallel processes (default: all cores but 2)")
    arguments = parser.parse_args()
    arguments.class_targets = {str(k): float(v) for k, v in arguments.class_targets.items()}
    main(arguments)
