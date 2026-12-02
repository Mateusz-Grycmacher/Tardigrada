"""Procedural microscope backgrounds, so that the background colour, brightness and texture say nothing about the
class of the tardigrades on it: neutral from white to almost black, tinted or strongly coloured (as on the internet
photos: teal, blue, purple, pink, orange), smooth illumination gradients, mid-frequency
texture of the medium, debris (dark irregular particles), fibres and air bubbles.

    python -m synthetic.background -n 12 -o backgrounds.jpg     # a contact sheet to check them
"""
from argparse import ArgumentParser

import cv2
import numpy as np


def smooth_noise(shape, sigma, rng):
    """Gaussian random field with the given correlation length [px], zero mean, unit standard deviation."""
    small = (max(2, int(shape[0] / sigma * 2)), max(2, int(shape[1] / sigma * 2)))
    field = cv2.resize(rng.normal(0, 1, small).astype(np.float32), (shape[1], shape[0]),
                       interpolation=cv2.INTER_CUBIC)
    return field / (field.std() + 1e-6)


def random_colour(rng):
    """Background colour (BGR, 0-1). Like the photos on the internet: near-neutral from white to dark grey, tinted
    (beige, lavender, pale blue or green) or strongly coloured by filters and lamps (teal, blue, purple, pink, orange)."""
    kind = rng.choice(["neutral", "tinted", "coloured"], p=[0.45, 0.3, 0.25])
    if kind == "neutral":
        saturation, value = rng.uniform(0, 0.06), rng.choice([rng.uniform(0.75, 1.0), rng.uniform(0.35, 0.75),
                                                               rng.uniform(0.08, 0.35)], p=[0.45, 0.35, 0.2])
    elif kind == "tinted":
        saturation, value = rng.uniform(0.08, 0.3), rng.uniform(0.55, 1.0)
    else:
        saturation, value = rng.uniform(0.3, 0.65), rng.uniform(0.35, 0.95)
    hue = rng.uniform(0, 180)
    hsv = np.uint8([[[hue, saturation * 255, value * 255]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


def debris_colour(rng):
    """Debris and fibres: dark, brownish, greenish or greyish."""
    hsv = np.uint8([[[rng.uniform(10, 70), rng.uniform(0, 0.6) * 255, rng.uniform(0.05, 0.6) * 255]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


def blob(rng, size):
    """Irregular particle mask (float, 0-1) of about size px."""
    n = rng.integers(6, 14)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    radii = size / 2 * rng.uniform(0.4, 1.0, n)
    canvas = int(size * 1.4) + 4
    centre = canvas / 2
    points = np.column_stack([centre + radii * np.cos(angles), centre + radii * np.sin(angles)]).astype(np.int32)
    mask = np.zeros((canvas, canvas), np.float32)
    cv2.fillPoly(mask, [points], 1.0)
    return cv2.GaussianBlur(mask, (0, 0), max(0.6, size / 15))


def add_debris(image, rng, n):
    h, w = image.shape[:2]
    for _ in range(n):
        size = float(np.exp(rng.uniform(np.log(3), np.log(90))))
        mask = blob(rng, size)
        colour = debris_colour(rng)
        x, y = rng.integers(0, w - mask.shape[1]), rng.integers(0, h - mask.shape[0])
        alpha = mask[..., None] * rng.uniform(0.4, 1.0)
        region = image[y:y + mask.shape[0], x:x + mask.shape[1]]
        region[:] = region * (1 - alpha) + colour * alpha


def add_fibres(image, rng, n):
    h, w = image.shape[:2]
    for _ in range(n):
        points = [rng.uniform([0, 0], [w, h])]
        heading = rng.uniform(0, 2 * np.pi)
        for _ in range(rng.integers(5, 30)):
            heading += rng.normal(0, 0.25)
            points.append(points[-1] + rng.uniform(10, 40) * np.array([np.cos(heading), np.sin(heading)]))
        points = np.array(points)
        # drawn and blurred only in the box of the fibre
        x0, y0 = np.clip(np.floor(points.min(0)) - 8, 0, [w, h]).astype(int)
        x1, y1 = np.clip(np.ceil(points.max(0)) + 8, 0, [w, h]).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        layer = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.polylines(layer, [(points - [x0, y0]).astype(np.int32)], False, 1.0, int(rng.integers(1, 4)),
                      cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.5, 1.5))[..., None] * rng.uniform(0.2, 0.7)
        region = image[y0:y1, x0:x1]
        region[:] = region * (1 - layer) + debris_colour(rng) * layer


def add_bubbles(image, rng, n):
    """Air bubbles: a dark ring with a bright centre (transmitted light)."""
    h, w = image.shape[:2]
    for _ in range(n):
        radius = rng.uniform(5, 60)
        x, y = rng.uniform(radius, w - radius), rng.uniform(radius, h - radius)
        # drawn only in the box of the bubble
        x0, y0 = int(max(0, x - 2 * radius)), int(max(0, y - 2 * radius))
        x1, y1 = int(min(w, x + 2 * radius)), int(min(h, y + 2 * radius))
        region = image[y0:y1, x0:x1]
        cx, cy = int(x) - x0, int(y) - y0
        ring = np.zeros(region.shape[:2], np.float32)
        cv2.circle(ring, (cx, cy), int(radius), 1.0, max(1, int(radius * rng.uniform(0.1, 0.3))), cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (0, 0), 1.0)[..., None] * rng.uniform(0.4, 0.9)
        region[:] = region * (1 - ring) + 0.05 * ring
        centre = np.zeros(region.shape[:2], np.float32)
        cv2.circle(centre, (cx, cy), max(1, int(radius * 0.5)), 1.0, -1, cv2.LINE_AA)
        region[:] = np.clip(region + cv2.GaussianBlur(centre, (0, 0), radius * 0.2)[..., None] * 0.15, 0, 1)


def synthetic_background(rng, size=(1920, 2560)):
    """A background image (uint8 BGR, height x width)."""
    h, w = size
    top, bottom = random_colour(rng), random_colour(rng)
    mix = rng.uniform(0, 0.4)  # a second colour, as a smooth gradient
    angle = rng.uniform(0, 2 * np.pi)
    gradient = np.clip(0.5 + (np.linspace(-0.5, 0.5, w)[None, :, None] * np.cos(angle)
                              + np.linspace(-0.5, 0.5, h)[:, None, None] * np.sin(angle)), 0, 1).astype(np.float32)
    image = top * (1 - mix * gradient) + bottom * mix * gradient
    # uneven illumination (large scale) and texture of the medium (mid scale)
    image *= 1 + rng.uniform(0.01, 0.06) * smooth_noise((h, w), rng.uniform(700, 1600), rng)[..., None]
    image *= 1 + rng.uniform(0.003, 0.02) * smooth_noise((h, w), rng.uniform(4, 30), rng)[..., None]
    image = np.clip(image, 0, 1).astype(np.float32)
    add_debris(image, rng, int(rng.integers(0, 80)))
    add_fibres(image, rng, int(rng.poisson(1.5)))
    add_bubbles(image, rng, int(rng.poisson(0.8)))
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-n", type=int, default=12)
    parser.add_argument("-o", "--output", default="backgrounds.jpg")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    tiles = [cv2.resize(synthetic_background(rng), (480, 360)) for _ in range(args.n)]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(args.output, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
