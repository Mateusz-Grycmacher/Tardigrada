"""Simulation of microscopes and illumination on a whole composed scene, with the labels moved where the geometry
changes (lens distortion). Profiles:

- stereo_reflected:    stereomicroscope, incident light: uneven illumination from the lamps
- stereo_transmitted:  stereomicroscope, transmitted light: bright background, vignetting
- brightfield:         compound microscope: circular field of view, vignetting, lateral chromatic aberration,
                       field curvature (blur towards the edges)
- phase_contrast:      bright halos around objects
- dic:                 relief (oblique illumination, differential interference contrast)
- phone_eyepiece:      phone through the eyepiece: circular aperture (sometimes with a coloured fringe), strong
                       vignetting, motion blur, strong JPEG compression

Any profile may also get a colour cast of the whole frame (filters, lamps, phone white balance: teal, blue, pink...),
limited so that the colours of the tardigrades are not turned into other ones.

Common to all: barrel / pincushion distortion (the keypoints and boxes go through it), lower camera resolution,
defocus, sensor noise, in-camera sharpening, white balance, gamma, JPEG quality. Transformations that would swap the
look of the classes (inverting the brightness, dark field) are not used: a black and a translucent tardigrade differ
by it. The strengths are moderate, because the training adds its own colour augmentation on top.
"""
import cv2
import numpy as np

PROFILES = {"stereo_reflected": 0.3, "stereo_transmitted": 0.2, "brightfield": 0.2, "phase_contrast": 0.1,
            "dic": 0.1, "phone_eyepiece": 0.1}


# ------------------------------------------------------------------------------------------- geometry (with labels)
def distort_points(points, k1, k2, centre, scale):
    p = (np.asarray(points, dtype=np.float64) - centre) / scale
    r2 = (p ** 2).sum(-1, keepdims=True)
    return p * (1 + k1 * r2 + k2 * r2 ** 2) * scale + centre


def radial_distortion(image, k1, k2):
    """Barrel (k1 < 0) or pincushion (k1 > 0) distortion of the image, zoomed in just enough that every output pixel
    comes from inside the image (no stretched border pixels at the edges of the frame); returns the image and a
    function that maps points of the original image to the output one."""
    h, w = image.shape[:2]
    centre, scale = np.array([(w - 1) / 2, (h - 1) / 2]), max(w, h) / 2
    # inverse of the forward model by fixed-point iteration (the source point of each output pixel), on a coarse
    # grid; the map is smooth, so it is interpolated to the full image. The coarse samples lie where cv2.resize
    # expects them ((i + 0.5) * step - 0.5), so the interpolated map is exact at every pixel.
    step = 8
    gh, gw = -(-h // step) + 1, -(-w // step) + 1
    ys, xs = np.meshgrid((np.arange(gh) + 0.5) * step - 0.5, (np.arange(gw) + 0.5) * step - 0.5, indexing="ij")
    p_d = (np.stack([xs, ys], -1) - centre) / scale
    p = p_d.copy()
    for _ in range(40):
        r2 = (p ** 2).sum(-1, keepdims=True)
        p = p_d / (1 + k1 * r2 + k2 * r2 ** 2)
    coarse = (p * scale + centre).astype(np.float32)
    source = cv2.resize(coarse, (gw * step, gh * step), interpolation=cv2.INTER_LINEAR)[:h, :w]
    # zoom: shrink the source map about the centre until it stays inside the image
    reach = np.abs(source - centre.astype(np.float32)).reshape(-1, 2).max(axis=0)
    zoom = float(min(1.0, centre[0] / reach[0], centre[1] / reach[1]))
    source = centre.astype(np.float32) + (source - centre.astype(np.float32)) * zoom
    out = cv2.remap(image, source[..., 0], source[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, lambda pts: distort_points(centre + (np.asarray(pts, dtype=np.float64) - centre) / zoom, k1, k2,
                                           centre, scale)


def transform_labels(labels, mapping):
    """Keypoints through the mapping; boxes: the box of the mapped points of their outline."""
    for label in labels:
        kpts = np.array(label["keypoints"], dtype=np.float64).reshape(-1, 3)
        kpts[:, :2] = mapping(kpts[:, :2])
        label["keypoints"] = [round(float(v), 2) for v in kpts.ravel()]
        x, y, w, h = label["bbox"]
        t = np.linspace(0, 1, 16)
        outline = np.concatenate([np.column_stack([x + w * t, np.full(16, y)]),
                                  np.column_stack([x + w * t, np.full(16, y + h)]),
                                  np.column_stack([np.full(16, x), y + h * t]),
                                  np.column_stack([np.full(16, x + w), y + h * t])])
        mapped = mapping(outline)
        x0, y0 = mapped.min(0)
        x1, y1 = mapped.max(0)
        label["bbox"] = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
    return labels


def keypoints_inside(label, width, height):
    """Whether all keypoints are in the frame (the box may reach beyond it, e.g. with a leg)."""
    kpts = np.array(label["keypoints"], dtype=np.float64).reshape(-1, 3)[:, :2]
    return bool((kpts >= 0).all() and (kpts < [width, height]).all())


def clip_box(label, width, height):
    x, y, w, h = label["bbox"]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    label["bbox"] = [x0, y0, x1 - x0, y1 - y0]
    return label


# ---------------------------------------------------------------------------------------------- photometric effects
def radius_map(h, w, centre=None):
    centre = np.array([w / 2, h / 2]) if centre is None else centre
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (np.hypot(w, h) / 2)


def vignetting(image, strength, rng):
    h, w = image.shape[:2]
    centre = np.array([w / 2, h / 2]) + rng.normal(0, 0.08, 2) * [w, h]
    r = radius_map(h, w, centre)
    return image * (1 - strength * r ** 2)[..., None]


def rainbow_rim(image, centre, radius, rng):
    """A coloured fringe at the edge of the eyepiece's field (chromatic aberration of the eyepiece)."""
    h, w = image.shape[:2]
    r = radius_map(h, w, centre)
    out = image.copy()
    width = rng.uniform(0.01, 0.03)
    for channel, shift in ((2, -width), (1, 0.0), (0, width)):  # red inside, blue outside
        ring = np.exp(-((r - radius - shift) / (width * 0.6)) ** 2)
        out[..., channel] += rng.uniform(0.2, 0.5) * ring
    return out


def circular_field(image, labels, rng, darkness=0.03):
    """The round field of view of an eyepiece: dark outside a soft-edged circle. The radius is chosen so that the
    circle cuts no tardigrade; the ones outside it are no longer visible and lose their labels."""
    h, w = image.shape[:2]
    centre = np.array([w / 2, h / 2]) + rng.normal(0, 0.05, 2) * [w, h]
    norm = np.hypot(w, h) / 2
    spans = []
    for label in labels:
        x, y, bw, bh = label["bbox"]
        corners = np.array([[x, y], [x + bw, y], [x, y + bh], [x + bw, y + bh]])
        r = np.linalg.norm(corners - centre, axis=1) / norm
        nearest = np.linalg.norm(np.clip(centre, [x, y], [x + bw, y + bh]) - centre) / norm
        spans.append((nearest - 0.03, r.max() + 0.03))
    for _ in range(50):
        radius = rng.uniform(0.75, 1.1) * min(w, h) / 2 / norm
        if all(not lo < radius < hi for lo, hi in spans):
            break
    else:
        return image, labels
    r = radius_map(h, w, centre)
    edge = np.clip((radius - r) / 0.02, 0, 1)[..., None]
    kept = [label for label, (lo, hi) in zip(labels, spans) if hi <= radius]
    out = image * edge + darkness * (1 - edge)
    if rng.random() < 0.4:
        out = rainbow_rim(out, centre, radius, rng)
    return out, kept


def chromatic_aberration(image, amount):
    """Lateral chromatic aberration: the red and blue channels scaled about the centre (BGR image)."""
    h, w = image.shape[:2]
    out = image.copy()
    for channel, s in ((2, 1 + amount), (0, 1 - amount)):
        matrix = np.array([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]], dtype=np.float32)
        out[..., channel] = cv2.warpAffine(image[..., channel], matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    return out


def field_curvature(image, sigma):
    """Blur growing towards the edges of the field."""
    h, w = image.shape[:2]
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    weight = np.clip(radius_map(h, w) ** 2 * 1.5, 0, 1)[..., None]
    return image * (1 - weight) + blurred * weight


def phase_halo(image, rng):
    """Phase contrast: local contrast with bright halos around the objects."""
    sigma = rng.uniform(4, 12)
    return image + rng.uniform(0.15, 0.4) * (image - cv2.GaussianBlur(image, (0, 0), sigma))


def relief(image, rng):
    """DIC / oblique light: shading by the directional derivative of the brightness."""
    gray = cv2.cvtColor(np.clip(image, 0, 1).astype(np.float32), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(0.8, 2.0))
    angle = rng.uniform(0, 2 * np.pi)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return image + rng.uniform(0.15, 0.45) * (np.cos(angle) * gx + np.sin(angle) * gy)[..., None]


def uneven_lamps(image, rng):
    """Incident light from one or two lamps: a broad brightness gradient with a bright spot."""
    h, w = image.shape[:2]
    out = image.copy()
    for _ in range(rng.integers(1, 3)):
        centre = rng.uniform([-0.2 * w, -0.2 * h], [1.2 * w, 1.2 * h])
        r = radius_map(h, w, centre)
        out = out * (1 + rng.uniform(0.05, 0.2) * np.exp(-(r / rng.uniform(0.4, 1.0)) ** 2))[..., None]
    return out


def colour_cast(image, rng, strength=(0.15, 0.45), min_gain=0.55):
    """Colour cast of the whole frame (a filter, the lamp, the white balance of a phone): channel gains towards a
    random hue. The tardigrades are tinted with the background, as on the internet photos; the gains are limited
    (min_gain), so that the colour of a tardigrade (e.g. orange Echiniscus) is not turned into another."""
    hsv = np.uint8([[[rng.uniform(0, 180), 255, 255]]])
    tint = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255
    gains = 1 - rng.uniform(*strength) * (1 - tint)
    gains = np.maximum(gains / gains.max(), min_gain)
    return image * gains.astype(np.float32)


def camera(image, rng, jpeg=(70, 95), noise=(0.004, 0.02), lowres=0.3, colour=True):
    """Camera: resolution, defocus, white balance, gamma (colour=False: not, when the scene had its colour transform
    already, so that the changes do not add up), sensor noise, sharpening, JPEG (image float 0-1 BGR -> uint8)."""
    h, w = image.shape[:2]
    if rng.random() < lowres:  # a camera of lower resolution than the photo
        s = rng.uniform(0.4, 0.8)
        image = cv2.resize(cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h),
                           interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.8))
    if colour:
        image = image * rng.uniform(0.85, 1.15, 3).astype(np.float32)
        image = np.clip(image * rng.uniform(0.85, 1.15) + rng.uniform(-0.06, 0.06), 0, 1) ** rng.uniform(0.8, 1.25)
    image = np.clip(image, 0, 1)
    sigma = rng.uniform(*noise)
    image = image + rng.normal(0, 1, image.shape).astype(np.float32) * (sigma * (0.5 + np.sqrt(image)))
    if rng.random() < 0.4:
        image = image + rng.uniform(0.2, 0.8) * (image - cv2.GaussianBlur(image, (0, 0), rng.uniform(1, 2.5)))
    out = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    quality = int(rng.uniform(*jpeg))
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def simulate(image, labels, rng, profile=None, colour=True):
    """The scene (uint8 BGR) through a microscope profile (random by PROFILES if None); colour=False: without the
    colour changes of the camera (the scene had its own). Returns the image, the labels (moved by the distortion) and
    the profile name."""
    if profile is None:
        names = list(PROFILES)
        profile = names[rng.choice(len(names), p=np.array(list(PROFILES.values())) / sum(PROFILES.values()))]
    img = image.astype(np.float32) / 255
    if profile == "stereo_reflected":
        img = uneven_lamps(img, rng)
        img = vignetting(img, rng.uniform(0, 0.25), rng)
    elif profile == "stereo_transmitted":
        img = vignetting(img, rng.uniform(0.05, 0.35), rng)
    elif profile == "brightfield":
        img = field_curvature(img, rng.uniform(1, 3))
        img = chromatic_aberration(img, rng.uniform(0.0005, 0.002))
        img = vignetting(img, rng.uniform(0.1, 0.35), rng)
        if rng.random() < 0.5:
            img, labels = circular_field(img, labels, rng)
    elif profile == "phase_contrast":
        img = phase_halo(img, rng)
        img = vignetting(img, rng.uniform(0.1, 0.4), rng)
    elif profile == "dic":
        img = relief(img, rng)
    elif profile == "phone_eyepiece":
        img = vignetting(img, rng.uniform(0.2, 0.45), rng)
        if rng.random() < 0.5:
            length = int(rng.integers(3, 9))
            kernel = np.zeros((length, length), np.float32)
            kernel[length // 2] = 1 / length
            centre = (length / 2 - 0.5, length / 2 - 0.5)
            kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D(centre, rng.uniform(0, 180), 1), (length, length))
            img = cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))
        img, labels = circular_field(img, labels, rng, darkness=rng.uniform(0.0, 0.08))
    if colour and rng.random() < 0.35:  # a filter or a lamp colours the whole frame (not on top of the scene's own
        # colour transform: only one strong colour change per scene)
        img = colour_cast(img, rng)
        colour = False  # no second white balance of the camera on top
    img = np.clip(img, 0, 1)
    # lens distortion, with the labels
    # (ranges in which the distortion can be inverted up to the corners of a 4:3 frame)
    limit = 0.06 if profile in ("brightfield", "phone_eyepiece") else 0.03
    k1, k2 = rng.uniform(-limit, limit), rng.uniform(-0.005, 0.01)
    img, mapping = radial_distortion(img, k1, k2)
    labels = transform_labels(labels, mapping)
    # a tardigrade with a keypoint outside the frame is left without a label: its biomass can't be measured, so the
    # model must not detect it
    h, w = img.shape[:2]
    labels = [clip_box(label, w, h) for label in labels if keypoints_inside(label, w, h)]
    jpeg = (45, 80) if profile == "phone_eyepiece" else (70, 95)
    noise = (0.01, 0.035) if profile == "phone_eyepiece" else (0.003, 0.02)
    return camera(img, rng, jpeg=jpeg, noise=noise, colour=colour), labels, profile
