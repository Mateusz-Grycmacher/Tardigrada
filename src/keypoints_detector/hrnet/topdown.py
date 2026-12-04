"""Top-down keypoint inference without MMPose, as MMPose does it with the configs in hrnet/configs: the crop of each
box (UDP affine transform, the box padded and set to the aspect ratio of the input), the normalisation, the flip test
and the decoding of the heatmaps (UDP with DARK sub-pixel refinement). The app needs only the exported model.

Structured decoding (structured_decode, used by the app): instead of the maximum of each heatmap, the skeleton among
the strongest peaks within the box that is both likely by the heatmaps and plausible by the geometry of the annotated
tardigrades (PRIOR): the axis points in order without sharp turns, the width points beside point 4 on both sides of the
axis, point 6 on its side. A skeleton that still breaks it is flagged for a check."""
import cv2
import numpy as np

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB, as the PoseDataPreprocessor of the configs
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
FLIP_INDICES = [0, 1, 2, 3, 4, 6, 5]  # a horizontal flip swaps the width points (hrnet/tardigrade.py)
# axis keypoints at the same distance from the two ends: a model unsure which end is the head puts a peak at both
AXIS_PAIRS = ((0, 4), (1, 3))


def box_center_scale(box, padding, input_size):
    """Center and size of the crop of an xyxy box: padded and with the aspect ratio of the input (w / h)."""
    box = np.asarray(box, dtype=np.float32)
    center = (box[:2] + box[2:]) * 0.5
    w, h = (box[2:] - box[:2]) * padding
    aspect_ratio = input_size[0] / input_size[1]
    scale = np.array([w, w / aspect_ratio] if w > h * aspect_ratio else [h * aspect_ratio, h], dtype=np.float32)
    return center, scale


def udp_warp_matrix(center, scale, output_size):
    """Affine transformation of the crop under the unbiased (UDP) constraint, without rotation."""
    scale_x = (output_size[0] - 1) / scale[0]
    scale_y = (output_size[1] - 1) / scale[1]
    return np.array([[scale_x, 0, scale_x * (0.5 * scale[0] - center[0])],
                     [0, scale_y, scale_y * (0.5 * scale[1] - center[1])]], dtype=np.float32)


def crop_boxes(img_bgr, boxes, input_size=(256, 256), padding=1.25):
    """Normalised RGB crops (N, 3, H, W) of the boxes, and their centers and sizes in the image."""
    crops, centers, scales = [], [], []
    for box in boxes:
        center, scale = box_center_scale(box, padding, input_size)
        crop = cv2.warpAffine(img_bgr, udp_warp_matrix(center, scale, input_size), tuple(input_size),
                              flags=cv2.INTER_LINEAR)
        crops.append(((crop[..., ::-1].astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
        centers.append(center)
        scales.append(scale)
    crops = np.stack(crops) if crops else np.zeros((0, 3, input_size[1], input_size[0]), dtype=np.float32)
    return np.ascontiguousarray(crops), np.asarray(centers).reshape(-1, 2), np.asarray(scales).reshape(-1, 2)


def flip_back(heatmaps):
    """Heatmaps of horizontally flipped crops back to the original orientation and keypoint order."""
    return heatmaps[:, FLIP_INDICES, :, ::-1]


def gaussian_blur(heatmaps, kernel=11):
    """Blur each heatmap (K, H, W) keeping its maximum, with a border as large as the kernel."""
    border = (kernel - 1) // 2
    out = np.empty_like(heatmaps)
    for k, heatmap in enumerate(heatmaps):
        padded = np.zeros((heatmap.shape[0] + 2 * border, heatmap.shape[1] + 2 * border), dtype=np.float32)
        padded[border:-border, border:-border] = heatmap
        blurred = cv2.GaussianBlur(padded, (kernel, kernel), 0)[border:-border, border:-border]
        out[k] = blurred * (heatmap.max() / blurred.max())
    return out


def separate_axis_pairs(heatmaps, keypoints, radius=4):
    """If both keypoints of an axis pair (AXIS_PAIRS) are at the same peak, the model is unsure which end is the
    head and both chose the same end; then they get the two strongest separate peaks of their summed heatmaps, each
    the one where its own heatmap is higher. In place; other keypoints are not changed."""
    H, W = heatmaps.shape[1:]
    yy, xx = np.mgrid[:H, :W]
    for a, b in AXIS_PAIRS:
        if np.linalg.norm(keypoints[a] - keypoints[b]) > radius:
            continue
        summed = heatmaps[a] + heatmaps[b]
        y1, x1 = np.unravel_index(summed.argmax(), (H, W))
        rest = np.where((xx - x1) ** 2 + (yy - y1) ** 2 <= (2 * radius) ** 2, -np.inf, summed)
        y2, x2 = np.unravel_index(rest.argmax(), (H, W))
        if heatmaps[a][y1, x1] + heatmaps[b][y2, x2] >= heatmaps[a][y2, x2] + heatmaps[b][y1, x1]:
            keypoints[a], keypoints[b] = (x1, y1), (x2, y2)
        else:
            keypoints[a], keypoints[b] = (x2, y2), (x1, y1)
    return keypoints


def dark_refine(log_map, keypoint, max_step=None):
    """Sub-pixel position of a heatmap maximum: a Newton step on the log of the blurred heatmap (DARK), at most
    max_step pixels in each direction if given. log_map is padded by 1 pixel."""
    px, py = int(keypoint[0]) + 1, int(keypoint[1]) + 1
    m = log_map
    dx = 0.5 * (m[py, px + 1] - m[py, px - 1])
    dy = 0.5 * (m[py + 1, px] - m[py - 1, px])
    dxx = m[py, px + 1] - 2 * m[py, px] + m[py, px - 1]
    dyy = m[py + 1, px] - 2 * m[py, px] + m[py - 1, px]
    dxy = 0.5 * (m[py + 1, px + 1] - m[py, px + 1] - m[py + 1, px] + 2 * m[py, px]
                 - m[py, px - 1] - m[py - 1, px] + m[py - 1, px - 1])
    hessian = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
    step = np.linalg.inv(hessian) @ np.array([dx, dy])
    if max_step is not None:
        step = np.clip(np.nan_to_num(step), -max_step, max_step)
    return keypoint - step


# Geometry of the annotations (the 3997 tardigrades of the dataset_270 train split; keypoint_prior.py): the shares of
# the length of the 4 segments of the body axis (1-2, 2-3, 3-4, 4-5), the log of width / length, the centre of the
# width points relative to point 4 (along and across the axis 3-5, in widths), and the side of point 6 (right of the
# axis from the head: -1 in image coordinates).
PRIOR = {"segments_mean": [0.2, 0.215, 0.234, 0.351], "segments_sd": [0.05, 0.027, 0.03, 0.048],
         "log_ratio_mean": -1.418, "log_ratio_sd": 0.316, "centre_along_mean": 0.253, "centre_along_sd": 0.163,
         "centre_across_mean": -0.003, "centre_across_sd": 0.079, "side_6": -1}
SUSPECT_COST = 21.0  # geometry cost above which a skeleton is flagged for a check: 0.1 % of the annotations


def geometry_cost(points, prior=PRIOR):
    """Cost (negative log-prior, robust) of skeletons (..., 7, 2): proportions of the body axis, sharp turns of it,
    width / length, the width points beside point 4, on both sides of the axis, point 6 on its usual side."""
    def z2(value, mean, sd):
        return np.minimum(((value - mean) / sd) ** 2 / 2, 8.0)

    axis = points[..., :5, :]
    segments = np.diff(axis, axis=-2)
    seg_len = np.linalg.norm(segments, axis=-1) + 1e-6
    length = seg_len.sum(-1)
    cost = z2(seg_len / length[..., None], np.array(prior["segments_mean"]), np.array(prior["segments_sd"])).sum(-1)
    cos = (segments[..., :-1, :] * segments[..., 1:, :]).sum(-1) / (seg_len[..., :-1] * seg_len[..., 1:])
    cost = cost + 20 * np.clip(-0.45 - cos, 0, None).sum(-1)  # the axis turns back (never in the annotations)
    w6, w7 = points[..., 5, :], points[..., 6, :]
    width = np.linalg.norm(w6 - w7, axis=-1) + 1e-6
    cost = cost + z2(np.log(width / length), prior["log_ratio_mean"], prior["log_ratio_sd"])
    tangent = axis[..., 4, :] - axis[..., 2, :]
    tangent = tangent / (np.linalg.norm(tangent, axis=-1, keepdims=True) + 1e-6)
    centre = (w6 + w7) / 2
    offset = centre - axis[..., 3, :]
    along = (offset * tangent).sum(-1) / width
    across = (tangent[..., 0] * offset[..., 1] - tangent[..., 1] * offset[..., 0]) / width
    cost = cost + z2(along, prior["centre_along_mean"], prior["centre_along_sd"])
    cost = cost + z2(across, prior["centre_across_mean"], prior["centre_across_sd"])
    side = lambda p: np.sign(tangent[..., 0] * (p - centre)[..., 1] - tangent[..., 1] * (p - centre)[..., 0])
    s6, s7 = side(w6), side(w7)
    cost = cost + 20 * (s6 == s7) + 10 * (s6 != prior["side_6"])
    return cost


def peaks(heatmap, k=3, min_ratio=0.25):
    """The k strongest local maxima (x, y) of a heatmap that reach min_ratio of its maximum, strongest first (a
    heatmap without a positive value: its first pixel)."""
    local = ((heatmap == cv2.dilate(heatmap, np.ones((3, 3), np.uint8))) & (heatmap >= min_ratio * heatmap.max())
             & (heatmap > 0))
    ys, xs = np.nonzero(local)
    order = np.argsort(-heatmap[ys, xs])[:k]
    if len(order) == 0:
        y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
        return np.array([[x, y]])
    return np.stack([xs[order], ys[order]], axis=1)


def structured_decode(heatmaps, weight=0.5, k=3):
    """The skeleton of a tardigrade from the strongest peaks of its heatmaps (up to k per keypoint), the one with the
    highest sum of log heatmap values minus weight * geometry_cost. The two width points are chosen from the peaks of
    both width heatmaps (the sides may be swapped). Returns the peak positions (7, 2), the heatmap channel each comes
    from and the geometry cost of the skeleton."""
    log_h = np.log(np.clip(heatmaps, 1e-3, None))
    candidates = [peaks(h, k) for h in heatmaps[:5]]
    width_pool = [(c, p) for c in (5, 6) for p in peaks(heatmaps[c], k)]
    grids = np.meshgrid(*[np.arange(len(c)) for c in candidates], np.arange(len(width_pool)),
                        np.arange(len(width_pool)), indexing="ij")
    index = np.stack([g.ravel() for g in grids], axis=1)
    index = index[index[:, 5] != index[:, 6]]
    if len(index) == 0:  # a single peak for both width points: the plain maxima
        points = np.array([peaks(h, 1)[0] for h in heatmaps], dtype=np.float64)
        return points, np.arange(7), float(geometry_cost(points))
    pool_xy = np.array([p for _, p in width_pool])
    pool_channel = np.array([c for c, _ in width_pool])
    points = np.concatenate([np.stack([candidates[j][index[:, j]] for j in range(5)], axis=1),
                             pool_xy[index[:, 5:7]]], axis=1).astype(np.float64)
    channels = np.concatenate([np.tile(np.arange(5), (len(index), 1)), pool_channel[index[:, 5:7]]], axis=1)
    xy = points.astype(int)
    evidence = log_h[channels, xy[..., 1], xy[..., 0]].sum(1)
    geometry = geometry_cost(points)
    best = int(np.argmax(evidence - weight * geometry))
    return points[best], channels[best], float(geometry[best])


def decode_heatmaps(heatmaps, blur_kernel=11, separate_pairs=True, structured=False, box=None):
    """Keypoints (K, 2) in heatmap pixels and scores (K,) of one instance, refined by a Newton step on the log of the
    blurred heatmap (DARK). Plain: the maximum of each heatmap (with the axis pairs separated, separate_axis_pairs).
    structured: the peaks are looked for within the box (x1, y1, x2, y2 in heatmap pixels, if given, with a margin
    of 2 pixels; the annotations never leave it) and the skeleton is chosen by structured_decode; the refinement then
    moves a keypoint by at most a pixel and keeps it in the box. Also returns whether the skeleton breaks the usual
    geometry (structured only; always False otherwise)."""
    K, H, W = heatmaps.shape
    heatmaps = heatmaps.astype(np.float32)
    suspect, limits = False, None
    if structured and K == len(FLIP_INDICES):
        search = heatmaps
        if box is not None:
            x1, y1, x2, y2 = box
            limits = (max(0, x1 - 2), max(0, y1 - 2), min(W - 1, x2 + 2), min(H - 1, y2 + 2))
            if limits[2] > limits[0] and limits[3] > limits[1]:
                mask = np.zeros((H, W), dtype=bool)
                mask[int(np.ceil(limits[1])):int(limits[3]) + 1, int(np.ceil(limits[0])):int(limits[2]) + 1] = True
                inside = np.where(mask, heatmaps, 0.0).astype(np.float32)
                # a heatmap without a positive value in the box keeps all its own (its peak is used, clipped below)
                search = np.where((inside.reshape(K, -1).max(1) > 0)[:, None, None], inside, heatmaps)
            else:
                limits = None
        keypoints, channels, cost = structured_decode(search)
        keypoints = keypoints.astype(np.float32)
        suspect = cost > SUSPECT_COST
    else:
        flat = heatmaps.reshape(K, -1)
        y, x = np.unravel_index(flat.argmax(axis=1), (H, W))
        keypoints = np.stack([x, y], axis=1).astype(np.float32)
        channels = np.arange(K)
        if separate_pairs and K == len(FLIP_INDICES):
            separate_axis_pairs(heatmaps, keypoints)
    scores = heatmaps[channels, keypoints[:, 1].astype(int), keypoints[:, 0].astype(int)]
    keypoints[scores <= 0] = -1

    log_map = np.log(np.clip(gaussian_blur(heatmaps, blur_kernel), 1e-3, 50.0))
    log_map = np.pad(log_map, ((0, 0), (1, 1), (1, 1)), mode="edge")
    for k in range(K):
        keypoints[k] = dark_refine(log_map[channels[k]], keypoints[k], 1.0 if structured else None)
    if limits is not None:
        keypoints = np.clip(keypoints, limits[:2], limits[2:]).astype(np.float32)
    return keypoints, scores, suspect


def keypoints_to_image(heatmaps, centers, scales, separate_pairs=True, structured=False, boxes=None):
    """Keypoints (N, K, 2), scores (N, K) and the flags of a suspect skeleton (N,) in the image from the heatmaps
    (N, K, H, W) of the crops; structured: decode_heatmaps with the skeleton prior, within the boxes (N, 4, xyxy in
    the image) if given."""
    n, k, h, w = heatmaps.shape
    keypoints, scores = np.zeros((n, k, 2), dtype=np.float32), np.zeros((n, k), dtype=np.float32)
    suspect = np.zeros(n, dtype=bool)
    for i in range(n):
        box = None
        if boxes is not None:  # the box in heatmap pixels
            corners = np.asarray(boxes[i], dtype=np.float32).reshape(2, 2)
            box = ((corners - centers[i] + 0.5 * scales[i]) / scales[i] * [w - 1, h - 1]).ravel()
        kpts, scores[i], suspect[i] = decode_heatmaps(heatmaps[i], separate_pairs=separate_pairs,
                                                      structured=structured, box=box)
        keypoints[i] = kpts / [w - 1, h - 1] * scales[i] + centers[i] - 0.5 * scales[i]
    return keypoints, scores, suspect
