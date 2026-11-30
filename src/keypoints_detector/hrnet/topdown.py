"""Top-down keypoint inference without MMPose, as MMPose does it with the configs in hrnet/configs: the crop of each
box (UDP affine transform, the box padded and set to the aspect ratio of the input), the normalisation, the flip test
and the decoding of the heatmaps (UDP with DARK sub-pixel refinement). The app needs only the exported model."""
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


def decode_heatmaps(heatmaps, blur_kernel=11, separate_pairs=True):
    """Keypoints (K, 2) in heatmap pixels and scores (K,) of one instance: the maximum of each heatmap (with the axis
    pairs separated, separate_axis_pairs), refined by a Newton step on the log of the blurred heatmap (DARK)."""
    K, H, W = heatmaps.shape
    flat = heatmaps.reshape(K, -1)
    y, x = np.unravel_index(flat.argmax(axis=1), (H, W))
    keypoints = np.stack([x, y], axis=1).astype(np.float32)
    if separate_pairs and K == len(FLIP_INDICES):
        separate_axis_pairs(heatmaps, keypoints)
    scores = heatmaps[np.arange(K), keypoints[:, 1].astype(int), keypoints[:, 0].astype(int)]
    keypoints[scores <= 0] = -1

    log_map = np.log(np.clip(gaussian_blur(heatmaps.astype(np.float32), blur_kernel), 1e-3, 50.0))
    log_map = np.pad(log_map, ((0, 0), (1, 1), (1, 1)), mode="edge")
    for k in range(K):
        px, py = int(keypoints[k, 0]) + 1, int(keypoints[k, 1]) + 1  # in the padded map
        m = log_map[k]
        dx = 0.5 * (m[py, px + 1] - m[py, px - 1])
        dy = 0.5 * (m[py + 1, px] - m[py - 1, px])
        dxx = m[py, px + 1] - 2 * m[py, px] + m[py, px - 1]
        dyy = m[py + 1, px] - 2 * m[py, px] + m[py - 1, px]
        dxy = 0.5 * (m[py + 1, px + 1] - m[py, px + 1] - m[py + 1, px] + 2 * m[py, px]
                     - m[py, px - 1] - m[py - 1, px] + m[py - 1, px - 1])
        hessian = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
        keypoints[k] -= np.linalg.inv(hessian) @ np.array([dx, dy])
    return keypoints, scores


def keypoints_to_image(heatmaps, centers, scales, separate_pairs=True):
    """Keypoints (N, K, 2) and scores (N, K) in the image from the heatmaps (N, K, H, W) of the crops."""
    n, k, h, w = heatmaps.shape
    keypoints, scores = np.zeros((n, k, 2), dtype=np.float32), np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        kpts, scores[i] = decode_heatmaps(heatmaps[i], separate_pairs=separate_pairs)
        keypoints[i] = kpts / [w - 1, h - 1] * scales[i] + centers[i] - 0.5 * scales[i]
    return keypoints, scores
