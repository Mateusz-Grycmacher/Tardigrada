"""Re-posing of a real tardigrade along a new body axis: the skin (RGBA crop and its keypoints) is unrolled in body
coordinates (position along its axis, signed distance from it) and rolled onto a target axis of the same length.
The keypoints go through the same mapping, so the labels of the new pose are as exact as the original annotation.

The target axis comes from synthetic.morphology (the bend of the pose); the bend is reduced if the body would fold
onto itself (radius of curvature below the half width of the band with the legs).
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from keypoints_detector.morphometry import spline_points
from synthetic import morphology as morph

N_AXIS = 241


def resample(polyline, n=N_AXIS):
    """Points evenly spaced along a polyline, unit tangents, left normals and the length."""
    seg = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    points = np.column_stack([np.interp(t, s, polyline[:, i]) for i in range(2)])
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    return points, tangents, np.column_stack([-tangents[:, 1], tangents[:, 0]]), s[-1]


def body_coordinates(points, tangents, normals, xy, max_distance=np.inf):
    """For each point of xy (m, 2): index of the nearest axis point, signed distance along the normal, and the
    distance along the tangent (beyond the ends of the axis). Points farther than max_distance from the axis are not
    resolved: their distance is set to infinity (KD-tree query with an upper bound, so far pixels cost nothing)."""
    distance, index = cKDTree(points).query(xy, distance_upper_bound=max_distance)
    far = ~np.isfinite(distance)
    index = np.where(far, 0, index)
    offset = xy - points[index]
    along = (offset * tangents[index]).sum(1)
    along = np.where((index == 0) & (along < 0) | (index == len(points) - 1) & (along > 0), along, 0)
    across = np.where(far, np.inf, (offset * normals[index]).sum(1))
    return index, across, np.where(far, 0, along)


def target_axis(length, spec, band_half_width, rotation=0.0):
    """The target axis (pixels) of the specimen's pose, rotated by rotation [rad], with the bend reduced until the
    band of the body with its legs does not fold onto itself."""
    for _ in range(12):
        _, points3, tangents3, left3, _ = morph.spine(spec, N_AXIS)
        heading = np.unwrap(np.arctan2(tangents3[:, 1], tangents3[:, 0]))
        curvature = np.abs(np.gradient(heading)) * (N_AXIS - 1) / length
        if curvature.max() * band_half_width < 0.9:
            break
        spec.bend *= 0.85
    c, s = np.cos(rotation), np.sin(rotation)
    rot = np.array([[c, -s], [s, c]])
    return points3[:, :2] @ rot.T * length, tangents3[:, :2] @ rot.T, left3[:, :2] @ rot.T


def repose(skin_rgba, kpts, spec, band=1.0, flip=False, rotation=0.0):
    """The skin re-posed along the axis of spec (same length). band: half width of the mapped band, in body widths
    beyond the half width of the body (covers the legs). Returns the RGBA image, the 7 keypoints in it and quality
    measures: the area of the mask after / before (a fold or a smear of the skin changes it) and the length of the
    mask along the edge of the band relative to the body width (a straight cut of the animal)."""
    image = skin_rgba
    kpts = np.asarray(kpts, dtype=np.float64).copy()
    if flip:  # mirror: the left and right side swap, so do the width keypoints
        image = image[:, ::-1].copy()
        kpts[:, 0] = image.shape[1] - 1 - kpts[:, 0]
        kpts[[5, 6]] = kpts[[6, 5]]
    src_points, src_tangents, src_normals, length = resample(spline_points(kpts, num_pts_inter=60))
    width = np.linalg.norm(kpts[5] - kpts[6])
    half = width / 2 + band * width
    # extent of the animal around its axis in the skin (legs included): the alpha mask in body coordinates
    alpha = image[..., 3]
    ys, xs = np.nonzero(alpha > 8)
    _, d_src, along_src = body_coordinates(src_points, src_tangents, src_normals,
                                           np.column_stack([xs, ys]).astype(np.float64))
    half = min(half, np.abs(d_src).max() + 2)
    end_pad = max(2.0, np.abs(along_src).max() + 2)
    tgt_points, tgt_tangents, tgt_normals = target_axis(length, spec, half, rotation)
    lo = tgt_points.min(0) - half - end_pad
    hi = tgt_points.max(0) + half + end_pad
    tgt_points = tgt_points - lo
    size = np.ceil(hi - lo).astype(int) + 1
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    grid = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    index, d, along = body_coordinates(tgt_points, tgt_tangents, tgt_normals, grid,
                                       max_distance=np.hypot(half, end_pad) + 2)
    finite = np.where(np.isfinite(d), d, 0)
    source = src_points[index] + src_normals[index] * finite[:, None] + src_tangents[index] * along[:, None]
    source[~np.isfinite(d)] = -10  # outside the source: transparent
    map_x = source[:, 0].reshape(size[1], size[0]).astype(np.float32)
    map_y = source[:, 1].reshape(size[1], size[0]).astype(np.float32)
    out = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # outside the band (where the nearest axis point is ambiguous) nothing is taken
    outside = (np.abs(d) > half).reshape(size[1], size[0])
    out[outside, 3] = 0
    opaque = out[..., 3] > 127
    edge = (np.abs(np.abs(np.where(np.isfinite(d), d, 1e9)) - half) < 1.5).reshape(size[1], size[0])
    quality = dict(area_ratio=float(opaque.sum() / max(1, (image[..., 3] > 127).sum())),
                   edge_cut=float((edge & opaque).sum() / max(width, 1e-9)))
    # axis keypoints: their body coordinates in the skin, then the target axis (the length stays)
    k_index, k_d, k_along = body_coordinates(src_points, src_tangents, src_normals, kpts)
    new_kpts = tgt_points[k_index] + tgt_normals[k_index] * k_d[:, None] + tgt_tangents[k_index] * k_along[:, None]
    # width keypoints as a pair: their centre in body coordinates and the half width vector in the local frame of the
    # axis there, so that the width stays exactly (mapped one by one, an oblique pair would stretch or shrink)
    centre = kpts[5:7].mean(axis=0, keepdims=True)
    (i,), (d,), (a,) = body_coordinates(src_points, src_tangents, src_normals, centre)
    half_vector = (kpts[5] - kpts[6]) / 2
    along, across = half_vector @ src_tangents[i], half_vector @ src_normals[i]
    new_centre = tgt_points[i] + tgt_normals[i] * d + tgt_tangents[i] * a
    offset = tgt_tangents[i] * along + tgt_normals[i] * across
    new_kpts[5], new_kpts[6] = new_centre + offset, new_centre - offset
    return out, new_kpts, quality
