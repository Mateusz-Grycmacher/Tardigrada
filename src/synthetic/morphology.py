"""Procedural tardigrade morphology without Blender (numpy only): the parameters of a specimen, the meshes of its body,
legs, head appendages, gut and eggs, and the 7 keypoints in the convention of the TarMass annotations.

Units: the body length L = 1 (scaled later). The animal lies on the substrate (z = 0), seen by a camera looking down -z:
in the dorsal view with the ventral side down, in the lateral view on its side (the dorsoventral axis in the image
plane). The keypoints follow dataset_270 (medians of 5257 annotated specimens): the 5 axis points from the head tip to
the posterior tip, the inner ones at about the leg pairs I-III; the 2 width points on the body outline (without the
legs) just behind the third leg pair (~0.70 L).

Morphotypes: the three groups of dataset_270 and the groups seen on openly licensed photos from the internet
(iNaturalist, Wikimedia Commons) that dataset_270 does not have. Their length / width ratios outside dataset_270 are
estimates from those photos, not measurements.
"""
from dataclasses import dataclass, field

import numpy as np

# median positions of the axis keypoints along the body (fraction of L) and of the width, per class (dataset_270)
AXIS_KPTS = {"eutar_bla": [0.0, 0.180, 0.396, 0.636, 1.0], "eutar_tra": [0.0, 0.234, 0.441, 0.657, 1.0],
             "heter_ech": [0.0, 0.218, 0.442, 0.672, 1.0]}
WIDTH_POS = {"eutar_bla": 0.69, "eutar_tra": 0.72, "heter_ech": 0.72}
CLASSES = ["eutar_bla", "heter_ech", "eutar_tra"]  # category ids 1, 2, 3 of the annotations

_BASE = dict(end_power=0.38, flatten=0.85, legs=(0.35, 0.6), claws="claws", head="round", plates=False,
             pattern="uniform", gut=None, eggs=0.0, lateral=0.1)
MORPHOTYPES = {
    # --- in dataset_270 (ratio: length / width mean, sd, min, max from the annotations)
    "eutar_black": dict(_BASE, cls="eutar_bla", ratio=(4.7, 0.9, 2.8, 6.5),
                        body=dict(color=(0.025, 0.02, 0.015), clear=0.0)),
    "eutar_translucent": dict(_BASE, cls="eutar_tra", ratio=(3.8, 0.8, 2.6, 5.4), end_power=0.42, flatten=0.8,
                              body=dict(color=(0.85, 0.85, 0.8), clear=0.6), gut=(0.35, 0.25, 0.12)),
    "echiniscus": dict(_BASE, cls="heter_ech", ratio=(2.25, 0.3, 1.8, 2.9), end_power=0.25, flatten=0.7,
                       legs=(0.3, 0.5), head="cirri", plates=True, lateral=0.3,
                       body=dict(color=(0.55, 0.18, 0.05), clear=0.25), gut=(0.12, 0.05, 0.02)),
    # --- seen on internet photos, not in dataset_270
    "ramazzottius": dict(_BASE, cls="eutar_bla", ratio=(3.9, 0.5, 3.0, 5.0), pattern="bands",
                         body=dict(color=(0.45, 0.25, 0.12), clear=0.3, band_color=(0.12, 0.06, 0.03))),
    "milnesium": dict(_BASE, cls="eutar_tra", ratio=(4.0, 0.6, 3.0, 5.5), legs=(0.5, 0.8), head="milnesium",
                      eggs=0.3, lateral=0.4, body=dict(color=(0.75, 0.6, 0.4), clear=0.6), gut=(0.4, 0.28, 0.12)),
    "macrobiotus": dict(_BASE, cls="eutar_tra", ratio=(3.4, 0.5, 2.6, 4.5), end_power=0.32, eggs=0.15,
                        body=dict(color=(0.85, 0.87, 0.82), clear=0.65), gut=[(0.2, 0.35, 0.1), (0.35, 0.22, 0.1)]),
    "dactylobiotus": dict(_BASE, cls="eutar_tra", ratio=(3.6, 0.5, 2.8, 4.6), legs=(0.55, 0.85), flatten=0.75,
                          body=dict(color=(0.85, 0.88, 0.8), clear=0.75), gut=(0.3, 0.35, 0.12)),
    "arthrotardigrada": dict(_BASE, cls="heter_ech", ratio=(2.4, 0.4, 1.8, 3.2), end_power=0.3, flatten=0.65,
                             legs=(0.45, 0.7), claws="digits", head="arthro", lateral=0.2,
                             body=dict(color=(0.9, 0.9, 0.88), clear=0.8), gut=(0.75, 0.45, 0.08)),
}

# total bend of the body axis [deg] (min, max); "s" bends one way, then the other
POSES = {"straight": (0, 15), "bent": (40, 90), "strongly_bent": (90, 140), "curled": (150, 200), "s": (60, 110)}
# leg pairs I-IV along the body; the 4th pair points backwards
LEG_PAIRS = (0.20, 0.42, 0.65, 0.93)


@dataclass
class Leg:
    u: float          # position along the body (fraction of L)
    side: int         # +1 left, -1 right (of the animal)
    length: float     # fraction of the body width
    spread: float     # angle from the lateral direction, + towards the head [rad]
    droop: float      # angle below the horizontal plane of the animal [rad]
    posterior: bool = False


@dataclass
class Specimen:
    morphotype: str
    cls: str
    pose: str
    view: str                 # "dorsal" or "lateral"
    ratio: float              # length / width in the image (the width at the width keypoints, as annotated)
    bend: float               # total bend [rad]
    bend_center: float
    bend_spread: float
    end_power: float
    flatten: float            # dorsoventral height / lateral width of the body
    head_width: float
    segment_depth: float
    plates: bool
    head: str
    claws: str
    pattern: str
    body: dict
    gut: tuple = None
    eggs: list = field(default_factory=list)   # (u, offset along the lateral axis, radius / half width)
    legs: list = field(default_factory=list)
    seed: int = 0


def sample_specimen(morphotype, pose, rng, view=None):
    m = MORPHOTYPES[morphotype]
    mean, sd, lo, hi = m["ratio"]
    lo_bend, hi_bend = POSES[pose]
    if view is None:
        view = "lateral" if rng.random() < m["lateral"] else "dorsal"
    legs = [Leg(u=u + rng.normal(0, 0.015), side=side, length=rng.uniform(*m["legs"]),
                spread=rng.normal(0.0 if posterior else -0.15, 0.3), droop=rng.uniform(0.2, 0.9), posterior=posterior)
            for side in (1, -1) for u, posterior in zip(LEG_PAIRS, (False, False, False, True))]
    gut = m["gut"]
    if isinstance(gut, list):
        gut = gut[rng.integers(len(gut))]
    eggs = []
    if rng.random() < m["eggs"]:
        eggs = [(u, rng.uniform(-0.3, 0.3), rng.uniform(0.35, 0.5)) for u in np.sort(rng.uniform(0.3, 0.8,
                                                                                               rng.integers(2, 7)))]
    body = dict(m["body"])
    body["color"] = tuple(np.clip(np.array(body["color"]) * rng.uniform(0.8, 1.2, 3), 0, 1))
    return Specimen(
        morphotype=morphotype, cls=m["cls"], pose=pose, view=view, ratio=float(np.clip(rng.normal(mean, sd), lo, hi)),
        bend=np.radians(rng.uniform(lo_bend, hi_bend)) * rng.choice([-1, 1]),
        bend_center=rng.uniform(0.35, 0.65), bend_spread=rng.uniform(0.25, 0.6),
        end_power=m["end_power"] * rng.uniform(0.85, 1.15), flatten=m["flatten"] * rng.uniform(0.9, 1.1),
        head_width=rng.uniform(0.75, 0.95) if m["head"] != "milnesium" else rng.uniform(0.95, 1.1),
        segment_depth=rng.uniform(0.01, 0.05), plates=m["plates"], head=m["head"], claws=m["claws"],
        pattern=m["pattern"], body=body, gut=gut, eggs=eggs, legs=legs, seed=int(rng.integers(1 << 31)))


# ----------------------------------------------------------------------------------------------------- body axis
def _profile(spec, u):
    u = np.asarray(u, dtype=np.float64)
    profile = np.clip(1 - (2 * u - 1) ** 2, 0, None) ** spec.end_power
    profile *= 1 - (1 - spec.head_width) * np.exp(-0.5 * (u / 0.12) ** 2)
    profile *= 1 - spec.segment_depth * np.cos(np.pi * (u - LEG_PAIRS[0]) / 0.225) ** 8
    return profile


def semi_axes(spec, u):
    """Lateral and dorsoventral semi-axes of the body cross-section along the body, scaled so that the width in the
    image at the width keypoints is L / ratio (the lateral width in the dorsal view, the height in the lateral one)."""
    profile = _profile(spec, u)
    ref = float(_profile(spec, WIDTH_POS[spec.cls]))
    image_half_width = profile / ref * (0.5 / spec.ratio)
    if spec.view == "dorsal":
        return image_half_width, image_half_width * spec.flatten
    return image_half_width / spec.flatten, image_half_width


def spine(spec, n=241):
    """Arc length parameter u, points (n, 3) of the body axis (length 1, centred, at the height of the body above
    z = 0), unit tangents, and the world directions of the animal's left side and dorsal side at each point."""
    u = np.linspace(0, 1, n)
    if spec.pose == "s":
        curvature = np.sin(2 * np.pi * u) * np.exp(-0.5 * ((u - 0.5) / 0.45) ** 2)
        heading = np.cumsum(curvature)
        heading = heading / np.abs(heading).max() * spec.bend / 2
    else:
        weight = np.exp(-0.5 * ((u - spec.bend_center) / spec.bend_spread) ** 2)
        heading = np.cumsum(weight) / weight.sum() * spec.bend
    xy = np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1) / (n - 1), axis=0)
    xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
    tangent = np.column_stack([np.cos(heading), np.sin(heading), np.zeros(n)])
    in_plane = np.column_stack([-np.sin(heading), np.cos(heading), np.zeros(n)])
    up = np.tile([0.0, 0.0, 1.0], (n, 1))
    lateral, dv = semi_axes(spec, u)
    if spec.view == "dorsal":
        left, dorsal, height = in_plane, up, dv
    else:  # lying on the right side: left side up, dorsal side in the image plane
        left, dorsal, height = up, in_plane, lateral
    points = np.column_stack([xy, height])
    return u, points, tangent, left, dorsal


def _interp(u_grid, values, u):
    return np.array([np.interp(u, u_grid, values[:, i]) for i in range(values.shape[1])])


def keypoints(spec):
    """The 7 keypoints (3D) in the order of the annotations: 5 axis points from the head, then the 2 width points on
    the body outline in the image."""
    u, points, tangent, left, dorsal = spine(spec)
    axis = [_interp(u, points, a) for a in AXIS_KPTS[spec.cls]]
    u_w = WIDTH_POS[spec.cls]
    centre = _interp(u, points, u_w)
    lateral, dv = semi_axes(spec, u_w)
    if spec.view == "dorsal":
        direction, r = _interp(u, left, u_w), float(lateral)
    else:
        direction, r = _interp(u, dorsal, u_w), float(dv)
    direction /= np.linalg.norm(direction)
    return np.array(axis + [centre + direction * r, centre - direction * r])


# ---------------------------------------------------------------------------------------------------------- meshes
def tube(centres, radii, ring=12, cap=True):
    """Vertices and quad faces of a tube through centres (n, 3) with radii (n,) (or (n, 2) semi-axes along two
    perpendicular directions), closed at both ends."""
    centres = np.asarray(centres, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if radii.ndim == 1:
        radii = np.column_stack([radii, radii])
    tangents = np.gradient(centres, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = np.cross(tangents, ref)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b = np.cross(tangents, a)
    angle = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    verts = (centres[:, None] + radii[:, 0, None, None] * np.cos(angle)[None, :, None] * a[:, None]
             + radii[:, 1, None, None] * np.sin(angle)[None, :, None] * b[:, None]).reshape(-1, 3)
    faces = [(i * ring + j, i * ring + (j + 1) % ring, (i + 1) * ring + (j + 1) % ring, (i + 1) * ring + j)
             for i in range(len(centres) - 1) for j in range(ring)]
    if cap:
        verts = np.vstack([verts, centres[0], centres[-1]])
        first, last = len(verts) - 2, len(verts) - 1
        n = len(centres)
        faces += [(first, (j + 1) % ring, j) for j in range(ring)]
        faces += [(last, (n - 1) * ring + j, (n - 1) * ring + (j + 1) % ring) for j in range(ring)]
    return verts, faces


def body_mesh(spec, n_u=160, ring=32):
    """The body: elliptic cross-sections along the axis, closed at the ends (the radius is 0 there); Echiniscus:
    steps of the dorsal plates. Also returns u of each vertex (for the pigment bands of the shader)."""
    u, points, tangent, left, dorsal = spine(spec, n_u)
    lateral, dv = semi_axes(spec, u)
    angle = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    cos, sin = np.cos(angle)[None, :, None], np.sin(angle)[None, :, None]
    dv_scale = np.where(np.sin(angle)[None, :] > 0, 1 + 0.08 * ((u[:, None] * 5.5) % 1) ** 2, 1) if spec.plates \
        else np.ones((n_u, ring))
    verts = (points[:, None] + lateral[:, None, None] * cos * left[:, None]
             + (dv[:, None] * dv_scale)[..., None] * sin * dorsal[:, None]).reshape(-1, 3)
    faces = [(i * ring + j, i * ring + (j + 1) % ring, (i + 1) * ring + (j + 1) % ring, (i + 1) * ring + j)
             for i in range(n_u - 1) for j in range(ring)]
    return verts, faces, np.repeat(u, ring)


def leg_meshes(spec, n=8):
    """Tapered legs from the ventrolateral body surface, with 2 claws (or 4 digits, Arthrotardigrada) at the tip."""
    u, points, tangent, left, dorsal = spine(spec)
    width = 1 / spec.ratio
    meshes = []
    for leg in spec.legs:
        c, t = _interp(u, points, leg.u), _interp(u, tangent, leg.u)
        lf, d = _interp(u, left, leg.u), _interp(u, dorsal, leg.u)
        lateral, dv = semi_axes(spec, leg.u)
        base = c + leg.side * lf * float(lateral) * 0.75 - d * float(dv) * 0.55
        if leg.posterior:
            direction = -t * np.cos(leg.spread * 0.5) + leg.side * lf * 0.35 - d * np.sin(leg.droop) * 0.6
        else:
            direction = leg.side * lf * np.cos(leg.spread) + t * np.sin(leg.spread) - d * np.sin(leg.droop)
        direction /= np.linalg.norm(direction)
        length = leg.length * width
        s = np.linspace(0, 1, n)[:, None]
        centres = base + direction * length * s - d * 0.15 * length * s ** 2
        radii = width * (0.13 - 0.06 * s[:, 0])
        meshes.append(tube(centres, radii, ring=10))
        tip = centres[-1]
        if spec.claws == "claws":
            for k in (-1, 1):
                claw_dir = direction + k * 0.5 * t - 0.4 * d
                claw_dir /= np.linalg.norm(claw_dir)
                cs = np.linspace(0, 1, 5)[:, None]
                meshes.append(tube(tip + claw_dir * 0.12 * width * cs - d * 0.04 * width * cs ** 2,
                                   width * (0.025 - 0.02 * cs[:, 0]), ring=6))
        else:
            for k in np.linspace(-0.6, 0.6, 4):
                digit = direction + k * t
                digit /= np.linalg.norm(digit)
                ds = np.linspace(0, 1, 4)[:, None]
                meshes.append(tube(tip + digit * 0.18 * width * ds, width * (0.02 - 0.012 * ds[:, 0]), ring=6))
    return meshes


def head_meshes(spec):
    """Head appendages: Echiniscus cirri A (long, lateral) and short internal cirri; Arthrotardigrada median and
    lateral cirri; Milnesium peribuccal papillae."""
    u, points, tangent, left, dorsal = spine(spec)
    width = 1 / spec.ratio
    meshes = []
    head_u = 0.05
    c, t = _interp(u, points, head_u), _interp(u, tangent, head_u)
    lf, d = _interp(u, left, head_u), _interp(u, dorsal, head_u)
    lateral, dv = semi_axes(spec, head_u)
    s = np.linspace(0, 1, 10)[:, None]
    if spec.head in ("cirri", "arthro"):
        length = 0.35 if spec.head == "cirri" else 0.2
        for side in (1, -1):
            base = c + side * lf * float(lateral)
            direction = side * lf * 0.8 - t * 0.6
            centres = base + direction * length * s + t * 0.1 * length * s ** 2
            meshes.append(tube(centres, width * (0.022 - 0.016 * s[:, 0]), ring=6))
            base = c + side * lf * float(lateral) * 0.5 - t * 0.03
            meshes.append(tube(base + (side * lf * 0.4 - t) * 0.12 * s, width * (0.02 - 0.012 * s[:, 0]), ring=6))
        if spec.head == "arthro":
            meshes.append(tube(c + d * float(dv) * 0.5 + (-t * 0.7 + d * 0.3) * 0.1 * s,
                               width * (0.018 - 0.01 * s[:, 0]), ring=6))
    elif spec.head == "milnesium":
        tip = _interp(u, points, 0.0)
        for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            offset = (np.cos(angle) * lf + np.sin(angle) * d) * width * 0.18
            meshes.append(tube(tip + offset + (-t) * 0.06 * width * s, width * (0.035 - 0.02 * s[:, 0]), ring=6))
    return meshes


def gut_mesh(spec):
    """The gut (midgut with its content) inside the body, seen through translucent bodies."""
    if spec.gut is None:
        return None
    u, points, tangent, left, dorsal = spine(spec, 80)
    keep = (u > 0.25) & (u < 0.85)
    lateral, dv = semi_axes(spec, u[keep])
    shape = np.sin(np.pi * (u[keep] - 0.25) / 0.6) ** 0.5
    return tube(points[keep], np.column_stack([lateral * 0.55 * shape, dv * 0.5 * shape]), ring=16)


def egg_meshes(spec):
    u, points, tangent, left, dorsal = spine(spec)
    meshes = []
    for egg_u, offset, size in spec.eggs:
        lateral, dv = semi_axes(spec, egg_u)
        c = _interp(u, points, egg_u) + _interp(u, left, egg_u) * offset * float(lateral)
        r = size * float(min(lateral, dv))
        line = np.linspace(-1, 1, 9)
        centres = c + _interp(u, tangent, egg_u) * r * line[:, None]
        meshes.append(tube(centres, r * np.sqrt(np.clip(1 - line ** 2, 0.02, None)), ring=12))
    return meshes
