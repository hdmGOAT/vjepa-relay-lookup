"""Closed-form scene geometry (no kubric import, so it is testable on the host).

The object moves along y = Y_OBJ at x_f = direction * speed * (f - mid); the occluder's front face
is at y = -OCC_HALF_DEPTH. Seen from the camera, the occluder's half-width w/2 projects to
K * w/2 at the object's depth, so the object (radius r) is
    fully hidden   iff |x| + r <= K * w/2
    fully visible  iff |x| - r >= K * w/2   and   |x| + r <= X_VIEW   (inside the frame)
"""
import numpy as np

Y_OBJ = 1.0
CAM = (0.0, -5.5, 1.8)
LOOK_AT = (0.0, 1.0, 0.5)
FOCAL, SENSOR = 35.0, 36.0
OCC_HALF_DEPTH = 0.05
K = (Y_OBJ - CAM[1]) / (-OCC_HALF_DEPTH - CAM[1])  # projection ratio occluder -> object depth


def _x_view(r):
    """Half-width of the view at the object's depth along the camera axis."""
    axis = np.subtract(LOOK_AT, CAM)
    axis = axis / np.linalg.norm(axis)
    depth = np.dot(np.subtract((0.0, Y_OBJ, r), CAM), axis)
    return depth * (SENSOR / 2) / FOCAL


def mid_frame(n_frames, t_offset):
    return (n_frames + 1) / 2 + t_offset  # half-integer for even n: frames sit symmetric about it


def xs(p, n_frames):
    f = np.arange(1, n_frames + 1)
    return p["direction"] * p["speed"] * (f - mid_frame(n_frames, p["t_offset"]))


def width_for_duration(duration, speed, r):
    """Occluder width that hides the object for exactly `duration` frames (even, mid half-integer).
    The hidden edge sits halfway between two frames, a margin of speed/2 either way."""
    return 2 * (speed * duration / 2 + r) / K


def predict(p, n_frames, margin=0.02):
    """Per-frame hidden / fully-visible masks and summary counts."""
    x = np.abs(xs(p, n_frames))
    r, half = p["radius"], K * p["occ_width"] / 2
    hidden = x + r <= half
    visible = (x - r >= half + margin) & (x + r <= _x_view(r) - margin)
    idx = np.flatnonzero(hidden)
    if len(idx) == 0:
        return dict(hidden=None, n_hidden=0, visible_before=0, visible_after=0)
    lo, hi = idx[0], idx[-1]
    return dict(hidden=[int(lo) + 1, int(hi) + 1], n_hidden=int(hi - lo + 1),
                visible_before=int(visible[:lo].sum()), visible_after=int(visible[hi + 1:].sum()))


def sample_for_duration(rng, duration, n_frames, min_visible, max_offset, r=0.3,
                        speed_range=(0.08, 0.16), tries=10000):
    """Draw speed / offset / direction for an exact hiding time; reject until both sides are visible
    for at least `min_visible` frames. Width follows from speed and duration."""
    assert duration % 2 == 0, "with an even frame count the hiding time is always even"
    for _ in range(tries):
        p = dict(speed=float(rng.uniform(*speed_range)), direction=int(rng.choice([-1, 1])),
                 t_offset=int(rng.integers(-max_offset, max_offset + 1)), radius=r)
        p["occ_width"] = float(width_for_duration(duration, p["speed"], r))
        g = predict(p, n_frames)
        if g["n_hidden"] == duration and min(g["visible_before"], g["visible_after"]) >= min_visible + 1:
            return p, g
    raise RuntimeError(f"no valid parameters for duration={duration}; lower min_visible or speeds")


def project(points, res):
    """World points (..., 3) -> pixel coords (..., 2) as (col, row), origin top-left, for a square image."""
    c, f = np.asarray(CAM), np.subtract(LOOK_AT, CAM)
    f = f / np.linalg.norm(f)
    right = np.cross(f, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    d = np.asarray(points, dtype=float) - c
    xc, yc, zc = d @ right, d @ up, d @ f
    s = FOCAL / SENSOR * res
    return np.stack([res / 2 + s * xc / zc, res / 2 - s * yc / zc], axis=-1)


def object_pixels(p, n_frames, res):
    """Per-frame projected centre (col, row) and apparent radius in px of the object on its trajectory."""
    x = xs(p, n_frames)
    pts = np.stack([x, np.full_like(x, Y_OBJ), np.full_like(x, p["radius"])], axis=-1)
    centre = project(pts, res)
    edge = project(pts + np.array([p["radius"], 0, 0]), res)
    return centre, np.linalg.norm(edge - centre, axis=-1)
