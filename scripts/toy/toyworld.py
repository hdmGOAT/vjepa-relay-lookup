"""Toy occlusion world: procedural 2D clips for training small video JEPAs and probing them.

A scene is a flat background (with a few static blobs), one vertical wall and 0-2 balls moving horizontally
at constant speed; balls are drawn behind the wall. Training scenes are physically plausible: a ball that goes
behind the wall either comes out the other side or stops behind it (and stays hidden). Probe pairs follow the
matched design of the Kubric sets: `vanish` (a ball rolls behind the wall, never comes out) and `empty` (the
same scene without the ball). After the ball is fully hidden the two clips are pixel-identical, so any
difference in a past-only encoder at those frames is memory.

    from toyworld import sample_scene, render, probe_pair, TrainClips
    x = render(sample_scene(np.random.default_rng(0)))      # (T, H, W, 3) uint8
"""
import numpy as np
import torch

RES, T, PATCH, TUBELET = 64, 16, 8, 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _hue(rng, s=(0.5, 0.9), v=(0.5, 0.95)):
    h, s_, v_ = rng.random(), rng.uniform(*s), rng.uniform(*v)
    i, f = int(h * 6) % 6, h * 6 - int(h * 6)
    p, q, t = v_ * (1 - s_), v_ * (1 - f * s_), v_ * (1 - (1 - f) * s_)
    return np.array([(v_, t, p), (q, v_, p), (p, v_, t), (p, q, v_), (t, p, v_), (v_, p, q)][i], np.float32)


def sample_scene(rng, n_balls=None, fate=None, res=RES, n_frames=T):
    """fate per ball: 'through' (comes out) or 'stop' (stops behind the wall); None = random (70 / 30)."""
    wall_w = rng.uniform(0.18, 0.30) * res
    wall_x = rng.uniform(0.35, 0.65) * res
    wall = dict(x0=wall_x - wall_w / 2, x1=wall_x + wall_w / 2, y0=rng.uniform(0.0, 0.15) * res,
                y1=rng.uniform(0.75, 1.0) * res, color=_hue(rng, v=(0.3, 0.8)))
    n_balls = int(rng.choice(3, p=[0.15, 0.55, 0.30])) if n_balls is None else n_balls
    balls = []
    for _ in range(n_balls):
        r = rng.uniform(0.05, 0.085) * res
        d = rng.choice([-1, 1])
        speed = rng.uniform(0.035, 0.06) * res  # px per frame
        # start so the ball enters the wall around frame 3-7
        t_in = rng.uniform(3, 7)
        edge = wall["x0"] if d > 0 else wall["x1"]
        x0 = edge - d * (r + speed * t_in)
        y = rng.uniform(wall["y0"] + r + 2, wall["y1"] - r - 2)
        f = fate or ("through" if rng.random() < 0.7 else "stop")
        stop_x = None
        if f == "stop":  # stops fully hidden behind the wall
            lo, hi = wall["x0"] + r + 1, wall["x1"] - r - 1
            stop_x = rng.uniform(lo, hi) if hi > lo else (lo + hi) / 2
        balls.append(dict(x0=x0, y=y, r=r, v=d * speed, stop_x=stop_x, color=_hue(rng)))
    bg = _hue(rng, s=(0.1, 0.5), v=(0.4, 0.9))
    blobs = [dict(x=rng.uniform(0, res), y=rng.uniform(0, res), r=rng.uniform(0.04, 0.12) * res,
                  color=_hue(rng, s=(0.1, 0.6))) for _ in range(int(rng.integers(0, 4)))]
    return dict(res=res, n_frames=n_frames, wall=wall, balls=balls, bg=bg, blobs=blobs)


def ball_x(b, t):
    x = b["x0"] + b["v"] * t
    if b["stop_x"] is not None:
        x = min(x, b["stop_x"]) if b["v"] > 0 else max(x, b["stop_x"])
    return x


def render(sc, drop=None):
    """(T, H, W, 3) uint8. drop: {ball index: first frame from which that ball is not drawn}."""
    res, n = sc["res"], sc["n_frames"]
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) + 0.5
    base = np.broadcast_to(sc["bg"], (res, res, 3)).copy()
    for b in sc["blobs"]:
        a = np.clip(b["r"] - np.hypot(xx - b["x"], yy - b["y"]) + 0.5, 0, 1)[..., None]
        base = base * (1 - a) + b["color"] * a
    w = sc["wall"]
    wa = (np.clip(np.minimum(xx - w["x0"], w["x1"] - xx) + 0.5, 0, 1)
          * np.clip(np.minimum(yy - w["y0"], w["y1"] - yy) + 0.5, 0, 1))[..., None]
    out = np.empty((n, res, res, 3), np.float32)
    for t in range(n):
        f = base.copy()
        for i, b in enumerate(sc["balls"]):
            if drop and i in drop and t >= drop[i]:
                continue
            a = np.clip(b["r"] - np.hypot(xx - ball_x(b, t), yy - b["y"]) + 0.5, 0, 1)[..., None]
            f = f * (1 - a) + b["color"] * a
        out[t] = f * (1 - wa) + w["color"] * wa
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def hidden_from(sc, i):
    """First frame at which ball i is fully behind the wall (None if never)."""
    b, w = sc["balls"][i], sc["wall"]
    for t in range(sc["n_frames"]):
        x = ball_x(b, t)
        if w["x0"] <= x - b["r"] - 0.5 and x + b["r"] + 0.5 <= w["x1"] and w["y0"] <= b["y"] - b["r"] and b["y"] + b["r"] <= w["y1"]:
            return t
    return None


def probe_pair(rng, res=RES, n_frames=T, max_tries=50):
    """Matched vanish / empty pair. vanish: one ball rolls behind the wall and is removed once fully hidden
    (so it never comes out); empty: the same scene without the ball. Returns (vanish, empty, meta)."""
    for _ in range(max_tries):
        sc = sample_scene(rng, n_balls=1, fate="through", res=res, n_frames=n_frames)
        th = hidden_from(sc, 0)
        if th is None or th > n_frames - 6:
            continue
        vanish = render(sc, drop={0: th})
        empty = render(dict(sc, balls=[]))
        same = (vanish == empty).reshape(n_frames, -1).all(1)
        if not same[th:].all():
            continue
        w = sc["wall"]
        G = res // PATCH
        cols = np.arange(G) * PATCH + PATCH / 2
        meta = dict(scene=sc, t_hidden=th, tub_hidden=th // TUBELET + (1 if th % TUBELET else 0),
                    wall_cols=[int(c) for c in np.where((cols >= w["x0"]) & (cols <= w["x1"]))[0]],
                    differs=[bool(not s) for s in same])
        return vanish, empty, meta
    raise RuntimeError("no valid probe pair")


def to_tensor(x):
    """(T, H, W, 3) uint8 -> (3, T, H, W) float, ImageNet-normalised."""
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(3, 0, 1, 2).contiguous()


class TrainClips(torch.utils.data.IterableDataset):
    """Endless random training clips, (3, T, H, W). Each worker gets its own seed stream."""

    def __init__(self, seed=0, res=RES, n_frames=T):
        self.seed, self.res, self.n = seed, res, n_frames

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        while True:
            yield to_tensor(render(sample_scene(rng, res=self.res, n_frames=self.n)))
