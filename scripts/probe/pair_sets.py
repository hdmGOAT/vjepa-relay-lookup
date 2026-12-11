"""Vanish-vs-empty pairs from the other controlled sets, in the form circuit_sym.scenes() yields, for the
generalisation checks (circuit_sym.py --set ...).

    two_wall   A vs empty, B vs empty: the ball rolls to rest behind wall A (or B); walls at x = cA, cB.
               "wall" = the wall that hides the ball, "wall_other" = the other wall (an occluder the ball never
               went behind)
    reveal     gone1 vs none: the ball goes behind the wall and is gone at the reveal (the wall falls). Only
               tubelets while the wall is still fully up (meta wall_z) are used
    f_<name>   a factor set out/factor_<name> (occlusion_scene.py factor options): vanish vs empty, occluder at
               params occ_x with height occ_h
    multi      n2_v1 vs n1: ball 1 goes behind the wall and never comes out, while ball 0 (present in both) is
               visible; after ball 1 is hidden the two are pixel-identical. A distractor object

As in circuit_sym.scenes(): om = tubelets x patches where the pair's pixels differ (the object), last_vis = last
tubelet with any difference, hidden tubelets = t > last_vis + 1 (strict: any difference counts), path = patches where the pair differs by
> 20 grey levels in any tubelet, dilated by 2 patches.
Occluder tokens are projected from the scene geometry (geometry.project), front face of the wall box, and should
be checked against the frames (--check in circuit_sym.py draws them).
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "kubric")]
import geometry  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WALL_Z, WALL_HALF_H = 0.75, 0.75
SETS = {"two_wall": "out/two_wall_v1", "reveal": "out/reveal_v1", "multi": "out/multi_v1"}


def set_root(name):
    return SETS[name] if name in SETS else f"out/factor_{name[2:]}"


def video(d, res):
    files = sorted(pathlib.Path(d).glob("rgba_*.png"))
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    x = torch.from_numpy(x).permute(3, 0, 1, 2).float() / 255.0
    if res != x.shape[-1]:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor(MEAN).view(3, 1, 1, 1)) / torch.tensor(STD).view(3, 1, 1, 1)


def wall_tokens(cx, width, res, G, z0=0.0, z1=2 * WALL_HALF_H):
    """(G, G) bool: patches whose centre falls inside the projected front face of a wall box."""
    patch = res / G
    y = -geometry.OCC_HALF_DEPTH
    pts = np.array([[cx - width / 2, y, z0], [cx + width / 2, y, z0], [cx - width / 2, y, z1], [cx + width / 2, y, z1]])
    px = geometry.project(pts, res)
    cen = (np.arange(G) + 0.5) * patch
    cm = (cen >= px[:, 0].min()) & (cen <= px[:, 0].max())
    rm = (cen >= px[:, 1].min()) & (cen <= px[:, 1].max())
    return torch.from_numpy(rm[:, None] & cm[None, :])


def pairs(name, root):
    """(scene id, scene dir, variant with the object, empty variant, wall key) per pair."""
    out = []
    for i, d in enumerate(sorted((pathlib.Path(root) / "scenes").iterdir())):
        if not (d / "DONE").exists():
            continue
        if name == "two_wall":
            out += [(f"{i}A", d, "A", "empty", "A"), (f"{i}B", d, "B", "empty", "B")]
        elif name == "reveal":
            out.append((str(i), d, "gone1", "none", None))
        elif name == "multi":
            out.append((str(i), d, "n2_v1", "n1", None))
        elif name.startswith("f_"):
            out.append((str(i), d, "vanish", "empty", None))
    return out


def walls(name, meta, res, G):
    """{'wall': (G, G), optionally 'wall_other': (G, G)} for the pair's variant meta."""
    p = meta["params"]
    if name == "two_wall":
        A, B = wall_tokens(p["cA"], p["occ_width"], res, G), wall_tokens(p["cB"], p["occ_width"], res, G)
        return {"wall": A, "wall_other": B} if meta["variant"] == "A" else {"wall": B, "wall_other": A}
    return {"wall": wall_tokens(p.get("occ_x", 0.0), p["occ_width"], res, G, z1=p.get("occ_h", 2 * WALL_HALF_H))}


def wall_up(name, meta, n):
    """(n,) bool per frame: the wall is at its resting pose (reveal set; always True elsewhere)."""
    if name != "reveal":
        return np.ones(n, bool)
    z = np.array([w[0][2] for w in meta["wall_z"]])
    q = np.array([w[1] for w in meta["wall_z"]])
    return (np.abs(z - WALL_Z) < 1e-6) & (np.abs(q - np.array([1.0, 0, 0, 0])).max(1) < 1e-6)


def scenes(name, res, n_t, order=None, device="cuda"):
    """Yield (sid, x {"vanish", "empty"}, om (Tt, G, G), path (G, G), wall2 (G, G), ts, last_vis, G, extra)
    with extra = {"wall_other": (G, G)} for two_wall."""
    root = pathlib.Path(__file__).resolve().parents[2] / set_root(name)
    P = pairs(name, root)
    for j in (order if order is not None else range(len(P))):
        sid, d, a, b, _ = P[j]
        meta = json.loads((d / a / "meta.json").read_text())
        x = {"vanish": video(d / a, res)[None].to(device), "empty": video(d / b, res)[None].to(device)}
        T = x["vanish"].shape[2]
        G = res // 16
        Tt = T // 2
        dpx = (x["vanish"][0] - x["empty"][0]).abs().amax(0)
        om = (dpx[:2 * Tt].reshape(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        last_vis = max([t for t in range(Tt) if om[t].any()] or [-1])
        up = wall_up(name, meta, T).reshape(Tt, 2).all(1)
        hid = [t for t in range(Tt) if t > last_vis + 1 and up[t]]
        if len(hid) < n_t or last_vis < 0:
            continue
        ts = [hid[int(round(i))] for i in np.linspace(0, len(hid) - 1, n_t)]
        # path from the object's real pixels: the variants are rendered separately, so while the ball is visible
        # sub-20-grey-level render differences spread over 20-50 patches; after it is hidden they are exactly 0
        raw = (x["vanish"][0] - x["empty"][0]).abs() * torch.tensor(STD, device=dpx.device).view(3, 1, 1, 1) * 255
        obj = (raw.amax(0)[:2 * Tt].reshape(Tt, 2, G, 16, G, 16) > 20).any(1).any(2).any(3).cpu()
        path = F.max_pool2d(obj.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        W = walls(name, meta, res, G)
        yield sid, x, om, path, W["wall"], ts, last_vis, G, {k: v for k, v in W.items() if k != "wall"}
