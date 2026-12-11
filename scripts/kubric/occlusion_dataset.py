"""PyTorch loader for the occlusion dataset built by dataset.py.

    import sys; sys.path.insert(0, "scripts/kubric")
    from occlusion_dataset import OcclusionDataset, token_labels

    ds = OcclusionDataset("out/occlusion_v1", durations=[8, 24], res=256)
    s = ds[0]
    s["video"]["reappear"]      # float (C, T, H, W), ImageNet-normalised: what the V-JEPA encoder takes
    s["labels"]["x"]            # (T,) world x of the object's trajectory (m), defined in every frame
    s["labels"]["centre_px"]    # (T, 2) projected (col, row) of the trajectory at `res`
    s["labels"]["present"]      # {variant: (T,) bool} object exists in the scene (on stage) this frame
    s["labels"]["visible_px"]   # {variant: (T,) int} object pixels visible to the camera
    s["labels"]["hidden"]       # (T,) bool, fully behind the occluder (reappear trajectory)
    s["meta"]                   # scene parameters (speed, direction, occ_width, duration, switch_frame, ...)

    tl = token_labels(s, patch=16, tubelet=2)   # per V-JEPA token: which patch holds the object, etc.

Only scenes marked DONE (rendered and leak-checked) are listed. A batch of samples collates with the
default torch collate (all clips in a dataset share T and res).
"""
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from . import geometry
except ImportError:  # imported with scripts/kubric on sys.path
    import geometry

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VARIANTS = ("reappear", "vanish", "empty")


class OcclusionDataset(torch.utils.data.Dataset):
    def __init__(self, root, variants=VARIANTS, durations=None, res=None, normalize=True, frames=None):
        """
        root       : dataset root (holds index.jsonl and scenes/)
        variants   : which variants to load per scene
        durations  : keep only scenes with these hiding times (frames); None = all
        res        : output side length; None = the rendered resolution. Bilinear resize, labels follow.
        normalize  : ImageNet mean/std (V-JEPA's eval transform); False returns floats in [0, 1]
        frames     : optional slice or index list of 1-based-frame positions to keep, e.g. slice(0, 64, 2)
        """
        self.root = pathlib.Path(root).expanduser()
        self.variants, self.res, self.normalize, self.frames = tuple(variants), res, normalize, frames
        idx = self.root / "index.jsonl"
        if not idx.exists():
            raise FileNotFoundError(f"{idx} missing; run `python scripts/kubric/dataset.py status --root {root}`")
        rows = [json.loads(l) for l in idx.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if (self.root / r["dir"] / "DONE").exists()]
        if durations is not None:
            rows = [r for r in rows if r["duration"] in set(durations)]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def _sel(self, a):
        return a if self.frames is None else a[self.frames]

    def _video(self, d):
        files = sorted(d.glob("rgba_*.png"))
        x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])  # T H W C uint8
        x = torch.from_numpy(self._sel(x)).permute(3, 0, 1, 2).float() / 255.0  # C T H W
        if self.res and self.res != x.shape[-1]:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=True)
        if self.normalize:
            x = (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
        return x

    def __getitem__(self, i):
        r = self.rows[i]
        d = self.root / r["dir"]
        metas = {v: json.loads((d / v / "meta.json").read_text()) for v in self.variants}
        m = json.loads((d / "reappear" / "meta.json").read_text())
        p, n, s = m["params"], m["n_frames"], m["switch_frame"]
        res = self.res or m["res"]
        f = np.arange(1, n + 1)
        centre, radius = geometry.object_pixels(p, n, res)
        h0, h1 = m["hidden_frames"]
        present = {}
        for v, mv in metas.items():
            present[v] = np.where(f <= s, mv["goes_in"], mv["comes_out"])
        labels = dict(
            frame=f, x=np.asarray(m["x"]), centre_px=centre, radius_px=radius,
            hidden=(f >= h0) & (f <= h1),
            after_switch=f > s,
            present={v: present[v] for v in self.variants},
            visible_px={v: np.asarray(metas[v]["visible_px"]) for v in self.variants},
        )
        labels = _map(labels, lambda a: torch.as_tensor(self._sel(a)))
        meta = dict(id=r["id"], dir=str(d), seed=m["seed"], duration=r["duration"], hidden=[h0, h1],
                    switch_frame=s, n_frames=n, res=res, speed=p["speed"], direction=p["direction"],
                    occ_width=p["occ_width"], t_offset=p["t_offset"], velocity=p["direction"] * p["speed"])
        video = {v: self._video(d / v) for v in self.variants}
        return dict(video=video, labels=labels, meta=meta)


def _map(d, fn):
    return {k: _map(v, fn) if isinstance(v, dict) else fn(v) for k, v in d.items()}


def token_labels(sample, patch=16, tubelet=2):
    """Labels on V-JEPA's token grid (T/tubelet, H/patch, W/patch) for one sample.

    Returns
      obj_patch   : (Tt, 2) long, (row, col) of the patch holding the trajectory's centre
                    (last frame of each tubelet), defined even while hidden
      obj_mask    : (Tt, Hp, Wp) bool, patches the object's disc overlaps (trajectory, ignores occlusion)
      hidden      : (Tt,) bool, object fully hidden in both frames of the tubelet
      present     : {variant: (Tt,) bool}, object on stage in the tubelet's last frame
    """
    lab, res = sample["labels"], sample["meta"]["res"]
    T = lab["x"].shape[0]
    Tt, G = T // tubelet, res // patch
    last = torch.arange(tubelet - 1, Tt * tubelet, tubelet)
    c, rad = lab["centre_px"][last], lab["radius_px"][last]
    obj_patch = torch.stack([(c[:, 1] // patch), (c[:, 0] // patch)], -1).long().clamp(0, G - 1)
    centres = (torch.arange(G) + 0.5) * patch
    # disc / square-patch overlap test: distance from centre to the patch rectangle <= radius
    dx = (c[:, 0, None] - centres[None]).abs().sub(patch / 2).clamp(min=0)  # Tt x G (cols)
    dy = (c[:, 1, None] - centres[None]).abs().sub(patch / 2).clamp(min=0)  # Tt x G (rows)
    obj_mask = (dy[:, :, None] ** 2 + dx[:, None, :] ** 2) <= rad[:, None, None] ** 2
    hidden = lab["hidden"][: Tt * tubelet].view(Tt, tubelet).all(1)
    present = {v: a[last].bool() for v, a in lab["present"].items()}
    return dict(obj_patch=obj_patch, obj_mask=obj_mask, hidden=hidden, present=present)
