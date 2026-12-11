"""Classify IntPhys dev scenes as occluded or visible violations, from the segmentation masks.

Per scene: take a possible and an impossible clip that share the first frame. f0 = first frame where their masks differ.
f0 = first frame where their RGB frames differ; R = the region that differs over f0..f0+3, dilated 6 px. Mask ids are
reassigned every frame, so objects are found by geometry: at f0 - 1 (identical in both clips), is there a mask segment
with >= 50% of its area inside R and 50-15000 px (not an edge sliver, not floor / sky / wall)?
    yes -> the object was in view when the clips diverged: a visible violation
    no  -> it was hidden: an occluded violation (the difference first shows at the reveal)

    .venv/bin/python scripts/probe/intphys_occl.py --blocks O1 > out/intphys/occl_O1.json
"""
import argparse
import json
import pathlib

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

DATA = pathlib.Path.home() / "data" / "intphys" / "dev_x" / "dev"


def masks(d):
    return np.stack([np.asarray(Image.open(f)) for f in sorted((d / "masks").glob("*.png"))])


def first_frame(d):
    return np.asarray(Image.open(sorted((d / "scene").glob("*.png"))[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="O1")
    ap.add_argument("--thr", type=int, default=20, help="min pixels (288 x 288 masks) to count as visible")
    a = ap.parse_args()
    out = {}
    for blk in a.blocks.split(","):
        for s in sorted(p.name for p in (DATA / blk).iterdir()):
            sd = DATA / blk / s
            poss = {i: json.loads((sd / str(i) / "status.json").read_text())["header"]["is_possible"] for i in (1, 2, 3, 4)}
            F = {i: first_frame(sd / str(i)) for i in (1, 2, 3, 4)}
            pair = next((p, q) for p in poss if poss[p] for q in poss if not poss[q] and (F[p] == F[q]).all())
            M = {i: masks(sd / str(i)) for i in pair}
            P, Q = M[pair[0]], M[pair[1]]
            # mask ids are reassigned every frame: compare partitions through the RGB frames instead
            X = {i: np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted((sd / str(i) / "scene").glob("*.png"))])
                 for i in pair}
            dpx = (np.abs(X[pair[0]].astype(int) - X[pair[1]].astype(int)).sum(-1) > 30)  # (T, H, W)
            f0 = int(np.argmax(dpx.reshape(len(dpx), -1).any(1)))
            R = dpx[f0:f0 + 4].any(0)
            R = binary_dilation(R, iterations=6)
            segs = []
            for lab in np.unique(P[f0 - 1]):
                seg = P[f0 - 1] == lab
                segs.append((float((seg & R).sum() / seg.sum()), int(seg.sum())))
            inside = max(segs)  # the segment with most of its area inside the region that later differs
            kind = "visible" if inside[0] >= 0.5 and 50 <= inside[1] < 15000 else "occluded"  # < 50 px: an edge sliver (checked by eye: O1/06, O1/18)
            out[f"{blk}/{s}"] = dict(kind=kind, f0=f0, pair=list(pair), frac_inside=inside[0], seg_area=inside[1],
                                     diff_area=int(R.sum()))
            print(f"{blk}/{s}: {kind:8s} f0 {f0:3d}  best segment at f0-1: {inside[0]:.2f} inside, {inside[1]:5d} px;"
                  f" differing region {int(R.sum())} px", flush=True)
    pathlib.Path(f"out/intphys/occl_{a.blocks.replace(',', '')}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
