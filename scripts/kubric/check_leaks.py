"""Verify a rendered scene's variants are matched where they should be.

  - reappear == vanish up to the switch      (same beginning)
  - vanish == empty after the switch         (same ending: the key control)
  - hidden frames identical across all three (no shadow / reflection leak)
  --against DIR     -> every frame of every variant identical to another render of the same scene
                       (e.g. shared-frame render vs --independent render)

usage: python scripts/kubric/check_leaks.py out/occlusion_sample [--tol 0] [--against out/other]
"""
import argparse
import json
import pathlib

import numpy as np
from PIL import Image

VARIANTS = ("reappear", "vanish", "empty")


def load(d):
    fs = sorted(d.glob("rgba_*.png"))
    return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.int16) for f in fs])


def report(name, d, tol):
    ok = d <= tol
    print(f"{'PASS' if ok else 'FAIL'}  max pixel diff {d:3d}  {name}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tol", type=int, default=0, help="max allowed per-pixel diff (0-255)")
    ap.add_argument("--against", default=None)
    a = ap.parse_args()
    root = pathlib.Path(a.scene)
    vids = {v: load(root / v) for v in VARIANTS if (root / v / "meta.json").exists()}
    m = json.loads((root / "reappear" / "meta.json").read_text())
    n, s, h = m["n_frames"], m["switch_frame"], m["hidden_frames"]
    print(f"frames={n} switch={s} hidden={h[0]}-{h[1]} ({h[1] - h[0] + 1} frames)" if h else "no hidden frames!")
    ok = bool(h)

    def maxdiff(names, frames):
        names = [x for x in names if x in vids]
        idx = np.asarray(frames) - 1
        return max(int(np.abs(vids[x][idx] - vids[names[0]][idx]).max()) for x in names[1:])

    pre, post = list(range(1, s + 1)), list(range(s + 1, n + 1))
    ok &= report("reappear == vanish up to the switch", maxdiff(["reappear", "vanish"], pre), a.tol)
    ok &= report("vanish == empty after the switch", maxdiff(["vanish", "empty"], post), a.tol)
    if h:
        ok &= report("all three identical while hidden", maxdiff(list(vids), list(range(h[0], h[1] + 1))), a.tol)

    if a.against:
        other = pathlib.Path(a.against)
        for v, x in vids.items():
            y = load(other / v)
            ok &= report(f"{v}: identical to {other}", int(np.abs(x - y).max()), a.tol)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
