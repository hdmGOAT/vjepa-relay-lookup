"""Split the IntPhys silencing results (intphys_eval.py) by occlusion length, and test the render-noise confound.

Needs out/intphys/occl_O1.json (intphys_occl.py) and out/intphys/<model>_O1.json.
1. hidden_run: for occluded scenes, frames the object is hidden before the clips diverge, from the per-frame
   difference between the two possible clips (one shows the object, one not; > 30 summed RGB levels = object pixel).
   Garrido windows span 32 raw frames (16 at skip 2), context <= 20, so runs > 30 cannot sit in one window with
   the last visible frame.
2. Render noise: IntPhys clips are not pixel-identical after they branch (~40% of pixels differ by up to ~16 levels,
   with no object difference). Interaction (impossible - possible, summed over the quadruplet) in windows where the
   four clips differ by noise only shows whether that noise biases the score.

    .venv/bin/python scripts/probe/intphys_split.py
"""
import json
import pathlib

import numpy as np
from PIL import Image

DATA = pathlib.Path.home() / "data" / "intphys" / "dev_x" / "dev" / "O1"
OUT = pathlib.Path("out/intphys")
MODELS = ("vjepa2_vit_large", "vjepa2_1_vit_large_384")


def frames(s, c, step=1):
    return np.stack([np.asarray(Image.open(f).convert("RGB")).astype(np.int16)
                     for f in sorted((DATA / s / str(c) / "scene").glob("*.png"))[::step]])


def inter(cl, cond):  # per-window interaction x1e3, min over C
    return 1e3 * sum((-1 if c["possible"] else 1) * np.array(c["S"][cond]).min(0) for c in cl.values())


def main():
    occ = json.loads((OUT / "occl_O1.json").read_text())
    quiet = {}
    for k, v in occ.items():
        s = k[3:]
        poss = {i: json.loads((DATA / s / str(i) / "status.json").read_text())["header"]["is_possible"] for i in (1, 2, 3, 4)}
        if v["kind"] == "occluded":
            P = [i for i in poss if poss[i]]
            n = (np.abs(frames(s, P[0]) - frames(s, P[1])).sum(-1) > 30).reshape(100, -1).sum(1)
            e = v["f0"] - 1
            while e >= 0 and n[e] < 20:
                e -= 1
            v["hidden_run"] = int(v["f0"] - 1 - e)
        X = {i: frames(s, i, 2) for i in (1, 2, 3, 4)}
        big = np.zeros(50, bool)
        for a in (1, 2, 3, 4):
            for b in (1, 2, 3, 4):
                if a < b:
                    big |= (np.abs(X[a] - X[b]).sum(-1) > 30).reshape(50, -1).any(1)
        quiet[s] = [w // 2 for w in range(0, 50 - 16 + 1, 2) if not big[w:w + 16].any()]  # window index, stride 2
    (OUT / "occl_O1.json").write_text(json.dumps(occ, indent=1))
    groups = {"occluded, hidden <= 30": lambda v: v["kind"] == "occluded" and v["hidden_run"] <= 30,
              "occluded, hidden > 30": lambda v: v["kind"] == "occluded" and v["hidden_run"] > 30,
              "visible": lambda v: v["kind"] == "visible"}
    for m in MODELS:
        clips = json.loads((OUT / f"{m}_O1.json").read_text())
        by = {}
        for c in clips:
            by.setdefault(c["scene"], {})[c["clip"]] = c
        print(f"\n## {m}")
        for g, f in groups.items():
            ss = [k[3:] for k, v in occ.items() if f(v)]
            base = None
            for cond in clips[0]["S"]:
                x = np.array([inter(by[s], cond).mean() for s in ss])
                base = base if base is not None else x.mean()
                print(f"  {g:24s} n={len(ss):2d} {cond:13s} correct {np.mean(x > 0):4.0%}  Δ {x.mean():+.2f} ± "
                      f"{x.std() / np.sqrt(len(x)):.2f} [{100 * x.mean() / base:4.0f}%]")
        nz = np.array([inter(by[s], "none")[quiet[s]].mean() for s in quiet if quiet[s]])
        print(f"  noise-only windows ({len(nz)} scenes): interaction {nz.mean():+.2f} ± {nz.std() / np.sqrt(len(nz)):.2f}")


if __name__ == "__main__":
    main()
