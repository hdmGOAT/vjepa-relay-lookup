"""appear1, the fourth video of an IntPhys-style quadruplet in the reveal set: no ball is ever seen, then the wall
falls and ball 0 is there (impossible: it appears from nowhere).

Balls are camera-only and renders deterministic, so the clip a render would give is exactly none's frames before
the switch and stop1's from the switch on (stop1 == gone1 before the switch, gone1 == none after it, both checked
pixel-exact by the leak check). Built by copying frames, then checked: appear1 == none before the switch,
appear1 == stop1 after.

    python scripts/kubric/make_appear.py out/reveal_v1
Quadruplet: possible {stop1, none}, impossible {gone1, appear1}; history (ball seen before) x content (ball
at the reveal) is balanced, so only their interaction separates possible from impossible.
"""
import json
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image


def main():
    root = pathlib.Path(sys.argv[1])
    for d in sorted(s for s in (root / "scenes").iterdir() if (s / "DONE").exists()):
        out = d / "appear1"
        if (out / "meta.json").exists():
            continue
        ms = json.loads((d / "stop1" / "meta.json").read_text())
        n, sw = ms["n_frames"], ms["params"]["switch"]
        out.mkdir(exist_ok=True)
        for k in range(n):  # frame f = k + 1; from the switch frame on, stop1's
            shutil.copyfile(d / ("none" if k + 1 < sw else "stop1") / f"rgba_{k:05d}.png", out / f"rgba_{k:05d}.png")
        seg = np.load(d / "stop1" / "seg.npy")
        seg[: sw - 1] = 0
        np.save(out / "seg.npy", seg)
        for b in ms["balls"]:
            b["shown"] = [s and f + 1 >= sw for f, s in enumerate(b["shown"])]
            b["visible_px"] = [0 if f + 1 < sw else v for f, v in enumerate(b["visible_px"])]
        ms.update(variant="appear1", possible=False, n_present=0, n_revealed=1, built_from="none<switch, stop1>=switch")
        (out / "meta.json").write_text(json.dumps(ms))
        # sanity: stop1 and none must agree everywhere except where ball 0 is visible
        bad = 0
        for k in range(n):
            a = np.asarray(Image.open(d / "stop1" / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(d / "none" / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)
            if k + 1 >= sw and ms["balls"][0]["visible_px"][k] == 0 and np.abs(a - b).max() > 0:
                bad += 1
        print(d.name, "appear1 built", "ok" if bad == 0 else f"{bad} hidden frames where stop1 != none", flush=True)


if __name__ == "__main__":
    main()
