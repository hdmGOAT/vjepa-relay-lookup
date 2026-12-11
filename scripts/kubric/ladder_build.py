"""Build the ladder set (ladder_scene.py) from reveal-set scenes; resumable.

    python scripts/kubric/ladder_build.py --src out/reveal_v1 --root out/ladder_v1 --n 10 --workers 4

Picks the first --n source scenes that have the exit1 null, renders the 8 ladder rungs, copies the reveal set's
stop1 / gone1 / exit1 in, and checks the 'fall' rung against the source's 'none' (same renderer and parameters:
must be pixel-identical). scenes/<id>/<rung>/rgba_*.png, meta.json; DONE.
"""
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[2]
IMAGE = "kubricdockerhub/kubruntu"
COPY = ("stop1", "gone1", "exit1")


def build(src, root, s, spp):
    d = root / "scenes" / s.name
    if (d / "DONE").exists():
        return s.name, "skip"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-v", f"{REPO}:/kubric:ro", "-v", f"{src.resolve()}:/src:ro", "-v", f"{d.resolve()}:/data", "-w", "/kubric",
           IMAGE, "python3", "scripts/kubric/ladder_scene.py", "--params_from", f"/src/scenes/{s.name}",
           "--out", "/data", "--spp", str(spp)]
    with open(d / "render.log", "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return s.name, f"error rc={rc}"
    for v in COPY:
        if not (d / v).exists():
            shutil.copytree(s / v, d / v)
    n = json.loads((d / "fall" / "meta.json").read_text())["n_frames"]
    worst = max(int(np.abs(np.asarray(Image.open(d / "fall" / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)
                           - np.asarray(Image.open(s / "none" / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)).max())
                for k in range(n))
    (d / "DONE").write_text(json.dumps(dict(fall_vs_none=worst)))
    return s.name, f"done, fall vs none max diff {worst}, {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/reveal_v1")
    ap.add_argument("--root", default="out/ladder_v1")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spp", type=int, default=32)
    a = ap.parse_args()
    src, root = pathlib.Path(a.src), pathlib.Path(a.root)
    scenes = sorted(s for s in (src / "scenes").iterdir() if (s / "DONE").exists() and (s / "EXIT1_OK").exists())[: a.n]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, res in ex.map(lambda s: build(src, root, s, a.spp), scenes):
            print(time.strftime("%H:%M:%S"), name, res, flush=True)
    print("all scenes finished", flush=True)


if __name__ == "__main__":
    main()
