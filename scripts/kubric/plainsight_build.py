"""Plain-sight control for the reveal set: the same scenes with no wall, so the ball is in view the whole time.

Positive control for surprise: does either model register an object that disappears (or appears) in full view,
where no memory is needed? Built from the reveal set (reveal_scene.py), same parameters, trajectories and hues.
Per scene, two clips are rendered without the wall (reveal_scene.py --layer nowall, all 64 frames):
    none   no ball
    stop1  ball 0 crosses the whole view at constant speed
and the IntPhys-style quadruplet is spliced from their frames at the reveal set's switch frame (balls are visible
to camera rays only and renders are deterministic, so a spliced clip is exactly what a render would give):
    stop1    ball throughout                              possible
    none     never a ball                                 possible
    gone1    ball until the switch, then nothing          IMPOSSIBLE (vanishes in plain sight)
    appear1  nothing until the switch, then the ball      IMPOSSIBLE (appears from nowhere)
Variant names match the reveal set, so reveal_bridge.py / teacher_cache.py run on it unchanged.
Checks: gone1 == none and appear1 == stop1 from the switch on; gone1 == stop1 and appear1 == none before it;
the ball is visible at the switch frame in stop1.

    python scripts/kubric/plainsight_build.py --src out/reveal_v1 --dst out/plainsight_v1 --workers 4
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
SPLICE = dict(stop1=("stop1", "stop1"), none=("none", "none"), gone1=("stop1", "none"), appear1=("none", "stop1"))
POSSIBLE = dict(stop1=True, none=True, gone1=False, appear1=False)


def render(src, raw, scene, spp):
    for v in ("none", "stop1"):
        out = raw / v
        if (out / "meta.json").exists():
            continue
        cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               "-v", f"{REPO}:/kubric:ro", "-v", f"{src.resolve()}:/src:ro", "-v", f"{raw.resolve()}:/data",
               "-w", "/kubric", IMAGE, "python3", "scripts/kubric/reveal_scene.py",
               "--params_from", f"/src/scenes/{scene.name}", "--out", "/data", "--variants", v,
               "--layer", "nowall", "--from_frame", "1", "--spp", str(spp)]
        raw.mkdir(parents=True, exist_ok=True)
        with open(raw / f"{v}.log", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (out / "meta.json").exists():
            return f"error rc={rc} ({v})"
    return "ok"


def img(d, k):
    return np.asarray(Image.open(d / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)


def splice(scene, raw, d):
    src_meta = json.loads((scene / "none" / "meta.json").read_text())
    p, n = src_meta["params"], src_meta["n_frames"]
    sw = p["switch"]  # 1-based frame from which a removed ball is not drawn (reveal_scene.py: shown if f < switch)
    for v, (before, after) in SPLICE.items():
        (d / v).mkdir(parents=True, exist_ok=True)
        for k in range(n):  # k = f - 1
            srcv = before if k + 1 < sw else after
            shutil.copyfile(raw / srcv / f"rgba_{k:05d}.png", d / v / f"rgba_{k:05d}.png")
        meta = dict(src_meta, variant=v, possible=POSSIBLE[v], wall_motion="none", plainsight=True,
                    source=str(scene))
        meta.pop("wall_z", None)
        (d / v / "meta.json").write_text(json.dumps(meta))
    worst = 0
    for a_, b_, rng in (("gone1", "none", range(sw - 1, n)), ("appear1", "stop1", range(sw - 1, n)),
                        ("gone1", "stop1", range(sw - 1)), ("appear1", "none", range(sw - 1))):
        for k in rng:
            worst = max(worst, int(np.abs(img(d / a_, k) - img(d / b_, k)).max()))
    seen = int((np.abs(img(d / "stop1", sw - 1) - img(d / "none", sw - 1)).max(-1) > 0).sum())
    ok = worst == 0 and seen > 0
    (d / ("DONE" if ok else "LEAK")).write_text(json.dumps(dict(worst=worst, ball_px_at_switch=seen)))
    return ok, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/reveal_v1")
    ap.add_argument("--dst", default="out/plainsight_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    src, dst = pathlib.Path(a.src), pathlib.Path(a.dst)
    scenes = sorted(s for s in (src / "scenes").iterdir() if (s / "DONE").exists() and (s / "appear1" / "meta.json").exists())
    if a.limit:
        scenes = scenes[: a.limit]

    def job(s):
        t0 = time.time()
        d = dst / "scenes" / s.name
        if (d / "DONE").exists():
            return s.name, "already done"
        r = render(src, dst / "raw" / s.name, s, a.spp)
        if r != "ok":
            return s.name, r
        ok, seen = splice(s, dst / "raw" / s.name, d)
        return s.name, f"{'DONE' if ok else 'LEAK'} (ball px at switch {seen}) {time.time() - t0:.0f}s"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, res in ex.map(job, scenes):
            print(time.strftime("%H:%M:%S"), name, res, flush=True)
    print("all scenes finished", flush=True)


if __name__ == "__main__":
    main()
