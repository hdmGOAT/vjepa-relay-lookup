"""Build the multi-object occlusion set (multi_scene.py) or the reveal set (--script reveal_scene.py,
--durations = reveal delays); resumable.

  python scripts/kubric/multi_build.py --root out/multi_v1 --durations 8,16 --per_duration 15 --workers 2
  python scripts/kubric/multi_build.py --root out/multi_v1 --check-only     # re-run the leak check on DONE scenes

scenes/<id>_D<d>/<variant>/rgba_*.png, meta.json, seg.npy; DONE / REJECTED / LEAK markers as in dataset.py.

Leak check: in any frame where two variants show the same set of visible balls (a ball that is hidden
behind the wall or absent does not count), their pixels must be identical.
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
ATTEMPTS = 3


def leak_check(d, tol=0):
    vs = sorted(p.name for p in d.iterdir() if (p / "meta.json").exists())
    metas = {v: json.loads((d / v / "meta.json").read_text()) for v in vs}
    n = metas[vs[0]]["n_frames"]
    # a ball counts as visible two frames either side of any frame with segmented pixels: at the wall's edge a
    # sub-pixel sliver can be anti-aliased / denoised into the image while the segmentation still says 0
    def vis(b, f):
        return b["shown"][f] and any(b["visible_px"][g] > 0 for g in range(max(f - 2, 0), min(f + 3, n)))
    # a ball's identity is its index, or its "id" when a scene gives one (two_wall_scene.py: the ball's
    # trajectory differs per variant, so "visible" states only match when it is hidden in both)
    sig = {v: [frozenset(b.get("id", i) for i, b in enumerate(m["balls"]) if vis(b, f)) for f in range(n)]
           for v, m in metas.items()}
    vid = {v: np.stack([np.asarray(Image.open(d / v / f"rgba_{f:05d}.png").convert("RGB"), dtype=np.int16)
                        for f in range(n)]) for v in vs}
    worst, pairs = 0, 0
    for a in range(len(vs)):
        for b in range(a + 1, len(vs)):
            same = [f for f in range(n) if sig[vs[a]][f] == sig[vs[b]][f]]
            if same:
                worst = max(worst, int(np.abs(vid[vs[a]][same] - vid[vs[b]][same]).max()))
                pairs += len(same)
    return worst <= tol, worst, pairs


def render_one(root, a, job):
    d = root / "scenes" / f"{job['id']:04d}_D{job['duration']}"
    if any((d / m).exists() for m in ("DONE", "REJECTED", "LEAK")):
        return d.name, "skip"
    for attempt in range(ATTEMPTS):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        seed = job["seed"] + 100000 * attempt
        cmd = ["docker", "run", "--rm", "--name", f"kubric-{a.script.split('_')[0]}-{job['id']}", "-u", f"{os.getuid()}:{os.getgid()}",
               "-e", "HOME=/tmp", "-v", f"{REPO}:/kubric:ro", "-v", f"{root.resolve()}:/data", "-w", "/kubric",
               IMAGE, "python3", f"scripts/kubric/{a.script}", "--out", f"/data/scenes/{d.name}",
               "--seed", str(seed), f"--{a.vary}", str(job["duration"]), "--gap", str(a.gap), "--spp", str(a.spp)]
        t0 = time.time()
        with open(root / "logs" / f"{d.name}.log", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc == 2:
            continue  # rendered but rejected: new parameters
        if rc != 0:
            return d.name, f"error rc={rc}"
        ok, worst, pairs = leak_check(d, tol=a.tol)
        (d / ("DONE" if ok else "LEAK")).write_text(json.dumps(dict(seed=seed, worst=worst, frames=pairs, tol=a.tol)))
        return d.name, f"{'DONE' if ok else 'LEAK'} max diff {worst} over {pairs} matched frames, {time.time() - t0:.0f}s"
    (d / "REJECTED").write_text("")
    return d.name, "REJECTED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out/multi_v1")
    ap.add_argument("--durations", default="8,16")
    ap.add_argument("--per_duration", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gap", type=int, default=9)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--script", default="multi_scene.py", help="scene renderer (multi_scene.py | reveal_scene.py)")
    ap.add_argument("--vary", default="duration", help="scene flag that --durations sets (reveal set: delay)")
    ap.add_argument("--tol", type=int, default=0, help="leak-check tolerance per pixel (0-255); recorded in DONE")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    if a.check_only:
        for d in sorted((root / "scenes").glob("*/DONE")):
            print(d.parent.name, leak_check(d.parent))
        return
    (root / "logs").mkdir(parents=True, exist_ok=True)
    durs = [int(x) for x in a.durations.split(",")]
    jobs = [dict(id=k * len(durs) + j, duration=D, seed=1000 + k * len(durs) + j)
            for k in range(a.per_duration) for j, D in enumerate(durs)]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, res in ex.map(lambda j: render_one(root, a, j), jobs):
            print(time.strftime("%H:%M:%S"), name, res, flush=True)
    print("all scenes finished", flush=True)


if __name__ == "__main__":
    main()
