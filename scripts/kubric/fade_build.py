"""Fade reveal: the wall does not move, it turns see-through in place (built from the reveal set, reveal_scene.py).

The falling wall carries 2.1's ball trace away with it (reveal_expect.py, H3). Here the occluder stays where it
is, with the same outline and the same tokens, and the scene behind it shows through, so a trace held on the
wall's tokens stays put while the evidence (ball / no ball) arrives under it.

Per scene of the source set, two layers are rendered from the reveal frame on (reveal_scene.py --layer):
the wall standing still, and no wall. Frames are composited
    frame = (1 - a(f)) * wall + a(f) * nowall,   a(f) = alpha * min((f - reveal + 1) / sink, 1) for f >= reveal
and frames before the reveal are the source clip's own (the static-wall layer matches them exactly).
alpha 1: the wall dissolves in place; alpha 0.5: it stays, half see-through (glass).
After the switch the matched variants are pixel-identical in the source set, so only none, stop1 and stop2 are
rendered: gone1 and exit1 reuse none's layers, gone2_1 reuses stop1's.

    python scripts/kubric/fade_build.py --src out/reveal_v1 --alphas 0.5,1.0 --workers 4
Output: out/reveal_fade050, out/reveal_fade100 (scenes/<id>/<variant>/rgba_*.png, meta.json; DONE, EXIT1_OK).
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
LAYER_OF = dict(none="none", gone1="none", exit1="none", stop1="stop1", gone2_1="stop1", stop2="stop2")


def render_layers(src, lay, scene, reveal, spp):
    d = lay / scene.name
    for v in ("none", "stop1", "stop2"):
        for L in ("wall", "nowall"):
            out = d / L / v
            if (out / "meta.json").exists():
                continue
            cmd = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                   "-v", f"{REPO}:/kubric:ro", "-v", f"{src.resolve()}:/src:ro", "-v", f"{d.resolve()}:/data",
                   "-w", "/kubric", IMAGE, "python3", "scripts/kubric/reveal_scene.py",
                   "--params_from", f"/src/scenes/{scene.name}", "--out", f"/data/{L}", "--variants", v,
                   "--layer", L, "--from_frame", str(reveal), "--spp", str(spp)]
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{L}_{v}.log", "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not (out / "meta.json").exists():
                return f"error rc={rc} ({L} {v})"
    return "ok"


def composite(src, lay, dst_root, scene, alpha):
    d = dst_root / "scenes" / scene.name
    if (d / "DONE").exists():
        return
    vs = [v for v in LAYER_OF if (scene / v / "meta.json").exists() and (v != "exit1" or (scene / "EXIT1_OK").exists())]
    for v in vs:
        meta = json.loads((scene / v / "meta.json").read_text())
        p, n = meta["params"], meta["n_frames"]
        R, sink = p["reveal"], p["sink"]
        (d / v).mkdir(parents=True, exist_ok=True)
        for k in range(n):  # k = f - 1
            f = k + 1
            if f < R:
                shutil.copyfile(scene / v / f"rgba_{k:05d}.png", d / v / f"rgba_{k:05d}.png")
                continue
            a = alpha * min((f - R + 1) / sink, 1.0)
            w = np.asarray(Image.open(lay / scene.name / "wall" / LAYER_OF[v] / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.float32)
            o = np.asarray(Image.open(lay / scene.name / "nowall" / LAYER_OF[v] / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.float32)
            Image.fromarray(np.clip(np.rint((1 - a) * w + a * o), 0, 255).astype(np.uint8)).save(d / v / f"rgba_{k:05d}.png")
        meta.update(wall_motion="fade", fade_alpha=alpha, source=str(scene))
        (d / v / "meta.json").write_text(json.dumps(meta))
    if (scene / "EXIT1_OK").exists():
        (d / "EXIT1_OK").write_text("")
    # matched pairs must be pixel-identical from the switch on
    worst = 0
    for a_, b_ in (("gone1", "none"), ("gone2_1", "stop1"), ("exit1", "none")):
        if a_ in vs and b_ in vs:
            sw = json.loads((d / a_ / "meta.json").read_text())["params"]["switch"]
            n = json.loads((d / a_ / "meta.json").read_text())["n_frames"]
            for k in range(sw - 1, n):
                x = np.asarray(Image.open(d / a_ / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)
                y = np.asarray(Image.open(d / b_ / f"rgba_{k:05d}.png").convert("RGB"), dtype=np.int16)
                worst = max(worst, int(np.abs(x - y).max()))
    (d / ("DONE" if worst == 0 else "LEAK")).write_text(json.dumps(dict(worst=worst, alpha=alpha)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/reveal_v1")
    ap.add_argument("--layers", default="out/reveal_layers")
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    src, lay = pathlib.Path(a.src), pathlib.Path(a.layers)
    scenes = sorted(s for s in (src / "scenes").iterdir() if (s / "DONE").exists())
    if a.limit:
        scenes = scenes[: a.limit]
    alphas = [float(x) for x in a.alphas.split(",")]

    def job(s):
        t0 = time.time()
        R = json.loads((s / "none" / "meta.json").read_text())["params"]["reveal"]
        r = render_layers(src, lay, s, R, a.spp)
        if r != "ok":
            return s.name, r
        for al in alphas:
            composite(src, lay, pathlib.Path(f"out/reveal_fade{int(round(al * 100)):03d}"), s, al)
        return s.name, f"done {time.time() - t0:.0f}s"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for name, res in ex.map(job, scenes):
            print(time.strftime("%H:%M:%S"), name, res, flush=True)
    print("all scenes finished", flush=True)


if __name__ == "__main__":
    main()
