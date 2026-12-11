"""Render one multi-object occlusion scene (runs inside the Kubric Docker image).

Up to three balls slide in one lane, same speed and direction, one after another (`gap` frames apart),
behind the same wall as occlusion_scene.py; each is hidden for exactly `duration` frames. Every variant
is the same scene with a different set of balls present, and a different set coming out again:

    n0       no balls                                   (= empty)
    n1       ball 0                                     (one ball, reappears)
    n2       balls 0, 1
    n3       balls 0, 1, 2                              (count: n0..n3)
    n2_v0    balls 0, 1; ball 0 (the leader) does not come out
    n2_v1    balls 0, 1; ball 1 (the follower) does not come out   (one of two; possible: it may have stopped)

A ball that does not come out is removed at its own mid-hidden frame, so while it is hidden every
variant that contains it is pixel-identical (balls are visible to camera rays only). Variants are
rendered in full (no frame sharing); multi_leaks.py checks the matching.

    docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
      python3 scripts/kubric/multi_scene.py --out out/multi_sample --seed 0
"""
import argparse
import json
import pathlib

import numpy as np
import kubric as kb
from kubric.renderer.blender import Blender

import geometry
from occlusion_scene import OFFSTAGE, camera_only, matte

Y_OBJ, CAM = geometry.Y_OBJ, geometry.CAM
N_BALLS = 3
# name -> (balls present, balls that come out after hiding)
VARIANTS = dict(n0=((), ()), n1=((0,), (0,)), n2=((0, 1), (0, 1)), n3=((0, 1, 2), (0, 1, 2)),
                n2_v0=((0, 1), (1,)), n2_v1=((0, 1), (0,)))


def ball_params(p, i):
    return dict(p, t_offset=p["t_offset"] + i * p["gap"])


def sample_params(args, rng, tries=10000):
    D = args.duration
    for _ in range(tries):
        r = float(rng.uniform(0.22, 0.32))
        sp = float(rng.uniform(0.08, 0.16))
        if sp * args.gap < 2 * r + 0.15:  # balls must not touch
            continue
        p = dict(speed=sp, direction=int(rng.choice([-1, 1])), radius=r, gap=args.gap,
                 occ_width=float(geometry.width_for_duration(D, sp, r)),
                 t_offset=int(rng.integers(-args.max_offset - args.gap, args.max_offset - args.gap + 1)))
        g = [geometry.predict(ball_params(p, i), args.n_frames) for i in range(N_BALLS)]
        if all(x["n_hidden"] == D and min(x["visible_before"], x["visible_after"]) >= args.min_visible + 1 for x in g):
            h0 = float(rng.uniform(0, 1))
            p.update(hues=[(h0 + i / N_BALLS + float(rng.uniform(-0.05, 0.05))) % 1 for i in range(N_BALLS)],
                     occ_hue=float(rng.uniform(0, 1)), predicted=g)
            return p
    raise RuntimeError("no valid parameters")


def schedule(args, p, variant):
    """Per ball: x per frame, switch frame, shown per frame."""
    present, out = VARIANTS[variant]
    n = args.n_frames
    f = np.arange(1, n + 1)
    balls = []
    for i in range(N_BALLS):
        q = ball_params(p, i)
        sw = int(np.floor(geometry.mid_frame(n, q["t_offset"])))
        shown = np.zeros(n, bool) if i not in present else np.where(f <= sw, True, i in out)
        balls.append(dict(x=geometry.xs(q, n).tolist(), switch=sw, shown=shown.tolist(),
                          present=i in present, comes_out=i in out))
    return balls


def render(args, p, variant, out):
    out.mkdir(parents=True, exist_ok=True)
    n = args.n_frames
    balls = schedule(args, p, variant)
    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True,
                     material=matte(kb.Color(0.55, 0.55, 0.52)))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True,
                     material=matte(kb.Color(0.70, 0.72, 0.75)))
    scene += kb.Cube(name="occluder", scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, 0.75), position=(0, 0, 0.75),
                     static=True, material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
    scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)
    r = p["radius"]
    objs = []
    for i, b in enumerate(balls):  # every ball exists in every variant (same scene graph); absent = offstage
        o = kb.Sphere(name=f"ball{i}", scale=r, position=OFFSTAGE,
                      material=matte(kb.Color.from_hsv(p["hues"][i], 0.85, 0.9)))
        scene += o
        for f, (x, s) in enumerate(zip(b["x"], b["shown"]), start=1):
            o.position = (float(x), Y_OBJ, r) if s else OFFSTAGE
            o.keyframe_insert("position", f)
        objs.append(o)
    for o in objs:
        camera_only(o, renderer)
    data = renderer.render(frames=list(range(1, n + 1)), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, objs)[..., 0]
    for k in range(n):
        kb.write_png(data["rgba"][k], out / f"rgba_{k:05d}.png")
    vis = [[int((seg[k] == i + 1).sum()) for k in range(n)] for i in range(N_BALLS)]
    np.save(out / "seg.npy", seg.astype(np.uint8))
    return balls, vis


def hidden_run(px, switch):
    if px[switch - 1] or px[switch]:
        return None
    lo, hi = switch, switch + 1
    while lo - 1 >= 1 and px[lo - 2] == 0:
        lo -= 1
    while hi + 1 <= len(px) and px[hi] == 0:
        hi += 1
    return [lo, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=64)
    ap.add_argument("--duration", type=int, default=8)
    ap.add_argument("--gap", type=int, default=9, help="frames between consecutive balls")
    ap.add_argument("--min_visible", type=int, default=6)
    ap.add_argument("--max_offset", type=int, default=6)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()
    p = sample_params(args, np.random.default_rng(args.seed))
    root = pathlib.Path(args.out)
    ok = True
    for v in args.variants.split(","):
        balls, vis = render(args, p, v, root / v)
        for i, b in enumerate(balls):
            b["visible_px"] = vis[i]
            if b["present"]:
                b["hidden_frames"] = hidden_run(vis[i], b["switch"])
                h, want = b["hidden_frames"], p["predicted"][i]["hidden"]
                # a ball that comes out must be hidden exactly `duration` frames; one that does not, from the same frame on
                ok &= bool(h) and (h == want if b["comes_out"] else h[0] == want[0])
        meta = dict(variant=v, seed=args.seed, n_frames=args.n_frames, res=args.res, duration=args.duration,
                    params=p, balls=balls, n_present=len(VARIANTS[v][0]), n_out=len(VARIANTS[v][1]))
        (root / v / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{v}: rendered", flush=True)
    print(f"accepted={ok}", flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
