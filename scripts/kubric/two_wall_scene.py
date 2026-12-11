"""Render one two-wall scene: which occluder does the model think the ball is behind? (Kubric Docker image)

Two identical walls in the ball's lane, A (met first) and B, with a visible gap between them. The ball slides
in from outside A at speed v0 and slows under constant rolling friction (constant deceleration) until it comes
to rest, fully hidden, behind a wall; it stays there to the end of the clip. Nothing stops abruptly: the
deceleration is visible from frame 1.

    empty   no ball
    A       the ball goes behind A and comes to rest there
    AtoB    the same start and initial speed, gentler friction: through A, out into the gap, behind B, rests there
    B       the mirror image of A (enters from B's outer side, rests behind B; never behind A)

From `tail` (the first frame after the last frame any variant shows the ball) to the end, all four clips are
pixel-identical: the ball is camera-only (no shadow / reflection), and hidden. They differ only in history:
    A vs AtoB  same start, ends behind A vs behind B          -> does the trace follow the ball to B?
    AtoB vs B  both end behind B, only AtoB was behind A       -> is there a leftover trace on A?
    a global "a ball was here" flag cannot tell A from AtoB from B.

    docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
      python3 scripts/kubric/two_wall_scene.py --out out/two_wall_sample --seed 0
"""
import argparse
import json
import pathlib

import numpy as np

import geometry

Y_OBJ, CAM, K = geometry.Y_OBJ, geometry.CAM, geometry.K
WALL_Z, WALL_HALF_H = 0.75, 0.75
VARIANTS = ("empty", "A", "AtoB", "B")


def ball_x(x0, v0, a, n):
    """x per frame (1-based), constant deceleration a (> 0, along the motion) until rest, then still.
    Frame f is at time t = f - 1 (in frames); v0 / a in units per frame / per frame^2."""
    t = np.arange(n, dtype=float)
    ts = abs(v0) / a
    tt = np.minimum(t, ts)
    return x0 + v0 * tt - np.sign(v0) * 0.5 * a * tt ** 2


def masks(x, p):
    """Per frame: fully hidden behind wall A / behind wall B, fully visible (not touching a wall, in frame)."""
    r, half = p["radius"], K * p["occ_width"] / 2
    cA, cB = K * p["cA"], K * p["cB"]
    hA = np.abs(x - cA) + r <= half
    hB = np.abs(x - cB) + r <= half
    xv = geometry._x_view(r) - 0.02
    clear = (np.abs(x - cA) - r >= half + 0.02) & (np.abs(x - cB) - r >= half + 0.02)
    vis = clear & (np.abs(x) + r <= xv)
    return hA, hB, vis


def sample_params(args, rng, tries=50000):
    n = args.n_frames
    for _ in range(tries):
        r = float(rng.uniform(0.22, 0.30))
        d = int(rng.choice([-1, 1]))  # direction of travel in A / AtoB; A is the wall met first
        w = float(rng.uniform(1.0, 1.4))  # wall width (world, at the wall); hides the ball at rest with margin
        half = K * w / 2
        xv = geometry._x_view(r) - 0.02
        gap = float(rng.uniform(2 * r + 0.5, 2 * r + 1.0))  # visible gap at the ball's depth
        c = (gap / 2 + half) / K  # wall centres at +-c (world, at the wall)
        if K * c + half + 2 * r + 0.3 > xv:
            continue  # room to see the ball outside A before it enters
        p = dict(radius=r, direction=d, occ_width=w, cA=-d * c, cB=d * c, gap=gap)
        # start: fully visible outside A, at least min_visible frames before it reaches A
        x0 = -d * float(rng.uniform(K * c + half + r + 0.05, xv - r))
        margin = half - r - 0.08  # rest position: well inside the wall's hiding zone
        if margin <= 0:
            continue
        sB = K * p["cB"] + float(rng.uniform(-margin, margin))
        tB = float(rng.uniform(30, n - args.min_tail - 4))  # AtoB comes to rest at frame ~tB
        v0 = 2 * (sB - x0) / tB
        aB = abs(v0) / tB
        sA = K * p["cA"] + float(rng.uniform(-margin, margin))
        tA = 2 * (sA - x0) / v0  # same start and initial speed, stronger friction
        if tA <= 4:
            continue
        aA = abs(v0) / tA
        xs = {"A": ball_x(x0, v0, aA, n), "AtoB": ball_x(x0, v0, aB, n)}
        xs["B"] = -xs["A"]  # mirror image: walls are symmetric about x = 0
        m = {k: masks(v, p) for k, v in xs.items()}
        # A: visible, then hidden behind A to the end
        hA, hB, vis = m["A"]
        last_vis_A = np.flatnonzero(~(hA | hB))[-1] if (~(hA | hB)).any() else -1
        if vis[: args.min_visible].sum() < args.min_visible or not hA[last_vis_A + 1:].all():
            continue
        # AtoB: visible, hidden behind A >= min_hidden frames, visible in the gap >= min_gap frames, then behind B
        hA2, hB2, vis2 = m["AtoB"]
        if vis2[: args.min_visible].sum() < args.min_visible or hA2.sum() < args.min_hidden:
            continue
        iA = np.flatnonzero(hA2)
        after_A = np.arange(n) > iA[-1]
        if (vis2 & after_A).sum() < args.min_gap:
            continue
        nothid2 = ~(hA2 | hB2)
        last_vis_B = np.flatnonzero(nothid2)[-1]
        if not hB2[last_vis_B + 1:].all() or hA2[last_vis_B + 1:].any():
            continue
        tail = int(max(last_vis_A, last_vis_B)) + 2  # 1-based first frame with the ball hidden in every variant
        if n - tail + 1 < args.min_tail:
            continue
        hue = float(rng.uniform(0, 1))
        p.update(x0=x0, v0=v0, a=dict(A=aA, AtoB=aB, B=aA), rest=dict(A=sA, AtoB=sB, B=-sA), t_rest=dict(A=tA, AtoB=tB, B=tA),
                 tail=tail, hue=hue, occ_hue=float(rng.uniform(0, 1)),
                 hidden_A=dict(A=[int(i) + 1 for i in np.flatnonzero(m["A"][0])],
                               AtoB=[int(i) + 1 for i in np.flatnonzero(hA2)], B=[]),
                 hidden_B=dict(A=[], AtoB=[int(i) + 1 for i in np.flatnonzero(hB2)],
                               B=[int(i) + 1 for i in np.flatnonzero(m["B"][1])]),
                 gap_visible=[int(i) + 1 for i in np.flatnonzero(vis2 & after_A)])
        return p, xs
    raise RuntimeError("no valid parameters")


def render(args, p, xs, variant, out):
    import kubric as kb
    from kubric.renderer.blender import Blender
    from occlusion_scene import OFFSTAGE, camera_only, matte
    out.mkdir(parents=True, exist_ok=True)
    n = args.n_frames
    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True,
                     material=matte(kb.Color(0.55, 0.55, 0.52)))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True,
                     material=matte(kb.Color(0.70, 0.72, 0.75)))
    for name, cx in (("wallA", p["cA"]), ("wallB", p["cB"])):
        scene += kb.Cube(name=name, scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, WALL_HALF_H),
                         position=(cx, 0, WALL_Z), static=True, material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
    scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)
    r = p["radius"]
    o = kb.Sphere(name="ball0", scale=r, position=OFFSTAGE, material=matte(kb.Color.from_hsv(p["hue"], 0.85, 0.9)))
    scene += o
    shown = variant != "empty"
    x = xs.get(variant, np.zeros(n))
    for f in range(1, n + 1):
        o.position = (float(x[f - 1]), Y_OBJ, r) if shown else OFFSTAGE
        o.keyframe_insert("position", f)
    camera_only(o, renderer)
    data = renderer.render(frames=list(range(1, n + 1)), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, [o])[..., 0]
    for k in range(n):
        kb.write_png(data["rgba"][k], out / f"rgba_{k:05d}.png")
    np.save(out / "seg.npy", seg.astype(np.uint8))
    return [dict(id=variant, x=x.tolist(), shown=[shown] * n, present=shown,
                 visible_px=[int((seg[k] == 1).sum()) for k in range(n)])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=64)
    ap.add_argument("--duration", type=int, default=16, help="min_tail: frames at the end with every variant identical")
    ap.add_argument("--gap", type=int, default=0, help="unused (build-driver compatibility)")
    ap.add_argument("--min_visible", type=int, default=6)
    ap.add_argument("--min_hidden", type=int, default=4, help="AtoB: frames fully behind A")
    ap.add_argument("--min_gap", type=int, default=4, help="AtoB: frames fully visible between the walls")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--dry", action="store_true", help="sample and print parameters only")
    args = ap.parse_args()
    args.min_tail = args.duration
    p, xs = sample_params(args, np.random.default_rng(args.seed))
    if args.dry:
        print(json.dumps({k: v for k, v in p.items() if not k.startswith("hidden")}, indent=1))
        for k in ("A", "AtoB", "B"):
            print(k, "hidden A", p["hidden_A"][k][:1], "..", p["hidden_A"][k][-1:], "hidden B", p["hidden_B"][k][:1], "..",
                  p["hidden_B"][k][-1:])
        print("gap visible", p["gap_visible"], "tail from frame", p["tail"])
        return
    root = pathlib.Path(args.out)
    ok = True
    for v in args.variants.split(","):
        balls = render(args, p, xs, v, root / v)
        px = balls[0]["visible_px"]
        if v != "empty":
            ok &= max(px[p["tail"] - 1:]) == 0 and max(px[: args.min_visible]) > 0  # hidden in the tail, seen at first
        meta = dict(variant=v, seed=args.seed, n_frames=args.n_frames, res=args.res, params=p, balls=balls,
                    n_present=int(v != "empty"))
        (root / v / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{v}: rendered", flush=True)
    print(f"accepted={ok}", flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
