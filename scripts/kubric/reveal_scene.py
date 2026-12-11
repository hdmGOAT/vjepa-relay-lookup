"""Render one reveal scene: a real object-permanence test (runs inside the Kubric Docker image).

Balls slide in one lane at constant velocity (same speed, the follower `gap` frames behind) behind a wall
wide enough to hide each for `duration` frames. While BOTH are still behind it (`delay` frames after the
follower is fully hidden), the wall sinks into the floor over `sink` frames and shows what is behind it;
balls that are there keep moving. Nothing ever stops or changes speed (no inertia violation anywhere),
and a revealed ball is exactly where constant motion puts it.
A ball that is "gone" is removed while hidden, one frame before the wall starts to move.

    none     no balls                                   reveal: nothing          possible
    stop1    ball 0 goes behind                         reveal: ball 0           possible
    gone1    ball 0 goes behind, is removed             reveal: nothing          IMPOSSIBLE
    stop2    balls 0, 1 go behind                       reveal: balls 0, 1       possible
    gone2_1  balls 0, 1 go behind, ball 1 removed       reveal: ball 0           IMPOSSIBLE (one of two)
("stop" = the ball is still behind the wall when it drops; the names are kept for the build driver.)

Matched pairs (pixel-identical after the switch; they differ only in what was seen before):
    gone1 == none,   gone2_1 == stop1     -> any difference in the model's response is memory
and before the switch gone1 == stop1, gone2_1 == stop2.
(Not coming out from behind a wall is NOT a violation: a ball can stop. Being absent when the wall is
removed, while constant motion says it must be there, is.) Balls are visible to camera rays only, so hidden frames are pixel-identical across variants.

    docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
      python3 scripts/kubric/reveal_scene.py --out out/reveal_sample --seed 0
Default wall motion: fall (tips over toward the camera like a plank; read as the most natural of
sink / lift / fall by V-JEPA 2's predictor, wall_surprise.py).
"""
import argparse
import json
import pathlib

import numpy as np
import kubric as kb
from kubric.renderer.blender import Blender

import geometry
from occlusion_scene import OFFSTAGE, camera_only, matte

Y_OBJ, CAM, K = geometry.Y_OBJ, geometry.CAM, geometry.K
N_BALLS = 2
WALL_Z, WALL_HALF_H = 0.75, 0.75
# name -> (balls that go behind the wall, balls still there at the reveal)
VARIANTS = dict(none=((), ()), stop1=((0,), (0,)), gone1=((0,), ()),
                stop2=((0, 1), (0, 1)), gone2_1=((0, 1), (0,)), exit1=((0,), ()))
REVEAL_LAG = dict(sink=lambda k: k, lift=lambda k: int(1.5 * k), fall=lambda k: 15, static=lambda k: 0)
POSSIBLE = dict(none=True, stop1=True, gone1=False, stop2=True, gone2_1=False, exit1=True)


def wall_pose(motion, p, n, half_depth=None):
    """Per frame (1-based): wall centre (x, y, z) and quaternion (w, x, y, z).
      static  never moves
      sink    straight down into the floor, linearly over `sink` frames
      lift    straight up out of view, linearly over 1.5 x `sink` frames
      fall    tips over toward the camera about its front-bottom edge, as a rigid plank under gravity
              (theta'' = 3 g / (2 L) sin theta, from upright with a 1.6 rad/s push), and lies flat"""
    hd = geometry.OCC_HALF_DEPTH if half_depth is None else half_depth
    R = p["reveal"]
    out = []
    if motion == "fall":
        g, L, dt = 9.81, 2 * WALL_HALF_H, 1 / 24
        th, w, ths = 0.0, 1.6, []  # upright, a small push: lands flat after ~15 frames
        for _ in range(n):
            ths.append(min(th, np.pi / 2))
            for _ in range(10):  # sub-steps
                w += 1.5 * g / L * np.sin(th) * dt / 10
                th += w * dt / 10
    for f in range(1, n + 1):
        k = f - R  # 0 at the first moving frame
        if motion == "static" or k < 0:
            out.append(((0.0, 0.0, WALL_Z), (1.0, 0.0, 0.0, 0.0)))
        elif motion == "sink":
            a = min((k + 1) / p["sink"], 1)
            out.append(((0.0, 0.0, WALL_Z + a * (-(WALL_HALF_H + 0.1) - WALL_Z)), (1.0, 0.0, 0.0, 0.0)))
        elif motion == "lift":
            a = min((k + 1) / (1.5 * p["sink"]), 1)
            out.append(((0.0, 0.0, WALL_Z + 4.0 * a), (1.0, 0.0, 0.0, 0.0)))
        elif motion == "fall":
            a = float(ths[k])
            # pivot = front-bottom edge (0, -hd, 0); centre offset from it (0, hd, WALL_HALF_H) rotated about x by a
            y = -hd + hd * np.cos(a) - WALL_HALF_H * np.sin(a)
            z = hd * np.sin(a) + WALL_HALF_H * np.cos(a)
            out.append(((0.0, float(y), float(z)), (float(np.cos(a / 2)), float(np.sin(a / 2)), 0.0, 0.0)))
        else:
            raise ValueError(motion)
    return out


def ball_x(p, i, n):
    """x per frame (1-based frames), constant velocity; ball i crosses the wall's centre at m0 + i * gap."""
    f = np.arange(1, n + 1)
    return p["direction"] * p["speed"] * (f - (p["m0"] + i * p["gap"]))


def exit_traj(p, n, min_visible=4, min_hidden=4):
    """exit1 (null control): ball 0 in the same lane and direction, but at the slowest constant speed (>= the
    scene's) that lets it be fully visible for >= min_visible frames, go fully behind the wall for >= min_hidden
    frames, come out and leave the frame entirely by 2 frames before the switch. After that exit1 is
    pixel-identical to none, and nothing is missing at the reveal. Returns (speed, m) with
    x_f = direction * speed * (f - m), or None."""
    r, half = p["radius"], K * p["occ_width"] / 2
    xv = geometry._x_view(r) + 0.05
    f = np.arange(1, n + 1)
    for sp in np.arange(p["speed"], 0.6, 0.005):
        for m in np.arange(1.0, p["switch"], 0.5):
            x = np.abs(p["direction"] * sp * (f - m))
            if not (x - r >= xv)[p["switch"] - 3:].all() or not (f[x - r >= xv] > m).any():
                continue
            hidden = x + r <= half
            if hidden.sum() < min_hidden:
                continue
            vis = (x - r >= half + 0.02) & (x + r <= xv - 0.07)
            if vis[: np.flatnonzero(hidden)[0]].sum() >= min_visible:
                return float(sp), float(m)
    return None


def frames_info(p, n):
    """Per ball: frames fully hidden (wall up) / fully visible; stop frame."""
    half = K * p["occ_width"] / 2
    xv = geometry._x_view(p["radius"]) - 0.02
    out = []
    for i in range(N_BALLS):
        x = np.abs(ball_x(p, i, n))
        r = p["radius"]
        hidden = x + r <= half
        visible = (x - r >= half + 0.02) & (x + r <= xv)
        out.append(dict(hidden=hidden, visible=visible))
    return out


def sample_params(args, rng, tries=20000):
    n, D = args.n_frames, args.duration
    for _ in range(tries):
        r = float(rng.uniform(0.22, 0.30))
        sp = float(rng.uniform(0.06, 0.12))  # slower than the occlusion set: the wall must hide both at once
        if sp * args.gap < 2 * r + 0.15:
            continue
        p = dict(speed=sp, direction=int(rng.choice([-1, 1])), radius=r, gap=args.gap,
                 occ_width=float(geometry.width_for_duration(D, sp, r)), m0=float(rng.uniform(16, 40)) + 0.5)
        fi = frames_info(p, n)
        h = [np.flatnonzero(b["hidden"]) for b in fi]
        if any(len(x) != D for x in h):
            continue
        reveal = int(h[1][0]) + 1 + args.delay       # 1-based first frame the wall moves
        lag = REVEAL_LAG[args.wall_motion](args.sink)  # frames until the wall is out of the way
        if reveal + lag + args.min_after > n:
            continue
        # both balls fully hidden from the switch until the wall starts to move, and still within the wall's
        # (upright) extent when it is out of the way: they are revealed mid-traverse, exactly where they should be
        if not all(b["hidden"][reveal - 3: reveal - 1 + lag].all() for b in fi):
            continue
        if any(b["visible"][: x[0]].sum() < args.min_visible + 1 for b, x in zip(fi, h)):
            continue
        h0 = float(rng.uniform(0, 1))  # one base hue; the balls are half a turn apart
        p.update(reveal=reveal, switch=reveal - 1, sink=args.sink, delay=args.delay, duration=D,
                 hidden=[[int(x[0]) + 1, int(x[-1]) + 1] for x in h],
                 hues=[(h0 + 0.5 * i) % 1 for i in range(N_BALLS)],
                 occ_hue=float(rng.uniform(0, 1)))
        return p
    raise RuntimeError("no valid parameters")


def render(args, p, variant, out):
    out.mkdir(parents=True, exist_ok=True)
    n = args.n_frames
    goes, stays = VARIANTS[variant]
    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True,
                     material=matte(kb.Color(0.55, 0.55, 0.52)))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True,
                     material=matte(kb.Color(0.70, 0.72, 0.75)))
    wall = kb.Cube(name="occluder", scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, WALL_HALF_H),
                   position=(0, 0, WALL_Z), material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
    if getattr(args, "layer", None) != "nowall":
        scene += wall
    scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)
    wall_z = wall_pose("static" if getattr(args, "layer", None) == "wall" else args.wall_motion, p, n)
    for f, (pos, quat) in enumerate(wall_z, start=1):
        wall.position = pos
        wall.quaternion = quat
        wall.keyframe_insert("position", f)
        wall.keyframe_insert("quaternion", f)
    r = p["radius"]
    objs, balls = [], []
    for i in range(N_BALLS):
        x = ball_x(p, i, n) if variant != "exit1" else p["direction"] * p["exit_speed"] * (np.arange(1, n + 1) - p["exit_m"])
        shown = [(i in goes) and (f < p["switch"] or i in stays or variant == "exit1") for f in range(1, n + 1)]
        o = kb.Sphere(name=f"ball{i}", scale=r, position=OFFSTAGE,
                      material=matte(kb.Color.from_hsv(p["hues"][i], 0.85, 0.9)))
        scene += o
        for f in range(1, n + 1):
            o.position = (float(x[f - 1]), Y_OBJ, r) if shown[f - 1] else OFFSTAGE
            o.keyframe_insert("position", f)
        objs.append(o)
        balls.append(dict(x=x.tolist(), shown=shown, present=i in goes, at_reveal=i in stays))
        if variant == "exit1":
            balls[-1]["id"] = f"exit{i}"  # other trajectory: a distinct identity for the leak check
    for o in objs:
        camera_only(o, renderer)
    f0 = getattr(args, "from_frame", 1)
    data = renderer.render(frames=list(range(f0, n + 1)), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, objs)[..., 0]
    for k in range(n - f0 + 1):
        kb.write_png(data["rgba"][k], out / f"rgba_{k + f0 - 1:05d}.png")
    np.save(out / "seg.npy", seg.astype(np.uint8))
    for i, b in enumerate(balls):
        b["visible_px"] = [0] * (f0 - 1) + [int((seg[k] == i + 1).sum()) for k in range(n - f0 + 1)]
    return balls, wall_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=64)
    ap.add_argument("--delay", type=int, default=4, help="frames between the follower being fully hidden and the wall moving")
    ap.add_argument("--sink", type=int, default=8, help="frames the wall takes to sink")
    ap.add_argument("--wall_motion", default="fall", choices=("sink", "fall", "lift", "static"))
    ap.add_argument("--gap", type=int, default=9)
    ap.add_argument("--min_visible", type=int, default=6)
    ap.add_argument("--min_after", type=int, default=8, help="frames to watch after the wall is gone")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--duration", type=int, default=32, help="frames each ball would stay hidden (wall width)")
    ap.add_argument("--params_from", default=None, help="reuse an existing scene's params (its none/meta.json); "
                    "e.g. to add the exit1 null to a built scene")
    ap.add_argument("--layer", default=None, choices=("wall", "nowall"),
                    help="render one layer for the fade reveal (fade_build.py): the wall standing still throughout, "
                         "or no wall at all; no acceptance checks")
    ap.add_argument("--from_frame", type=int, default=1, help="first frame (1-based) to render")
    args = ap.parse_args()
    if args.params_from:
        m0 = json.loads((pathlib.Path(args.params_from) / "none" / "meta.json").read_text())
        p = m0["params"]
        args.wall_motion, args.n_frames, args.res = m0["wall_motion"], m0["n_frames"], m0["res"]
    else:
        p = sample_params(args, np.random.default_rng(args.seed))
    if "exit1" in args.variants.split(","):
        e = exit_traj(p, args.n_frames)
        if e is None:
            print("exit1 impossible for this scene", flush=True)
            raise SystemExit(3)
        p["exit_speed"], p["exit_m"] = e
    root = pathlib.Path(args.out)
    ok = True
    for v in args.variants.split(","):
        balls, wall_z = render(args, p, v, root / v)
        n = args.n_frames
        if args.layer:
            (root / v / "meta.json").write_text(json.dumps(dict(variant=v, layer=args.layer, from_frame=args.from_frame,
                                                                params=p, balls=balls), indent=1))
            print(f"{v}: rendered layer {args.layer}", flush=True)
            continue
        for b in balls:
            if not b["present"]:
                continue
            px = b["visible_px"]
            # hidden from before the switch until the wall moves; revealed balls fully visible at the end
            ok &= px[p["switch"] - 2] == 0 and px[p["reveal"] - 2] == 0
            if b["at_reveal"]:  # visible again once the wall is down (it may leave the frame later)
                after = px[p["reveal"] + p["sink"] - 1:]
                ok &= max(after) >= 0.9 * max(px[: p["switch"]])
        meta = dict(variant=v, possible=POSSIBLE[v], wall_motion=args.wall_motion, seed=args.seed, n_frames=n, res=args.res, delay=args.delay,
                    params=p, balls=balls, wall_z=wall_z, n_present=len(VARIANTS[v][0]),
                    n_revealed=len(VARIANTS[v][1]))
        (root / v / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{v}: rendered", flush=True)
    print(f"accepted={ok}", flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
