"""Render one occlusion scene as six matched variants (runs inside the Kubric Docker image).

An object slides at constant velocity along y=1, behind a wall at y=0. While it is fully
hidden the variants diverge:

    reappear : the object comes out on time            (possible)
    vanish   : nothing comes out                       (unexpected under constant motion, but NOT a
               permanence violation: the object could have stopped behind the wall; see reveal_scene.py)
    empty    : no object at any point                  (possible; the control)

After the switch, vanish and empty are pixel-identical, so any difference in the model's
response to those frames can only come from what it remembers.
Hiding time = f(occluder width, speed); no dwell, so "reappear" is on time. Speed, direction
and the frame at which the object passes behind the wall are all randomised, so the hidden
object's position cannot be read off the frame index.
Moving objects are visible to camera rays only (no shadows, reflections or colour bleeding),
so hidden frames should be pixel-identical across variants. check_leaks.py verifies that.

Factor options for the generalisation sets (defaults reproduce out/occlusion_v1 exactly; each is recorded in
meta params):
  --shape sphere|cube|ellipsoid|bar   object shape (cube: half-size = radius; ellipsoid: semi-axes 1.4r, 0.8r,
                                      0.8r along x, y, z; bar: box 1.6r x 0.6r x 0.6r). The occluder width is
                                      computed for the shape's half-extent along x, so the hiding time can be a
                                      frame or two longer than --duration (accepted if >= duration)
  --radius R                          object size (default 0.3)
  --occ_h H                           occluder height (default 1.5; "tall" sets use 2.6)
  --occ_x_range X                     occluder (and the object's path) shifted by U(-X, X) along x
  --bg plain|colors|clutter|checker   floor / back wall / light: plain = as before; colors = random floor and
                                      back-wall colours and sun direction / intensity; clutter = colors + 4 static
                                      objects on the floor behind the lane; checker = colors + checkerboard floor

usage (from repo root):
  docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
    python3 scripts/kubric/occlusion_scene.py --out out/occlusion_sample --seed 0
"""
import argparse
import json
import pathlib
import shutil

import numpy as np
import kubric as kb
from kubric.renderer.blender import Blender

import geometry

VARIANTS = ("reappear", "vanish", "empty")
OFFSTAGE = (0.0, 40.0, -20.0)  # below the floor, far back: where unused objects wait
Y_OBJ, CAM = geometry.Y_OBJ, geometry.CAM


def matte(color):
    return kb.PrincipledBSDFMaterial(color=color, roughness=1.0, specular=0.0, metallic=0.0)


def camera_only(asset, renderer):
    """Make an object visible to camera rays only: no shadow, reflection or indirect light."""
    o = asset.linked_objects[renderer]
    if hasattr(o, "visible_shadow"):  # Blender >= 3.0
        o.visible_shadow = o.visible_glossy = o.visible_diffuse = o.visible_transmission = False
        o.visible_volume_scatter = False
    else:  # Blender 2.9x
        v = o.cycles_visibility
        v.shadow = v.glossy = v.diffuse = v.transmission = v.scatter = False


HALF_X = dict(sphere=1.0, cube=1.0, ellipsoid=1.4, bar=1.6)  # half-extent along x, in units of radius
DIMS = dict(sphere=(1, 1, 1), cube=(1, 1, 1), ellipsoid=(1.4, 0.8, 0.8), bar=(1.6, 0.6, 0.6))


def sample_factors(args, rng):
    """Factor parameters (drawn after the base parameters so the base draw is unchanged)."""
    f = dict(shape=args.shape, occ_h=args.occ_h, occ_x=float(rng.uniform(-args.occ_x_range, args.occ_x_range))
             if args.occ_x_range else 0.0, bg=args.bg)
    if args.bg != "plain":
        f.update(floor_hsv=[float(rng.uniform(0, 1)), float(rng.uniform(0, 0.4)), float(rng.uniform(0.3, 0.75))],
                 back_hsv=[float(rng.uniform(0, 1)), float(rng.uniform(0, 0.4)), float(rng.uniform(0.45, 0.85))],
                 sun=[float(rng.uniform(-4, 4)), float(rng.uniform(-4, -1)), float(rng.uniform(4, 7))],
                 sun_intensity=float(rng.uniform(1.2, 3.0)))
    if args.bg == "clutter":  # static objects behind the lane (y 2..3.5), never between camera and lane
        f["clutter"] = [dict(kind=str(rng.choice(["cube", "sphere"])), x=float(rng.uniform(-3.5, 3.5)),
                             y=float(rng.uniform(2.0, 3.5)), s=float(rng.uniform(0.2, 0.5)),
                             hsv=[float(rng.uniform(0, 1)), float(rng.uniform(0.3, 0.9)), float(rng.uniform(0.4, 0.9))])
                        for _ in range(4)]
    if args.bg == "checker":
        f["checker_hsv2"] = [float(rng.uniform(0, 1)), float(rng.uniform(0, 0.4)), float(rng.uniform(0.15, 0.5))]
    return f


def sample_params(args, rng):
    p = dict(hue=float(rng.uniform(0, 1)), occ_hue=float(rng.uniform(0, 1)))
    if args.duration:  # exact hiding time; width follows from speed (see geometry.py)
        r_x = args.radius * HALF_X[args.shape]
        g, _ = geometry.sample_for_duration(rng, args.duration, args.n_frames, args.min_visible, args.max_offset,
                                            r=r_x)
        g["radius"] = args.radius
        p.update(g)
    else:
        p.update(
            speed=args.speed if args.speed else float(rng.uniform(0.08, 0.16)),  # m / frame
            occ_width=args.occ_width if args.occ_width else float(rng.uniform(1.2, 2.0)),
            direction=int(rng.choice([-1, 1])),
            radius=args.radius,
            t_offset=int(rng.integers(-args.max_offset, args.max_offset + 1)),  # frames
        )
    p["predicted"] = geometry.predict(dict(p, radius=p["radius"] * HALF_X[args.shape]), args.n_frames)
    if (args.shape, args.radius, args.occ_h, args.occ_x_range, args.bg) != ("sphere", 0.3, 1.5, 0.0, "plain"):
        p.update(sample_factors(args, rng))
    return p


def build_meta(args, p, variant):
    n = args.n_frames
    mid = geometry.mid_frame(n, p["t_offset"])  # frame at which x == 0 (behind the wall's centre)
    xs = geometry.xs(p, n) + p.get("occ_x", 0.0)  # the path is centred on the occluder
    return dict(variant=variant, seed=args.seed, n_frames=n, switch_frame=int(np.floor(mid)), params=p,
                x=xs.tolist(), goes_in=variant in ("reappear", "vanish"),
                comes_out=variant == "reappear", res=args.res)


def build(args, p, variant):
    meta = build_meta(args, p, variant)
    n, switch, xs, r = args.n_frames, meta["switch_frame"], np.array(meta["x"]), p["radius"]
    frames = np.arange(1, n + 1)

    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    # the renderer must exist before assets are added, or their keyframes never reach Blender
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    bg = p.get("bg", "plain")
    floor_c = kb.Color.from_hsv(*p["floor_hsv"]) if bg != "plain" else kb.Color(0.55, 0.55, 0.52)
    back_c = kb.Color.from_hsv(*p["back_hsv"]) if bg != "plain" else kb.Color(0.70, 0.72, 0.75)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True, material=matte(floor_c))
    if bg == "checker":  # 0.5 m tiles of a second colour, a hair above the floor
        c2 = kb.Color.from_hsv(*p["checker_hsv2"])
        for i in range(-12, 12):
            for j in range(-6, 8):
                if (i + j) % 2:
                    scene += kb.Cube(name=f"tile_{i}_{j}", scale=(0.25, 0.25, 0.001), static=True,
                                     position=(0.5 * i + 0.25, 0.5 * j + 0.25, 0.0005), material=matte(c2))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True, material=matte(back_c))
    occ_h = p.get("occ_h", 1.5)
    scene += kb.Cube(name="occluder", scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, occ_h / 2),
                     position=(p.get("occ_x", 0.0), 0, occ_h / 2),
                     static=True, material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
    for k, c in enumerate(p.get("clutter", [])):
        cls = kb.Cube if c["kind"] == "cube" else kb.Sphere
        scene += cls(name=f"clutter{k}", scale=c["s"], position=(c["x"], c["y"], c["s"]), static=True,
                     material=matte(kb.Color.from_hsv(*c["hsv"])))
    if bg != "plain":
        scene += kb.DirectionalLight(name="sun", position=tuple(p["sun"]), look_at=(0, 0, 0), intensity=p["sun_intensity"])
    else:
        scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)

    shape = p.get("shape", "sphere")
    dims = tuple(r * k for k in DIMS[shape])
    cls = kb.Sphere if shape in ("sphere", "ellipsoid") else kb.Cube
    obj = cls(name="obj", scale=dims if shape != "sphere" else r, position=OFFSTAGE,
              material=matte(kb.Color.from_hsv(p["hue"], 0.85, 0.9)))
    z_obj = dims[2]
    objs = [obj]
    scene += obj

    goes_in, comes_out = meta["goes_in"], meta["comes_out"]
    for f, x in zip(frames, xs):
        shown = goes_in if f <= switch else comes_out
        obj.position = (float(x), Y_OBJ, z_obj) if shown else OFFSTAGE
        obj.keyframe_insert("position", int(f))  # a key on every frame: no easing

    for o in objs:
        camera_only(o, renderer)
    return scene, renderer, objs, meta


# Which full renders each variant's beginning (frames <= switch) and ending (> switch) come from.
# Only reappear and empty are rendered; vanish is assembled from them.
PREFIX = dict(reappear="reappear", vanish="reappear", empty="empty")
SUFFIX = dict(reappear="reappear", vanish="empty", empty="empty")


def render(args, p, variant, frames, out):
    """Render `frames` (1-based) of a variant to out/rgba_{f-1:05d}.png; return visible px per frame."""
    out.mkdir(parents=True, exist_ok=True)
    scene, renderer, objs, meta = build(args, p, variant)
    data = renderer.render(frames=list(frames), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, objs)[..., 0]
    vis = (seg > 0).sum(axis=(1, 2))
    for k, f in enumerate(frames):
        kb.write_png(data["rgba"][k], out / f"rgba_{f - 1:05d}.png")
    return dict(zip(frames, vis.tolist())), meta


def hidden_run(vis, switch):
    """The contiguous run of fully hidden frames containing the switch."""
    if vis[switch] or vis[switch + 1]:
        return None
    lo, hi = switch, switch + 1
    while lo - 1 in vis and vis[lo - 1] == 0:
        lo -= 1
    while hi + 1 in vis and vis[hi + 1] == 0:
        hi += 1
    return [lo, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=64)
    ap.add_argument("--min_visible", type=int, default=10,
                    help="reject the scene unless the object is fully visible this many frames before and after hiding")
    ap.add_argument("--duration", type=int, default=None,
                    help="exact hiding time in frames (even); sets speed/width/offset, overriding --speed/--occ_width")
    ap.add_argument("--speed", type=float, default=None, help="m/frame; random if unset")
    ap.add_argument("--occ_width", type=float, default=None, help="m; random if unset")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=32, help="Cycles samples per pixel")
    ap.add_argument("--max_offset", type=int, default=6, help="max shift (frames) of when the object passes behind the wall")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--shape", default="sphere", choices=tuple(HALF_X))
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--occ_h", type=float, default=1.5)
    ap.add_argument("--occ_x_range", type=float, default=0.0)
    ap.add_argument("--bg", default="plain", choices=("plain", "colors", "clutter", "checker"))
    ap.add_argument("--independent", action="store_true",
                    help="render every variant in full instead of sharing beginnings/endings (for validation)")
    args = ap.parse_args()

    p = sample_params(args, np.random.default_rng(args.seed))
    root = pathlib.Path(args.out)
    variants = args.variants.split(",")
    n = args.n_frames
    allf = list(range(1, n + 1))
    vis = {}
    if args.independent:
        for v in variants:
            vis[v], meta = render(args, p, v, allf, root / v)
            print(f"{v}: rendered {n} frames", flush=True)
    else:
        assert set(variants) == set(VARIANTS), "shared mode renders the full set"
        switch = build_meta(args, p, "reappear")["switch_frame"]
        for v in ("reappear", "empty"):
            vis[v], _ = render(args, p, v, allf, root / v)
            print(f"{v}: rendered {n} frames", flush=True)
        for v in VARIANTS:
            d = root / v
            d.mkdir(parents=True, exist_ok=True)
            merged = {}
            for f in allf:
                src = PREFIX[v] if f <= switch else SUFFIX[v]
                if src != v:
                    shutil.copyfile(root / src / f"rgba_{f - 1:05d}.png", d / f"rgba_{f - 1:05d}.png")
                merged[f] = vis[src][f]
            vis[v] = merged
        print("vanish: assembled from reappear (beginning) + empty (ending)", flush=True)

    ok = None  # decided by the reappear variant
    for v in variants:
        meta = build_meta(args, p, v)
        meta["visible_px"] = [vis[v][f] for f in allf]
        meta["hidden_frames"] = hidden_run(vis[v], meta["switch_frame"])
        meta["shared_render"] = not args.independent
        if v == "reappear":  # fully visible = at least 90% of its peak pixel count (perspective varies it ~8%)
            px, h = np.array(meta["visible_px"]), meta["hidden_frames"]
            full = px >= 0.90 * px.max()
            meta["visible_before"] = int(full[: h[0] - 1].sum()) if h else 0
            meta["visible_after"] = int(full[h[1]:].sum()) if h else 0
            ok = bool(h) and min(meta["visible_before"], meta["visible_after"]) >= args.min_visible
        assert vis[v][meta["switch_frame"]] == 0 and vis[v][meta["switch_frame"] + 1] == 0, \
            f"{v}: object visible at the switch, widen the occluder or slow down"
        meta["duration_target"] = args.duration
        if v == "reappear":
            h = meta["hidden_frames"]
            meta["duration_rendered"] = h[1] - h[0] + 1 if h else 0
            # other shapes (half-extent bound) and off-centre occluders (perspective) may hide a frame or two longer
            exact = p.get("shape", "sphere") == "sphere" and p.get("occ_x", 0.0) == 0.0
            ok = ok and (not args.duration or (meta["duration_rendered"] == args.duration if exact
                                               else meta["duration_rendered"] >= args.duration))
        meta["accepted"] = None if ok is None else bool(ok)
        (root / v / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"accepted={bool(ok)}", flush=True)
    raise SystemExit(2 if ok is False else 0)


if __name__ == "__main__":
    main()
