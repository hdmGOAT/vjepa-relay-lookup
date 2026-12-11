"""Ladder: the reveal scene built up one element at a time (runs inside the Kubric Docker image).

Same parameters as a reveal-set scene (--params_from), so each rung differs from its parent(s) by exactly one
element and is pixel-identical elsewhere:
    bg          floor and back wall only
    wall        + the wall, standing still                                parent bg
    fall        the wall falls at the reveal frame (== reveal set "none")  parent wall
    ball        no wall, ball 0 resting where it starts                   parent bg
    wball       wall standing + ball resting beside it                    parents wall, ball
    wball_fall  wball, the wall falls                                     parents wball, fall
    roll        no wall, ball 0 rolling along its path                    parent ball
    behind      wall standing, ball rolls behind it and out the far side  parents wball, roll
(the reveal set adds: stop1 = behind + the wall falls; gone1 = stop1 with the ball removed while hidden;
 exit1 = the ball goes behind, comes out, leaves the frame; ladder_build.py copies them in.)

    docker run --rm -u $(id -u):$(id -g) -v "$PWD:/kubric" kubricdockerhub/kubruntu \
      python3 scripts/kubric/ladder_scene.py --params_from out/reveal_v1/scenes/0001_D6 --out out/ladder_sample
"""
import argparse
import json
import pathlib

import numpy as np
import kubric as kb
from kubric.renderer.blender import Blender

import geometry
from occlusion_scene import OFFSTAGE, camera_only, matte
from reveal_scene import WALL_HALF_H, WALL_Z, ball_x, wall_pose

Y_OBJ, CAM = geometry.Y_OBJ, geometry.CAM
# rung -> (wall: None | "static" | "fall", ball: None | "rest" | "roll")
RUNGS = dict(bg=(None, None), wall=("static", None), fall=("fall", None), ball=(None, "rest"),
             wball=("static", "rest"), wball_fall=("fall", "rest"), roll=(None, "roll"), behind=("static", "roll"))


def render(args, p, rung, out):
    out.mkdir(parents=True, exist_ok=True)
    n = args.n_frames
    wmode, bmode = RUNGS[rung]
    scene = kb.Scene(resolution=(args.res, args.res), frame_start=1, frame_end=n, frame_rate=24)
    renderer = Blender(scene, samples_per_pixel=args.spp, use_denoising=True)
    scene += kb.Cube(name="floor", scale=(8, 8, 0.05), position=(0, 0, -0.05), static=True,
                     material=matte(kb.Color(0.55, 0.55, 0.52)))
    scene += kb.Cube(name="backwall", scale=(8, 0.05, 4), position=(0, 4, 4), static=True,
                     material=matte(kb.Color(0.70, 0.72, 0.75)))
    wall_z = None
    if wmode:
        wall = kb.Cube(name="occluder", scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, WALL_HALF_H),
                       position=(0, 0, WALL_Z), material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
        scene += wall
        wall_z = wall_pose(wmode, p, n)
        for f, (pos, quat) in enumerate(wall_z, start=1):
            wall.position = pos
            wall.quaternion = quat
            wall.keyframe_insert("position", f)
            wall.keyframe_insert("quaternion", f)
    scene += kb.DirectionalLight(name="sun", position=(-2, -3, 6), look_at=(0, 0, 0), intensity=2.0)
    scene.ambient_illumination = kb.Color(0.35, 0.35, 0.35)
    scene.camera = kb.PerspectiveCamera(name="camera", position=CAM, look_at=geometry.LOOK_AT,
                                        focal_length=geometry.FOCAL, sensor_width=geometry.SENSOR)
    r = p["radius"]
    x = ball_x(p, 0, n)
    if bmode == "rest":
        x = np.full(n, x[0])  # where it starts: fully visible, beside the wall
    o = kb.Sphere(name="ball0", scale=r, position=OFFSTAGE, material=matte(kb.Color.from_hsv(p["hues"][0], 0.85, 0.9)))
    scene += o
    for f in range(1, n + 1):
        o.position = (float(x[f - 1]), Y_OBJ, r) if bmode else OFFSTAGE
        o.keyframe_insert("position", f)
    camera_only(o, renderer)
    data = renderer.render(frames=list(range(1, n + 1)), return_layers=("rgba", "segmentation"))
    seg = kb.adjust_segmentation_idxs(data["segmentation"], scene.assets, [o])[..., 0]
    for k in range(n):
        kb.write_png(data["rgba"][k], out / f"rgba_{k:05d}.png")
    np.save(out / "seg.npy", seg.astype(np.uint8))
    balls = [dict(x=x.tolist(), shown=[bool(bmode)] * n, present=bool(bmode),
                  visible_px=[int((seg[k] == 1).sum()) for k in range(n)])] if bmode else []
    return balls, wall_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params_from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rungs", default=",".join(RUNGS))
    ap.add_argument("--spp", type=int, default=32)
    args = ap.parse_args()
    m0 = json.loads((pathlib.Path(args.params_from) / "none" / "meta.json").read_text())
    p = m0["params"]
    args.n_frames, args.res = m0["n_frames"], m0["res"]
    root = pathlib.Path(args.out)
    for rung in args.rungs.split(","):
        balls, wall_z = render(args, p, rung, root / rung)
        meta = dict(variant=rung, rung=RUNGS[rung], n_frames=args.n_frames, res=args.res, params=p, balls=balls,
                    wall_z=wall_z, wall_motion=RUNGS[rung][0], source=args.params_from)
        (root / rung / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{rung}: rendered", flush=True)


if __name__ == "__main__":
    main()
