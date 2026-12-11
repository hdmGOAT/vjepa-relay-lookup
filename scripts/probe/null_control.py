"""Null control: is the past-only memory more than a generic residue of any earlier pixel change?

Same base-set scenes and hidden moments as circuit_sym.py (--all_scenes order, the analysed first scenes), read
along the base set's frozen directions (gcd/circuit_sym_dirs_gcal.pt). Each scene's `empty` clip is edited during
exactly the frames in which the ball is visible in `vanish` (where vanish != empty), and left untouched after,
so at the hidden moments the edited clip is pixel-identical to empty and to vanish:
    vanish  the ball (the real memory)                               d = h(vanish) - h(empty)
    dim     the whole scene darkened (x 0.8) in those frames         no object, global change
    spot    a static disk of the ball's size, at the ball's first    no object motion, local change of similar
            visible position, brightened (+0.3) in those frames      footprint
    spot_wall  the same disk where the ball was last fully seen,     a non-object change at the occluder's edge:
            next to the wall                                         does 2.1's wall mark need an object?
Readouts at the hidden moments, last-layer residual (as circuit_sym): far d.g, wall d.w, mean ||d|| at far
tokens, cos(d_far, g); and the pixel change each edit makes (changed px per frame, mean |change| on changed px).
A generic-residue account predicts dim / spot memories of similar size and direction to vanish's.

    .venv/bin/python scripts/probe/null_control.py out/features/vjepa2_vit_large_r256 --n 24
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from circuit_sym import scenes, tokens, unit  # noqa: E402
from extract import load_encoder  # noqa: E402
from occlusion_dataset import IMAGENET_MEAN, IMAGENET_STD, OcclusionDataset  # noqa: E402

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1).cuda()
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1).cuda()


def edits(x_v, x_e):
    """x_*: (1, 3, T, H, W) normalised. Returns {name: edited empty clip}, window frames, pixel stats."""
    raw_v, raw_e = x_v * STD + MEAN, x_e * STD + MEAN
    diff = (raw_v - raw_e).abs().amax(1)[0] > 1e-6          # (T, H, W): where the ball changes pixels
    win = diff.flatten(1).any(1)                            # frames with the ball visible
    vis = torch.nonzero(win)[:, 0]
    r = max(2.0, float(np.sqrt(diff[win].flatten(1).sum(1).float().mean().item() / np.pi)))
    H, W = diff.shape[1:]
    yy, xx = torch.meshgrid(torch.arange(H, device=diff.device), torch.arange(W, device=diff.device), indexing="ij")
    # full-size frames only (the ball not yet entering the wall): first and last such frame
    big = [int(f) for f in vis if diff[f].sum() >= 0.8 * diff[vis].flatten(1).sum(1).float().max()]

    def disk_at(f):
        cy, cx = torch.nonzero(diff[f]).float().mean(0)
        return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).view(1, 1, 1, H, W).float()
    m = win.view(1, 1, -1, 1, 1).float()
    dim = raw_e * (1 - 0.2 * m)
    spot = (raw_e + 0.3 * m * disk_at(big[0])).clamp(0, 1)
    spot_wall = (raw_e + 0.3 * m * disk_at(big[-1])).clamp(0, 1)  # where the ball was last fully seen, by the wall
    out = {"vanish": x_v, "dim": (dim - MEAN) / STD, "spot": (spot - MEAN) / STD, "spot_wall": (spot_wall - MEAN) / STD}
    stats = {}
    for k, raw in (("vanish", raw_v), ("dim", dim), ("spot", spot), ("spot_wall", spot_wall)):
        ch = (raw - raw_e).abs().amax(1)[0][win]
        stats[k] = dict(px_per_frame=float((ch > 1e-6).flatten(1).sum(1).float().mean()),
                        mean_abs=float(ch[ch > 1e-6].mean()) if (ch > 1e-6).any() else 0.0)
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--n_t", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    D_ = torch.load(fd / "gcd" / "circuit_sym_dirs_gcal.pt")
    g, w = D_["g"].cuda().float(), D_["w"].cuda().float()
    enc = load_encoder(cfg["model"]).cuda().eval()
    cap = {}
    enc.blocks[-1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0]))
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    metas = ds.rows
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    order = list(np.random.default_rng(a.seed).permutation(len(metas)))
    ac = torch.autocast("cuda", dtype=torch.float16)
    rows, t0, done = [], time.time(), 0
    for sid, x, om, path, wall2, ts, lv, G in scenes(ds, metas, id2i, order, cfg, a.n_t):
        if done >= a.n:
            break
        clips, px = edits(x["vanish"], x["empty"])
        for t in ts:
            tk = tokens(t, G, om, path, wall2)
            ctx = torch.arange(tk["N"], device="cuda")[None]
            with torch.no_grad(), ac:
                enc(x["empty"], masks=[ctx])
                he = cap["h"].float()
                for k, c in clips.items():
                    enc(c, masks=[ctx])
                    d = cap["h"].float() - he
                    fi, wi = tk["far_i"], tk["wall_i"]
                    rows.append(dict(scene=sid, t=int(t), kind=k, far=float((d[fi] @ g).mean()),
                                     wall=float((d[wi] @ w).mean()), norm=float(d[fi].norm(dim=-1).mean()),
                                     cos=float(unit(d[fi].mean(0)) @ g), **{f"px_{q}": v for q, v in px[k].items()}))
        done += 1
        print(f"scene {done}/{a.n} id {sid} ({(time.time() - t0) / done:.0f}s/scene)", flush=True)
    dst = fd / "gcd" / "null_control.json"
    dst.write_text(json.dumps(rows))
    print(f"\n{cfg['model']}, {done} scenes, {len(rows) // 4} hidden moments, past-only, last layer, frozen base g / w")
    print(f"  {'edit':>7} | {'far d.g':>14} | {'wall d.w':>14} | {'||d|| far':>10} | {'cos(d,g)':>8} | px/frame  |chg|")
    base = {q: np.mean([r[q] for r in rows if r["kind"] == "vanish"]) for q in ("far", "wall", "norm")}
    for k in ("vanish", "dim", "spot", "spot_wall"):
        R = [r for r in rows if r["kind"] == k]
        m = {q: np.mean([r[q] for r in R]) for q in ("far", "wall", "norm", "cos", "px_px_per_frame", "px_mean_abs")}
        print(f"  {k:>7} | {m['far']:7.2f} ({100 * m['far'] / base['far']:4.0f}%) | {m['wall']:7.2f} "
              f"({100 * m['wall'] / base['wall']:4.0f}%) | {m['norm']:10.2f} | {m['cos']:8.2f} | "
              f"{m['px_px_per_frame']:8.0f}  {m['px_mean_abs']:.3f}")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
