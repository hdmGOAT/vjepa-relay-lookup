"""IntPhys 2 permanence, read at pixel-located regions instead of the whole frame (both models, past-only).

intphys2_heads.py averages each head's write over all tokens of the current tubelet. V-JEPA 2's memory is a
clip-wide flag, so that suits it; V-JEPA 2.1's is an occluder mark, which a frame-wide mean dilutes. IntPhys 2
does not label the occluder, so the regions are found from the pixels of each scene's quadruplet:
    hide   where 1_Possible and 1_Impossible differ (they share everything until the reveal; at the reveal the
           object is there in one and gone in the other) = where the object was hidden
    seen   where 1_Impossible and 2_Possible differ in the last tubelet the object is visible = where it was last seen
    rest   every token outside hide and seen, dilated by one patch (control)
A patch belongs to a region when > 10% of its pixels differ by > 80 grey levels (the renders' animated sky differs
between the videos of a quadruplet by up to ~50-80 levels; the object by 100-255). hide = the last 3 tubelets. The regions are fixed per scene (in screen coordinates), so they are exact for Fixed-camera scenes and
approximate for Moving ones; both are reported.

Per video and tubelet t (encoder on tubelets <= t only), per region R and direction (g = final-layer global flag,
w = ball-set wall direction from circuit_sym_dirs.pt): per-head attention write . dir and final residual . dir,
mean over R's tokens of tubelet t. Saved to out/intphys2/occluder_<model>_r<res>/<name>.npz as
head_<R>_<d> (Tt, L, H), res_<R>_<d> (Tt,).
Analysis: the matched test of intphys2_heads.py (1_Impossible - 2_Possible at tubelets after the object's last
visible pixels, pixel-matched), per region, for the model's ball-set top heads and the final residual.

    .venv/bin/python scripts/probe/intphys2_occluder.py --model vjepa2_1_vit_large_384 --res 384
    .venv/bin/python scripts/probe/intphys2_occluder.py --model vjepa2_vit_large --res 256
    .venv/bin/python scripts/probe/intphys2_occluder.py --model ... --res ... --summarize
"""
import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric"), str(REPO)]
from intphys2_heads import FEATS, TOPS, rows, unit  # noqa: E402
from intphys2_surprise import DATA, load  # noqa: E402

TY = ("1_Possible", "1_Impossible", "2_Possible", "2_Impossible")
REG, DIRS = ("hide", "seen", "rest"), ("g", "w")
PIX, PATCH_FRAC = 80, 0.10
# Regions are in screen coordinates, so they mark the occluder only when the camera is still through the reveal.
# Checked by drawing them on the frames (--check, 2026-12-02): only RotatingCup (static camera, the rotating cup
# is the occluder) qualifies. HotAirBallon is labelled Fixed but the camera moves to the basket at the reveal, so
# its region falls on the floor while the object is hidden; SphereFallingDown shows no object difference or
# frame-wide differences; Moving-camera games cannot be located this way. A first-vs-last-frame camera test does
# not catch the balloon motion, hence the game rule.
GAMES = ("RotatingCup",)


def frames(r):
    from decord import VideoReader, cpu
    vr = VideoReader(str(DATA / "Main" / r["file_name"]), ctx=cpu(0))
    return vr.get_batch(np.arange(0, len(vr), 10)).asnumpy().astype(np.int16)  # as load(): every 10th frame


def diff_tubelets(A, B, G):
    """(Tt, G, G) fraction of each patch's pixels differing by > PIX, max over the tubelet's 2 frames."""
    T = min(len(A), len(B)) // 2 * 2
    d = torch.from_numpy((np.abs(A[:T] - B[:T]).max(-1) > PIX).astype(np.float32))[:, None]
    d = F.interpolate(d, size=(G, G), mode="area")[:, 0]
    return d.view(T // 2, 2, G, G).amax(1).numpy()


def regions(v, G):
    """Per scene: token masks (G, G) for hide / seen / rest, the object's last visible tubelet (1_Impossible vs
    2_Possible) and the per-tubelet object mask. Object = pixels differing by > PIX (80) grey levels: the
    renders' animated sky differs between videos by up to ~50-80 levels, the object by 100-255."""
    Fr = {t: frames(v[t]) for t in ("1_Possible", "1_Impossible", "2_Possible")}
    d_hide = diff_tubelets(Fr["1_Possible"], Fr["1_Impossible"], G) > PATCH_FRAC
    d_vis = diff_tubelets(Fr["1_Impossible"], Fr["2_Possible"], G) > PATCH_FRAC
    vis = d_vis.any((1, 2))
    if not vis.any() or not d_hide[-3:].any():
        return None
    c = d_hide.sum((1, 2))
    z = np.nonzero(c == 0)[0]
    onset = int(z[-1]) + 1 if len(z) else 0  # the reveal = the final unbroken run of object differences
    last = len(vis) - 1 - int(np.argmax(vis[::-1]))
    hide = d_hide[-3:].any(0)  # where the object is revealed (present in 1_Possible, gone in 1_Impossible)
    seen = d_vis[last]
    both = torch.from_numpy((hide | seen).astype(np.float32))[None, None]
    near = F.max_pool2d(both, 3, stride=1, padding=1)[0, 0].numpy() > 0
    pre = int(c[:onset - 2].max()) if onset > 2 else None
    ok = (v["1_Possible"]["game_name"] in GAMES and v["1_Possible"]["Camera"] == "Fixed" and pre is not None
          and pre <= 1 and hide.sum() >= 2 and len(vis) - 1 - last >= 2)
    return dict(hide=hide, seen=seen, rest=~near, last=last, vis=vis, d_hide=d_hide, d_vis=d_vis, ok=ok, pre=pre)


def extract(a, dst):
    from extract import load_encoder
    from circuit_sym import SymProbe
    fd = REPO / "out" / "features" / FEATS[a.model] / "gcd"
    V = torch.load(fd / "vectors.pt", weights_only=False)
    g = unit(unit(V["glob"][:, -1]).mean(0)).cuda()
    w = torch.load(fd / "circuit_sym_dirs.pt")["w"].cuda()
    enc = load_encoder(a.model).cuda()
    pr = SymProbe(enc, {f"{R}_{d}": (g if d == "g" else w) for R in REG for d in DIRS})
    nL, H, G = len(enc.blocks), pr.H, a.res // 16
    pr.last = nL - 1
    P = G * G
    sc = collections.defaultdict(dict)
    for r in rows():
        sc[r["SceneIndex"]][r["type"]] = r
    sc = {k: v for k, v in sc.items() if len(v) == 4 and (not a.fixed_only or v["1_Possible"]["Camera"] == "Fixed")}
    todo = [k for k, v in sc.items() if not all((dst / f"{v[t]['name']}.npz").exists() for t in TY)]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} scenes -> {dst}", flush=True)
    meta = json.loads((dst / "regions.json").read_text()) if (dst / "regions.json").exists() else {}
    t0 = time.time()
    for i, k in enumerate(todo):
        v = sc[k]
        rg = regions(v, G)
        if rg is None or not rg["ok"]:
            meta[k] = None
            continue
        meta[k] = dict(last=rg["last"], n={R: int(rg[R].sum()) for R in REG}, cam=v["1_Possible"]["Camera"])
        np.savez_compressed(dst / f"regions_{k}.npz", **{R: rg[R] for R in REG}, vis=rg["vis"])
        for ty in TY:
            x = load(DATA / "Main" / v[ty]["file_name"], a.res)[None].cuda()
            Tt = x.shape[2] // 2
            out = {f"head_{R}_{d}": np.full((Tt, nL, H), np.nan, np.float32) for R in REG for d in DIRS}
            out.update({f"res_{R}_{d}": np.full(Tt, np.nan, np.float32) for R in REG for d in DIRS})
            for t in range(Tt):
                ctx = torch.arange((t + 1) * P, device="cuda")[None]
                idx = {}
                for R in REG:
                    tok = torch.nonzero(torch.from_numpy(rg[R].reshape(-1)))[:, 0].cuda() + t * P
                    for d in DIRS:
                        idx[f"{R}_{d}"] = tok
                pr.rec, pr.idx = {}, idx
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    enc(x, masks=[ctx])
                rec = pr.rec
                for key in idx:
                    if len(idx[key]) == 0:
                        continue
                    out[f"head_{key}"][t] = torch.stack([rec[("head", key, l)] for l in range(nL)]).cpu().numpy()
                    out[f"res_{key}"][t] = rec[("res", key, nL - 1)]
                pr.rec = None
            np.savez_compressed(dst / f"{v[ty]['name']}.npz", **out)
        (dst / "regions.json").write_text(json.dumps(meta, indent=1))
        print(f"scene {i + 1}/{len(todo)} {v['1_Possible']['game_name']} {v['1_Possible']['Camera']} "
              f"tokens {meta[k]['n']} ({(time.time() - t0) / (i + 1):.0f}s/scene)", flush=True)


def summarize(a, dst):
    meta = json.loads((dst / "regions.json").read_text())
    sc = collections.defaultdict(dict)
    for r in rows():
        sc[r["SceneIndex"]][r["type"]] = r
    TOP = TOPS[a.model]

    def t_(x):
        x = np.asarray(x)
        return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))
    res = {}
    print(f"{dst.name}: matched moments, 1_Impossible - 2_Possible after the object is last visible, past-only")
    for d in DIRS:
        for R in REG:
            rows_ = []
            for k, m in meta.items():
                if m is None or m["n"][R] == 0:
                    continue
                v = sc[k]
                za, zb = np.load(dst / f"{v['1_Impossible']['name']}.npz"), np.load(dst / f"{v['2_Possible']['name']}.npz")
                rg = np.load(dst / f"regions_{k}.npz")
                Tt = min(len(za[f"res_{R}_{d}"]), len(zb[f"res_{R}_{d}"]), len(rg["vis"]))
                if a.fixed_only and m["cam"] != "Fixed":
                    continue
                after = np.arange(m["last"] + 1, Tt)
                if len(after) < 2:
                    continue
                dh = za[f"head_{R}_{d}"][:Tt] - zb[f"head_{R}_{d}"][:Tt]
                dr = za[f"res_{R}_{d}"][:Tt] - zb[f"res_{R}_{d}"][:Tt]
                rows_.append(dict(cam=m["cam"], head=dh[after].mean(0), res=float(dr[after].mean())))
            if len(rows_) < 3:
                continue
            out = {}
            for cam in ("all", "Fixed", "Moving"):
                X = [q for q in rows_ if cam == "all" or q["cam"] == cam]
                if len(X) < 3:
                    continue
                th = t_([q["head"] for q in X])
                ta = np.abs(th)
                rr = [q["res"] for q in X]
                out[cam] = dict(n=len(X), res_mean=float(np.mean(rr)), res_t=float(t_(rr)),
                                top={f"L{l}h{h}": dict(t=float(th[l, h]), rank=int((ta > ta[l, h]).sum()) + 1)
                                     for l, h in TOP},
                                best=[f"L{l}h{h} {th[l, h]:+.1f}" for l, h in
                                      np.dstack(np.unravel_index(np.argsort(-ta.ravel()), ta.shape))[0][:6]])
                print(f"  dir {d} region {R:4s} {cam:6s} n={len(X):2d}: final residual {np.mean(rr):+.3f} "
                      f"(t {t_(rr):+.1f}); " + ", ".join(f"{h} t {q['t']:+.1f} (rank {q['rank']})"
                                                         for h, q in out[cam]["top"].items()))
            print(f"    top heads ({R}, {d}, all): " + ", ".join(out["all"]["best"]))
            res[f"{R}_{d}"] = out
    (dst / "summary.json").write_text(json.dumps(res, indent=1))
    print(f"-> {dst / 'summary.json'}")


def check(a, dst):
    """Draw hide (red) and seen (cyan) patches on frames of each scene: the object's last visible frame (1_Impossible),
    a hidden frame half-way to the end (1_Possible), the last frame of 1_Possible and 1_Impossible; plus the number
    of object-difference patches per tubelet (hide: 1P vs 1I, should be 0 until the reveal)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = a.res // 16
    sc = collections.defaultdict(dict)
    for r in rows():
        sc[r["SceneIndex"]][r["type"]] = r
    sc = {k: v for k, v in sc.items() if len(v) == 4 and (not a.fixed_only or v["1_Possible"]["Camera"] == "Fixed")}
    keys = sorted(sc, key=int)
    per = 6
    for p0 in range(0, len(keys), per):
        ks = keys[p0:p0 + per]
        fig, axs = plt.subplots(len(ks), 4, figsize=(10, 2.6 * len(ks)), squeeze=False)
        for row, k in zip(axs, ks):
            v = sc[k]
            rg = regions(v, G)
            name = f"{k} {v['1_Possible']['game_name']} {v['1_Possible']['Camera']}"
            if rg is None:
                print(f"{name}: no object difference found")
                for ax in row:
                    ax.axis("off")
                row[0].set_title(f"{name}: none", fontsize=7)
                continue
            Fr = {t: frames(v[t]) for t in ("1_Possible", "1_Impossible")}
            T = len(rg["vis"])
            mid = (rg["last"] + 1 + T - 3) // 2
            shots = (("1_Impossible", 2 * rg["last"], "last seen (1I)"), ("1_Possible", 2 * mid, "hidden (1P)"),
                     ("1_Possible", 2 * T - 1, "end (1P)"), ("1_Impossible", 2 * T - 1, "end (1I)"))
            for ax, (ty, f, lab) in zip(row, shots):
                img = Fr[ty][min(f, len(Fr[ty]) - 1)].astype(np.uint8)
                ax.imshow(img)
                s_ = img.shape[0] / G
                for R, col in (("hide", "red"), ("seen", "cyan")):
                    for y, x in zip(*np.nonzero(rg[R])):
                        ax.add_patch(plt.Rectangle((x * s_, y * s_), s_, s_, fill=False, ec=col, lw=0.8))
                ax.set_title(f"{lab}, tub {f // 2}", fontsize=7)
                ax.axis("off")
            row[0].text(-20, img.shape[0] / 2, name, rotation=90, va="center", ha="right", fontsize=7)
            print(f"{'OK ' if rg['ok'] else '-- '}{name}: last seen tub {rg['last']}/{T}; hide {int(rg['hide'].sum())} seen {int(rg['seen'].sum())} "
                  f"tokens; 1P-vs-1I object patches per tub: " + " ".join(str(int(x.sum())) for x in rg["d_hide"]))
        fig.tight_layout()
        fig.savefig(dst / f"check_{p0 // per:02d}.png", dpi=70)
        plt.close(fig)
    print(f"-> {dst}/check_*.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_1_vit_large_384", choices=tuple(TOPS))
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--fixed_only", action="store_true", help="extract / summarize Fixed-camera scenes only")
    ap.add_argument("--check", action="store_true", help="draw the regions on the frames (no model)")
    a = ap.parse_args()
    dst = REPO / "out" / "intphys2" / f"occluder_{a.model}_r{a.res}"
    dst.mkdir(parents=True, exist_ok=True)
    check(a, dst) if a.check else summarize(a, dst) if a.summarize else extract(a, dst)


if __name__ == "__main__":
    main()
