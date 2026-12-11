"""Do the ball-set flag heads respond on IntPhys 2 permanence? (V-JEPA 2 ViT-L, past-only)

The past-only flag circuit (flag_circuit_past.py, occlusion set) found the "a ball went behind the wall" flag
written in layers 19-23, top heads L23h4, L22h13, L23h3, L21h13, measured as each head's write projected on g
(the final-layer global flag direction, out/features/vjepa2_vit_large_r256/gcd/vectors.pt).

Here, for every IntPhys 2 Main permanence video (frames every 10th, 256 px, as in intphys2_surprise.py), for every
tubelet t: encoder on tubelets <= t only (past-only), readout = all tokens of tubelet t (no trajectory labels,
so no far/near split). Saved per video, out/intphys2/heads_vjepa2_vit_large_r256/<name>.npz:
    head  (Tt, L, H)   per-head attention write . g, mean over tubelet-t tokens   (exact, as in Probe)
    attn, mlp (Tt, L)  per-layer writes . g
    res   (Tt, L+1)    residual . g (patch embed .. final layer)
    map   (Tt, G, G)   final-layer residual . g per token
Analysis (--summarize): IntPhys 2 permanence scenes are quadruplets (checked on frames, 2026-12-01):
    1_Possible   object seen going behind, revealed present      1_Impossible  seen, revealed gone
    2_Possible   no object, revealed empty                       2_Impossible  no object, object appears
so per head (signed write . g, mean over time) and scene:
    history   = (1P + 1I - 2P - 2I) / 2     an object was seen (what the ball-set flag encodes)
    content   = (1P + 2I - 1I - 2P) / 2     an object is there at the end
    violation = (1I + 2I - 1P - 2P) / 2     impossible vs possible (the interaction)
reported as mean, t over the 60 scenes, and % of scenes with the sign of the mean.

    .venv/bin/python scripts/probe/intphys2_heads.py
    .venv/bin/python scripts/probe/intphys2_heads.py --summarize
    .venv/bin/python scripts/probe/intphys2_heads.py --model vjepa2_1_vit_large_384 --res 384
"""
import argparse
import collections
import csv
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric"), str(REPO)]
from intphys2_surprise import DATA, load  # noqa: E402

# top heads of each model's past-only circuit on the ball set (flag_circuit_past.py / circuit_sym.py, far readout)
TOPS = {"vjepa2_vit_large": ((23, 4), (22, 13), (23, 3), (21, 13)),
        "vjepa2_1_vit_large_384": ((19, 3), (13, 8), (22, 9), (10, 14))}
FEATS = {"vjepa2_vit_large": "vjepa2_vit_large_r256", "vjepa2_1_vit_large_384": "vjepa2_1_vit_large_384_r384"}
TOP = None
HK, RK, KEY_DIR = "head", "res", "g"  # --dir w switches to head_w / res_w


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def rows(split="Main"):
    return [x for x in csv.DictReader(open(DATA / split / "metadata.csv")) if x["condition"] == "permanence"]


def extract(a, dst):
    """Uses circuit_sym.SymProbe (works for both model families). 'far' slot = g (saved as head/attn/mlp/res/map),
    'wall' slot = the ball-set wall direction w from circuit_sym_dirs.pt (saved as head_w/res_w), both read at
    every token of the current tubelet."""
    from extract import load_encoder
    from circuit_sym import SymProbe
    fd = REPO / "out" / "features" / FEATS[a.model] / "gcd"
    V = torch.load(fd / "vectors.pt", weights_only=False)
    g = unit(unit(V["glob"][:, -1]).mean(0)).cuda()
    w = torch.load(fd / "circuit_sym_dirs.pt")["w"].cuda()
    enc = load_encoder(a.model).cuda()
    pr = SymProbe(enc, {"far": g, "wall": w})
    nL, H, G = len(enc.blocks), pr.H, a.res // 16
    pr.last = nL - 1
    P = G * G
    todo = [r for r in rows() if not (dst / f"{r['name']}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} videos -> {dst}", flush=True)
    t0 = time.time()
    for i, r in enumerate(todo):
        x = load(DATA / "Main" / r["file_name"], a.res)[None].cuda()
        Tt = x.shape[2] // 2
        out = dict(head=np.zeros((Tt, nL, H), np.float32), attn=np.zeros((Tt, nL), np.float32),
                   mlp=np.zeros((Tt, nL), np.float32), res=np.zeros((Tt, nL + 1), np.float32),
                   map=np.zeros((Tt, G, G), np.float16), head_w=np.zeros((Tt, nL, H), np.float32),
                   res_w=np.zeros((Tt, nL + 1), np.float32))
        for t in range(Tt):
            ctx = torch.arange((t + 1) * P, device="cuda")[None]
            cur = torch.arange(t * P, (t + 1) * P, device="cuda")
            pr.rec, pr.idx = {}, {"far": cur, "wall": cur}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                enc(x, masks=[ctx])
            rec = pr.rec
            out["head"][t] = torch.stack([rec[("head", "far", l)] for l in range(nL)]).cpu().numpy()
            out["head_w"][t] = torch.stack([rec[("head", "wall", l)] for l in range(nL)]).cpu().numpy()
            out["attn"][t] = [rec[("attn", "far", l)] for l in range(nL)]
            out["mlp"][t] = [rec[("mlp", "far", l)] for l in range(nL)]
            out["res"][t] = [rec[("res", "far", l)] for l in range(-1, nL)]
            out["res_w"][t] = [rec[("res", "wall", l)] for l in range(-1, nL)]
            last = rec["res_last"][t * P:(t + 1) * P].float() @ g
            out["map"][t] = last.view(G, G).cpu().numpy()
            pr.rec = None
        np.savez_compressed(dst / f"{r['name']}.npz", **out)
        print(f"{i + 1}/{len(todo)} {r['game_name']} {r['type']} {(time.time() - t0) / (i + 1):.0f}s/video", flush=True)


def summarize(a, dst):
    R = [r for r in rows() if (dst / f"{r['name']}.npz").exists()]
    sc = collections.defaultdict(dict)
    for r in R:
        sc[r["SceneIndex"]][r["type"]] = r
    sc = {k: v for k, v in sc.items() if len(v) == 4}
    TY = ("1_Possible", "1_Impossible", "2_Possible", "2_Impossible")
    C = {"history": (1, 1, -1, -1), "content": (1, -1, -1, 1), "violation": (-1, 1, -1, 1)}

    def contrasts(key, reduce):
        out = {c: [] for c in C}
        meta = []
        for v in sc.values():
            Z = [np.load(dst / f"{v[t]['name']}.npz")[key] for t in TY]
            T = min(len(z) for z in Z)
            m = [reduce(z[:T]) for z in Z]
            for c, w in C.items():
                out[c].append(sum(wi * mi for wi, mi in zip(w, m)) / 2)
            meta.append(v["1_Possible"])
        return {c: np.stack(x) for c, x in out.items()}, meta

    def tstat(x):
        return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))

    H, meta = contrasts(HK, lambda z: z.mean(0))  # (scenes, L, H)
    n = len(meta)
    print(f"{n} complete quadruplets ({dst.name}, past-only, head write . {KEY_DIR}, mean over time)")
    for c in C:
        x = H[c]
        t = tstat(x)
        print(f"\n{c}:")
        for l, h in TOP:
            rank = int((np.abs(t) > abs(t[l, h])).sum()) + 1
            pos = np.mean(np.sign(x[:, l, h]) == np.sign(x[:, l, h].mean())) * 100
            print(f"  L{l}h{h}: mean {x[:, l, h].mean():+.3f}  t {t[l, h]:+5.1f}  (|t| rank {rank}/{t.size})  sign-consistent {pos:3.0f}%")
        order = np.dstack(np.unravel_index(np.argsort(-np.abs(t).ravel()), t.shape))[0][:8]
        print("  top |t|: " + ", ".join(f"L{l}h{h} {t[l, h]:+.1f}" for l, h in order))
        for cam in ("Fixed", "Moving"):
            k = np.array([m["Camera"] == cam for m in meta])
            tc = tstat(x[k])
            print(f"  {cam:6s} ({k.sum()} scenes): " + ", ".join(f"L{l}h{h} t {tc[l, h]:+.1f}" for l, h in TOP))
    Rz, _ = contrasts(RK, lambda z: z.mean(0))  # (scenes, L+1)
    print("\nresidual . g by layer (0,3,...,24), t over scenes:")
    for c in C:
        print(f"  {c:9s} " + " ".join(f"{v:+5.1f}" for v in tstat(Rz[c])[::3]))
    Rl, _ = contrasts(RK, lambda z: np.array([z[i, -1].mean() for i in np.array_split(np.arange(len(z)), 8)]))
    print("\nfinal-layer residual . g over time (8 equal bins of each video), mean (t) over scenes:")
    for c in C:
        x = Rl[c]
        print(f"  {c:9s} " + " ".join(f"{m:+5.2f} ({tt:+4.1f})" for m, tt in zip(x.mean(0), tstat(x))))
    matched(sc, dst)
    H8, _ = contrasts(HK, lambda z: np.stack([z[i].mean(0) for i in np.array_split(np.arange(len(z)), 8)]))
    print("\nflag heads, history contrast over time (8 bins), t over scenes:")
    for l, h in TOP:
        print(f"  L{l}h{h}: " + " ".join(f"{v:+4.1f}" for v in tstat(H8["history"][:, :, l, h])))


def matched(sc, dst):
    """1_Impossible vs 2_Possible at tubelets after the object's last visible pixels (pixel-matched): the
    IntPhys 2 analogue of vanish vs empty. Visibility from raw frames: a tubelet is matched when < 0.5% of
    16-px patches differ by > 15 grey levels (mp4 noise is ~2-10)."""
    from decord import VideoReader, cpu

    def frames(r):
        vr = VideoReader(str(DATA / "Main" / r["file_name"]), ctx=cpu(0))
        return vr.get_batch(np.arange(0, len(vr), 10)).asnumpy().astype(np.int16)
    rows_ = []
    for v in sc.values():
        A, B = frames(v["1_Impossible"]), frames(v["2_Possible"])
        T = min(len(A), len(B)) // 2 * 2
        S = A.shape[1] // 16
        d = np.abs(A[:T] - B[:T]).max(-1).reshape(T // 2, 2, S, 16, S, 16).mean((3, 5)).max(1)
        frac = (d > 15).mean((1, 2))
        za, zb = np.load(dst / f"{v['1_Impossible']['name']}.npz"), np.load(dst / f"{v['2_Possible']['name']}.npz")
        Tt = min(len(za["head"]), len(zb["head"]), len(frac))
        vis = frac[:Tt] > 0.005
        if not vis.any():
            continue
        first, last = int(np.argmax(vis)), Tt - 1 - int(np.argmax(vis[::-1]))
        after, before = np.arange(last + 1, Tt), np.arange(first)
        if len(after) < 2:
            continue
        dh, dr = za[HK][:Tt] - zb[HK][:Tt], za[RK][:Tt, -1] - zb[RK][:Tt, -1]
        rows_.append(dict(cam=v["1_Possible"]["Camera"], after=dh[after].mean(0), r_after=dr[after].mean(),
                          before=dh[before].mean(0) if len(before) else None,
                          r_before=dr[before].mean() if len(before) else None, frac=frac[after].mean()))

    def t_(x):
        x = np.asarray(x)
        return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))
    print(f"\nmatched moments, 1_Impossible - 2_Possible after the object is last visible: {len(rows_)} scenes "
          f"(patches differing there {np.mean([r['frac'] for r in rows_]):.4f})")
    for k in ("before", "after"):
        X = [r[k] for r in rows_ if r[k] is not None]
        tt = t_(X)
        ta = np.abs(tt)
        rr = [r["r_" + k] for r in rows_ if r[k] is not None]
        print(f"  {k:6s} (n={len(X)}): " + ", ".join(f"L{l}h{h} t {tt[l, h]:+.1f} (rank {int((ta > ta[l, h]).sum()) + 1})" for l, h in TOP)
              + f"; final residual . g {np.mean(rr):+.2f} (t {t_(rr):+.1f})")
        o = np.dstack(np.unravel_index(np.argsort(-ta.ravel()), ta.shape))[0][:6]
        print("    top: " + ", ".join(f"L{l}h{h} {tt[l, h]:+.1f}" for l, h in o))
    for cam in ("Fixed", "Moving"):
        X = [r["after"] for r in rows_ if r["cam"] == cam]
        if len(X) > 2:
            tt = t_(X)
            print(f"  after, {cam} (n={len(X)}): " + ", ".join(f"L{l}h{h} {tt[l, h]:+.1f}" for l, h in TOP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large", choices=tuple(TOPS))
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--dir", default="g", choices=("g", "w"), help="summarize along g or the wall direction w (2.1 run only)")
    a = ap.parse_args()
    global TOP, HK, RK, KEY_DIR
    TOP = TOPS[a.model]
    if a.dir == "w":
        HK, RK, KEY_DIR = "head_w", "res_w", "w (wall direction)"
    dst = REPO / "out" / "intphys2" / f"heads_{a.model}_r{a.res}"
    dst.mkdir(parents=True, exist_ok=True)
    summarize(a, dst) if a.summarize else extract(a, dst)


if __name__ == "__main__":
    main()
