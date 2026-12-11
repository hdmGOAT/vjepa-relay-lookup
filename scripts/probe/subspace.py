"""Step 1 of locating the object code: factor the ball's per-token difference into components and label them.

Per token on the object (patches its disc overlaps, fully visible tubelets) we take
    d = h_reappear - h_empty - g        (g = the scene's clip-wide shift, mean d over far background)
pool over all scenes, and run PCA (raw residual space: the space the model adds and reads in).
Every component's scores are then explained by the factors we know (5-fold CV R^2, linear):
    hue (cos, sin), luminance, patch offset from the object's centre (dr, dc in patches, |offset|),
    disc coverage of the patch, image position (col, row), signed velocity, tubelet index,
and split into between-scene vs within-scene variance (does it vary per object or per token?).

Also writes, per hue bin, the top-K basis estimated WITHOUT that bin, for the ablation-curve run
(perturb.py --subspace), so no test scene's colour is used to find the subspace it is tested on.

    .venv/bin/python scripts/probe/subspace.py out/features/vjepa2_1_vit_large_384_r384
"""
import argparse
import colorsys
import json
import pathlib

import numpy as np
import torch

FACTORS = ("hue", "lum", "offset", "coverage", "img_pos", "velocity", "time")


def r2_cv(X, y, k=5, lam=1e-3, seed=0):
    X = np.column_stack([X, np.ones(len(X))])
    idx = np.random.default_rng(seed).permutation(len(X))
    pred = np.zeros_like(y)
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        A = X[tr]
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        pred[f] = X[f] @ w
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--layers", default="4,8,12,16,20,24")
    ap.add_argument("--n_comp", type=int, default=64)
    ap.add_argument("--K", type=int, default=32, help="basis size saved for the ablation curve")
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--bases_only", action="store_true", help="skip labelling; just write held-out bases")
    args = ap.parse_args()
    layers = list(range(25)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    fd = pathlib.Path(args.feat_dir)
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    metas = V["meta"]

    X = {l: [] for l in layers}
    lab = {k: [] for k in ("scene", "hue", "lum", "dr", "dc", "cov", "col", "row", "vel", "t")}
    for si, m in enumerate(metas):
        r = torch.load(fd / f"{m['id']:04d}.pt", weights_only=False)
        sel, kind, L, fl = r["sel"], r["sel_kind"], r["labels"], r["frame_labels"]
        Tt, G = L["obj_mask"].shape[:2]
        p = json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]
        vp = fl["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        tt, rr, cc = sel // (G * G), (sel // G) % G, sel % G
        on = torch.tensor([bool(L["obj_mask"][t, r_, c_]) and bool(vis[t]) for t, r_, c_ in zip(tt, rr, cc)])
        j = torch.nonzero(on & (kind == 0))[:, 0]
        bg = torch.nonzero(kind == 1)[:, 0]
        d = r["feats"]["reappear"].float() - r["feats"]["empty"].float()
        last = 2 * tt[j] + 1  # last frame of each token's tubelet (0-based)
        cen = fl["centre_px"][last].float()   # (n, 2) col,row at render res
        rad = fl["radius_px"][last].float()
        pc, pr = (cc[j].float() + 0.5) * 16, (rr[j].float() + 0.5) * 16
        dist = torch.hypot(pc - cen[:, 0], pr - cen[:, 1])
        for l in layers:
            X[l].append((d[l, j] - d[l, bg].mean(0)).half())
        n = len(j)
        r_, g_, b_ = colorsys.hsv_to_rgb(p["hue"], 0.85, 0.9)
        lab["scene"] += [si] * n
        lab["hue"] += [p["hue"]] * n
        lab["lum"] += [0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_] * n
        lab["dr"] += ((pr - cen[:, 1]) / 16).tolist()
        lab["dc"] += ((pc - cen[:, 0]) / 16).tolist()
        lab["cov"] += (1 - (dist / (rad + 8)).clamp(0, 1)).tolist()  # crude: 1 at centre, 0 at disc edge + half patch
        lab["col"] += (cen[:, 0] / 16).tolist()
        lab["row"] += (cen[:, 1] / 16).tolist()
        lab["vel"] += [p["direction"] * p["speed"]] * n
        lab["t"] += tt[j].tolist()
        print(f"loaded {si + 1}/{len(metas)}", end="\r", flush=True)
    lab = {k: np.asarray(v, dtype=float) for k, v in lab.items()}
    scene = lab["scene"].astype(int)
    hue = lab["hue"]
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    fac = dict(hue=np.column_stack([np.cos(2 * np.pi * hue), np.sin(2 * np.pi * hue)]), lum=lab["lum"][:, None],
               offset=np.column_stack([lab["dr"], lab["dc"], np.hypot(lab["dr"], lab["dc"])]),
               coverage=lab["cov"][:, None], img_pos=np.column_stack([lab["col"], lab["row"]]),
               velocity=np.column_stack([lab["vel"], np.sign(lab["vel"])]), time=lab["t"][:, None])
    print(f"\n{len(scene)} object tokens from {len(metas)} scenes")

    res, bases = dict(n_tokens=len(scene), layers={}), {}
    for l in layers:
        Xl = torch.cat(X[l]).float()

        mu = Xl.mean(0)
        # the mean itself is the shared direction (ball_gcd); PCA on the centred tokens finds what varies
        U, S, Vt = torch.linalg.svd(Xl - mu, full_matrices=False)
        ev = (S ** 2) / (S ** 2).sum()
        tot = float((Xl ** 2).sum(1).mean())
        mean_share = float((mu ** 2).sum() / tot)
        comps = []
        for k in range(0 if args.bases_only else args.n_comp):
            z = ((Xl - mu) @ Vt[k]).numpy()
            sm = np.bincount(scene, weights=z) / np.bincount(scene)
            between = float(np.var(sm[scene]) / np.var(z))
            r2 = {f: round(r2_cv(fac[f], z), 3) for f in FACTORS}
            r2["all"] = round(r2_cv(np.column_stack([fac[f] for f in FACTORS]), z), 3)
            comps.append(dict(k=k, ev=round(float(ev[k]), 4), between_scene=round(between, 3), r2=r2,
                              cos_mean=round(float(torch.dot(Vt[k], mu / mu.norm())), 3)))
        res["layers"][l] = dict(mean_share=round(mean_share, 3), ev_cum=[round(float(e), 3) for e in ev.cumsum(0)[:args.n_comp]],
                                comps=comps)
        # held-out-hue bases: [mean direction, top K-1 PCs] orthonormalised
        for b in range(args.bins):
            m = torch.from_numpy(hbin != b)
            Xb = Xl[m]
            mb = Xb.mean(0)
            _, _, Vb = torch.linalg.svd(Xb - mb, full_matrices=False)
            Q, _ = torch.linalg.qr(torch.cat([(mb / mb.norm())[:, None], Vb[: args.K - 1].T], 1))
            bases[(l, b)] = Q.half()
        X[l] = None  # free memory
        if not args.bases_only:
            print_layer(l, res["layers"][l])
    out = fd / "gcd"
    name = "subspace_bases_all.pt" if args.bases_only else "subspace_bases.pt"
    torch.save(dict(bases=bases, layers=layers, K=args.K, bins=args.bins), out / name)
    if not args.bases_only:
        (out / "subspace.json").write_text(json.dumps(res, indent=1))
    print(f"-> {out}/{name}")


def print_layer(l, r):
    print(f"\n== layer {l}: mean direction = {r['mean_share']:.0%} of the object tokens' squared difference; "
          f"PCs on the rest: cum. var {r['ev_cum'][0]:.2f} (1) {r['ev_cum'][3]:.2f} (4) {r['ev_cum'][15]:.2f} (16) {r['ev_cum'][63]:.2f} (64)")
    print(f"  k   ev   between |  " + "  ".join(f"{f[:6]:>6}" for f in FACTORS) + "     all")
    for c in r["comps"][:12]:
        print(f" {c['k']:2d} {c['ev']:.3f}  {c['between_scene']:.2f}   |  " +
              "  ".join(f"{c['r2'][f]:6.2f}" for f in FACTORS) + f"  {c['r2']['all']:6.2f}")


if __name__ == "__main__":
    main()
