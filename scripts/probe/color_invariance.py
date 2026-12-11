"""Does the shared object direction (ball_gcd.py) survive changes of colour, and does it track the object?

Ball hue is uniform on [0, 1) (saturation 0.85, value 0.9), so scenes are split into hue bins and every
direction used on a bin is estimated from the OTHER bins only.

  A  cross-hue transfer   cos(u_s, direction from other hue bins) vs. cos(u_s, same-bin direction from the
                          same number of scenes). Equal = the direction does not care about hue.
  B  strength vs. colour  projection of each scene's local vector on the held-out direction, regressed on
                          hue (cos, sin) and on luminance; R^2 near 0 = same strength for every colour
  C  where hue lives      ridge decoding of hue (cos 2pi h, sin 2pi h) from the local vector's component
                          orthogonal to the direction, vs. from its projection on it (5-fold CV R^2)
  D  tracking             per fully visible tubelet, score every stored token by its projection on the
                          held-out direction and check whether the top token is the object's patch
                          (within 1 patch). Two versions: the matched difference h_reappear - h_empty, and a
                          single video (h_reappear alone, no twin). Chance = same with random directions.

    .venv/bin/python scripts/probe/color_invariance.py out/features/vjepa2_1_vit_large_384_r384
"""
import argparse
import colorsys
import json
import pathlib

import numpy as np
import torch

LAYERS_D = (0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24)


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def luminance(h):
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.9)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def r2_cv(X, Y, rng, k=5, lams=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)):
    """Ridge with lambda chosen by inner CV; returns outer-CV R^2 (pooled over outputs)."""
    X, Y = X.double(), Y.double()
    idx = rng.permutation(len(X))
    folds = np.array_split(idx, k)
    pred = torch.zeros_like(Y)
    for f in folds:
        tr = np.setdiff1d(idx, f)
        best, bl = None, None
        for lam in lams:  # inner split: half of train
            a, b = tr[: len(tr) // 2], tr[len(tr) // 2:]
            e = ((fit(X[a], Y[a], lam)(X[b]) - Y[b]) ** 2).mean()
            if best is None or e < best:
                best, bl = e, lam
        pred[f] = fit(X[tr], Y[tr], bl)(X[f])
    return float(1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def fit(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    W = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(X.shape[1], dtype=X.dtype), Xc.T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_tracking", action="store_true")
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    rng = np.random.default_rng(args.seed)
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    sd, LOC, metas = V["channel_sd"], V["local"], V["meta"]
    LOC = LOC / sd[None]  # standardised, as in ball_gcd "std"
    S, L1, D = LOC.shape
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    lum = np.array([luminance(h) for h in hue])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    print(f"{S} scenes; per hue bin: {np.bincount(hbin).tolist()}; luminance {lum.min():.2f}-{lum.max():.2f}")
    U = unit(LOC)

    def heldout_dir(l, b):
        return unit(U[hbin != b, l].mean(0))

    res = dict(layers=[])
    print(f"\n{'L':>3} | A cross-hue  same-hue  worst-bin | B R2(hue) R2(lum) | C hue R2: orth  proj")
    for l in range(L1):
        cross, same, worst, proj = [], [], [], np.zeros(S)
        for b in range(args.bins):
            ib, io = np.flatnonzero(hbin == b), np.flatnonzero(hbin != b)
            dct = heldout_dir(l, b)
            c = (U[ib, l] @ dct).numpy()
            cross += c.tolist()
            worst.append(c.mean())
            proj[ib] = (LOC[ib, l] @ dct).numpy()
            for s in ib:  # same-hue reference with as many scenes as the bin minus one
                others = ib[ib != s]
                same.append(float(U[s, l] @ unit(U[others, l].mean(0))))
            # matched-size cross reference so A compares like with like
        cross_n = []
        for b in range(args.bins):
            ib, io = np.flatnonzero(hbin == b), np.flatnonzero(hbin != b)
            for s in ib:
                pick = rng.choice(io, size=len(ib) - 1, replace=False)
                cross_n.append(float(U[s, l] @ unit(U[pick, l].mean(0))))
        hue_xy = np.stack([np.cos(2 * np.pi * hue), np.sin(2 * np.pi * hue)], 1)
        B_hue = r2_cv(torch.from_numpy(hue_xy), torch.from_numpy(proj[:, None]), rng)
        B_lum = r2_cv(torch.from_numpy(lum[:, None]), torch.from_numpy(proj[:, None]), rng)
        dglob = unit(U[:, l].mean(0))  # for C: all-scene direction is fine (it is removed, not tested)
        orth = LOC[:, l] - (LOC[:, l] @ dglob)[:, None] * dglob[None]
        C_orth = r2_cv(orth, torch.from_numpy(hue_xy), rng)
        C_proj = r2_cv((LOC[:, l] @ dglob)[:, None], torch.from_numpy(hue_xy), rng)
        row = dict(layer=l, cross=float(np.mean(cross_n)), same=float(np.mean(same)), cross_all=float(np.mean(cross)),
                   worst_bin=float(np.min(worst)), B_r2_hue=B_hue, B_r2_lum=B_lum, C_r2_orth=C_orth, C_r2_proj=C_proj,
                   proj_cv=float(proj.std() / abs(proj.mean())))
        res["layers"].append(row)
        print(f"{l:3d} |   {row['cross']:.3f}     {row['same']:.3f}     {row['worst_bin']:.3f}  |  "
              f"{B_hue:+.2f}    {B_lum:+.2f}  |         {C_orth:+.2f}  {C_proj:+.2f}")

    if not args.skip_tracking:
        res["tracking"] = tracking(fd, metas, hbin, U, sd, args.bins, rng)
    (fd / "gcd" / "color_invariance.json").write_text(json.dumps(res, indent=1))
    print(f"-> {fd}/gcd/color_invariance.json")


def tracking(fd, metas, hbin, U, sd, bins, rng, n_rand=8):
    D = U.shape[-1]
    dirs = {(l, b): unit(U[hbin != b, l].mean(0)) for l in LAYERS_D for b in range(bins)}
    rand = unit(torch.from_numpy(rng.standard_normal((n_rand, D))).float())
    hits = {(l, m): [] for l in LAYERS_D for m in ("diff", "single", "diff_rand", "single_rand")}
    for si, meta in enumerate(metas):
        r = torch.load(fd / f"{meta['id']:04d}.pt", weights_only=False)
        sel, lab = r["sel"], r["labels"]
        Tt, G = lab["obj_mask"].shape[:2]
        tt, rr, cc = sel // (G * G), (sel // G) % G, sel % G
        vp = r["frame_labels"]["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        hre, hem = r["feats"]["reappear"].float(), r["feats"]["empty"].float()
        for l in LAYERS_D:
            xd = (hre[l] - hem[l]) / sd[l]
            xs = hre[l] / sd[l]
            for m, X, dd in (("diff", xd, dirs[(l, hbin[si])]), ("single", xs, dirs[(l, hbin[si])])):
                sc = X @ dd
                scr = X @ rand.T  # (n_sel, n_rand)
                for t in torch.nonzero(vis)[:, 0].tolist():
                    j = torch.nonzero(tt == t)[:, 0]
                    if len(j) < 2:
                        continue
                    pr, pc = lab["obj_patch"][t]
                    ok = lambda k: max(abs(int(rr[k]) - int(pr)), abs(int(cc[k]) - int(pc))) <= 1
                    hits[(l, m)].append(ok(j[sc[j].argmax()]))
                    # random directions: either sign counts (a random axis has no preferred sign)
                    hits[(l, m + "_rand")].append(np.mean([ok(j[(s * scr[j, q]).argmax()])
                                                           for q in range(len(rand)) for s in (1, -1)]))
        print(f"tracking: scene {si + 1}/{len(metas)}", end="\r", flush=True)
    out = []
    print(f"\ntop token = object's patch (+-1), fully visible tubelets, held-out-hue direction")
    print(f"{'L':>3} | matched diff (random dir) | single video (random dir)")
    for l in LAYERS_D:
        row = {m: float(np.mean(hits[(l, m)])) for m in ("diff", "diff_rand", "single", "single_rand")}
        out.append(dict(layer=l, **row))
        print(f"{l:3d} |   {row['diff']:.3f}  ({row['diff_rand']:.3f})        |   {row['single']:.3f}  ({row['single_rand']:.3f})")
    return out


if __name__ == "__main__":
    main()
