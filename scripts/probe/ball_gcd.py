"""What do all ball-containing scenes share? Layerwise "greatest common denominator" of the ball's effect.

Uses the matched pair reappear vs. empty: identical pixels except the ball, so d = h_reappear - h_empty
is the ball's whole effect at a token. Each layer's d is split into
  local  : d at the ball's own patch (the patch holding its centre) in tubelets where it is fully visible,
           minus the scene's global component (below), so what is specific to "ball here"
  global : mean d over far-background tokens (>= 1 patch from the trajectory), the clip-wide shift

and for each we ask how much is shared across scenes:
  consistency  ||mean_s u_s||, u_s = the scene's unit-normalised mean vector. 1 = every scene points the
               same way, ~1/sqrt(S) = no shared direction (chance level reported alongside, from
               per-scene random rotations of the same vectors)
  split-half   cosine between the shared directions of two random halves of the scenes (reproducibility)
  rank         SVD of the per-scene vectors: variance explained by the top components (one shared
               direction vs. a small family vs. none)
  channels     per channel, sign agreement across scenes and t = mean / (sd / sqrt S); channels with
               the same sign in >= 95% of scenes are "GCD units"
  carry        cosine of the shared direction at layer l with the one at l+1 (same residual basis), to
               see where a code is born and whether later layers carry it

Hidden-frame readout (the permanence question, for later): d from vanish - empty (past only) at the
hidden trajectory's patch, projected on the local and global shared directions, vs. the same projection
at far-background tokens in the same tubelets.

    .venv/bin/python scripts/probe/ball_gcd.py out/features/vjepa2_1_vit_large_384_r384
"""
import argparse
import json
import pathlib

import numpy as np
import torch


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def scene_vectors(rec):
    """Per-layer vectors for one scene: local (L+1, D), global (L+1, D), hidden past-only (L+1, D) or None."""
    sel, kind = rec["sel"], rec["sel_kind"]
    lab, fl, meta = rec["labels"], rec["frame_labels"], rec["meta"]
    Tt, G = lab["obj_mask"].shape[:2]
    pos = {int(t): j for j, t in enumerate(sel)}
    vp = fl["visible_px"]["reappear"].float()
    full = vp >= 0.9 * vp.max()
    tub_vis = full[: Tt * 2].view(Tt, 2).all(1)  # ball fully visible in both frames of the tubelet
    flat = lambda t, rc: int(t * G * G + rc[0] * G + rc[1])
    d_re = rec["feats"]["reappear"].float() - rec["feats"]["empty"].float()
    d_va = rec["feats"]["vanish"].float() - rec["feats"]["empty"].float()
    bg = torch.nonzero(kind == 1)[:, 0]
    bg_t = sel[bg] // (G * G)
    g = d_re[:, bg].mean(1)  # (L+1, D)
    he = rec["feats"]["empty"][:, bg].float()
    mom = (he.sum(1), (he ** 2).sum(1), len(bg))  # running moments for per-channel scale

    core = [pos[flat(t, lab["obj_patch"][t])] for t in range(Tt) if tub_vis[t] and flat(t, lab["obj_patch"][t]) in pos]
    loc = d_re[:, core].mean(1) - g if core else None

    hid_t = [t for t in range(Tt) if lab["hidden"][t] and flat(t, lab["obj_patch"][t]) in pos]
    hid = None
    if hid_t:
        hj = [pos[flat(t, lab["obj_patch"][t])] for t in hid_t]
        bj = bg[torch.isin(bg_t, torch.tensor(hid_t))]
        hid = dict(traj=d_va[:, hj].mean(1), bg=d_va[:, bj].mean(1) if len(bj) else None, n=len(hid_t))
    return dict(local=loc, glob=g, hidden=hid, n_core=len(core), meta=meta, mom=mom)


def shared(V, rng, n_null=200):
    """V: (S, D) per-scene vectors at one layer. Shared-direction statistics."""
    S, D = V.shape
    U = unit(V)
    m = U.mean(0)
    cons = float(m.norm())
    # chance: same vector norms, random directions
    null = []
    for _ in range(n_null):
        R = unit(torch.from_numpy(rng.standard_normal((S, D))).float())
        null.append(float(R.mean(0).norm()))
    perm = rng.permutation(S)
    a, b = perm[: S // 2], perm[S // 2:]
    half = float(torch.dot(unit(U[a].mean(0)), unit(U[b].mean(0))))
    sv = torch.linalg.svdvals(U)
    ev = (sv ** 2) / (sv ** 2).sum()
    sign = (torch.sign(V) == torch.sign(V.mean(0))).float().mean(0)  # agreement with the mean sign
    t = V.mean(0) / (V.std(0) / np.sqrt(S)).clamp_min(1e-8)
    gcd = torch.nonzero(sign >= 0.95)[:, 0]
    null_units = []
    for _ in range(50):
        F = V * torch.from_numpy(rng.choice([-1.0, 1.0], size=(S, 1))).float()
        ag = (torch.sign(F) == torch.sign(F.mean(0))).float().mean(0)
        null_units.append(int((ag >= 0.95).sum()))
    sq = (V ** 2).mean(0)
    top_share = float(torch.sort(sq, descending=True).values[:5].sum() / sq.sum())
    order = gcd[torch.argsort(t[gcd].abs(), descending=True)]
    return dict(consistency=cons, chance=float(np.mean(null)), chance95=float(np.quantile(null, 0.95)),
                split_half=half, ev_top=[round(float(e), 4) for e in ev[:5]],
                n_gcd_units=int(len(gcd)), null_units95=int(np.quantile(null_units, 0.95)),
                top5_channel_share=round(top_share, 3), gcd_units=[int(c) for c in order[:20]],
                gcd_t=[round(float(t[c]), 2) for c in order[:20]],
                direction=unit(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--out", default=None, help="default: <feat_dir>/gcd")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    out = pathlib.Path(args.out or fd / "gcd")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = sorted(fd.glob("[0-9][0-9][0-9][0-9].pt"))
    rows = []
    for f in files:
        rows.append(scene_vectors(torch.load(f, weights_only=False, map_location="cpu")))
        print(f"loaded {f.name}", end="\r", flush=True)
    rows_l = [r for r in rows if r["local"] is not None]
    print(f"\n{len(rows)} scenes, {len(rows_l)} with fully visible core tokens")
    L1 = rows[0]["glob"].shape[0]
    LOC = torch.stack([r["local"] for r in rows_l])   # (S, L+1, D)
    GLO = torch.stack([r["glob"] for r in rows])

    n = sum(r["mom"][2] for r in rows)
    mu = sum(r["mom"][0] for r in rows) / n
    sd = (sum(r["mom"][1] for r in rows) / n - mu ** 2).clamp_min(1e-8).sqrt()  # (L+1, D)
    all_res = {}
    for scale in ("raw", "std"):
        div = sd if scale == "std" else torch.ones_like(sd)
        all_res[scale] = analyse(rows, LOC / div[None], GLO / div[None], L1, rng, div)
        report(all_res[scale][0], scale)
    torch.save(dict(dirs={k: v[1] for k, v in all_res.items()}, local=LOC, glob=GLO, channel_sd=sd,
                    meta=[r["meta"] for r in rows]), out / "vectors.pt")
    (out / "summary.json").write_text(json.dumps({k: v[0] for k, v in all_res.items()}, indent=1))
    print(f"-> {out}/summary.json, vectors.pt")


def analyse(rows, LOC, GLO, L1, rng, div):
    res, dirs = dict(n_scenes=len(rows), layers=[]), dict(local=[], glob=[])
    for l in range(L1):
        st = {}
        for name, V in (("local", LOC[:, l]), ("glob", GLO[:, l])):
            if l == 0 and name == "glob":  # background pixels identical: d = 0 exactly
                st[name] = None
                dirs[name].append(None)
                continue
            s = shared(V, rng)
            dirs[name].append(s.pop("direction"))
            s["mean_norm"] = round(float(V.norm(dim=-1).mean()), 4)
            st[name] = s
        if dirs["local"][l] is not None and dirs["glob"][l] is not None:
            st["cos_local_glob"] = round(float(torch.dot(dirs["local"][l], dirs["glob"][l])), 4)
        res["layers"].append(dict(layer=l, **st))
    for name in dirs:
        carry = [None] + [round(float(torch.dot(dirs[name][l - 1], dirs[name][l])), 4)
                          if dirs[name][l - 1] is not None and dirs[name][l] is not None else None
                          for l in range(1, L1)]
        for l in range(L1):
            if res["layers"][l][name] is not None:
                res["layers"][l][name]["carry_from_prev"] = carry[l]

    # hidden-frame readout on the shared directions (past-only difference)
    hid = []
    for l in range(L1):
        if dirs["local"][l] is None or dirs["glob"][l] is None:
            hid.append(None)
            continue
        tr = [r["hidden"] for r in rows if r["hidden"] is not None and r["hidden"]["bg"] is not None]
        pt = torch.tensor([float(torch.dot(h["traj"][l] / div[l], dirs["local"][l])) for h in tr])
        pb = torch.tensor([float(torch.dot(h["bg"][l] / div[l], dirs["local"][l])) for h in tr])
        gt = torch.tensor([float(torch.dot(h["traj"][l] / div[l], dirs["glob"][l])) for h in tr])
        gb = torch.tensor([float(torch.dot(h["bg"][l] / div[l], dirs["glob"][l])) for h in tr])
        dif = pt - pb
        hid.append(dict(layer=l, n=len(tr), local_traj=round(float(pt.mean()), 4), local_bg=round(float(pb.mean()), 4),
                        local_diff_t=round(float(dif.mean() / (dif.std() / np.sqrt(len(dif)))), 2),
                        glob_traj=round(float(gt.mean()), 4), glob_bg=round(float(gb.mean()), 4)))
    res["hidden_readout"] = hid
    return res, dirs


def report(res, scale):
    print(f"\n== {scale} ==  cons(chance95) split-half ev1 units(null95) top5share carry")
    print(f"{'L':>3} | {'local: cons (chance) half ev1 units carry':<46} | {'global: cons half ev1 units carry':<40} | cos(l,g)")
    for r in res["layers"]:
        lo, gl = r["local"], r["glob"]
        f = lambda s: (f"{s['consistency']:.3f}({s['chance95']:.3f}) {s['split_half']:+.2f} {s['ev_top'][0]:.2f} "
                       f"{s['n_gcd_units']:4d}({s['null_units95']:3d}) {s['top5_channel_share']:.2f} "
                       f"{s['carry_from_prev'] if s['carry_from_prev'] is not None else '':>6}") if s else "-"
        print(f"{r['layer']:3d} | {f(lo):<52} | {f(gl):<52} | {r.get('cos_local_glob', '')}")


if __name__ == "__main__":
    main()
