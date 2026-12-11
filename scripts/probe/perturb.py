"""Causal tests of the shared object direction inside the encoder (ball_gcd.py / color_invariance.py).

At one layer l we edit the residual stream (output of block l) and read out every later layer.
Directions are in raw residual space, estimated from scenes in the OTHER hue bins (no leakage).
  w_l  local object direction, g_l global (clip-wide) direction, c_l = mean projection of the empty video
  ("no object" baseline, per scene)

Conditions (reappear video unless noted)
  abl_local     every token's component along w_l replaced by the empty twin's at the same token
                (directional patching: removes the ball's contribution along w only)
  abl_global    same with g_l
  abl_rand      same with random unit directions (mean over --n_rand)
  abl_*_all     the same edit at every layer from l to the last (defeats self-repair); both = w and g
  noise         add, per token, a random vector with the same norm as abl_local's edit (size control)
  inj_local     EMPTY video: at the object's tokens in visible tubelets add (p_re - c_l) w_l, the ball's own
                projection, i.e. only the direction component of the real ball
  inj_rand      EMPTY video: same per-token magnitudes along a random direction
  patch_full    EMPTY video: copy the reappear video's whole residual vector at those tokens (upper bound)
  dmg_local     EMPTY video, every token's projection on w_l set to the scene mean c_l (how much a crude
                mean-ablation perturbs a scene with no object)

Readouts at each later layer l' (B = object tokens in visible tubelets, F = far background):
  ball_eff   mean_B ||h - h_empty|| / mean_B ||h_reappear - h_empty||   (1 = full ball effect, 0 = none)
  bg_eff     same over F (the clip-wide "object present" effect)
  dir        mean_B (h.w_l' - c_l') / mean_B (h_re.w_l' - c_l')       (self-repair of the direction)
  loc_dir    arg-max over the whole frame of h.w_l' within 1 patch of the object (visible tubelets)
  loc_any    arg-max of ||h - h_empty|| within 1 patch (object information in any form, at its place)
  orth_cos   cos(h - h_empty, h_re - h_empty) on B after removing w_l' from both (did the rest of the
             ball's representation get built / survive?)
  dmg        mean ||h - h_empty|| / mean ||h_empty|| over all tokens (for dmg_local)

    .venv/bin/python scripts/probe/perturb.py out/features/vjepa2_1_vit_large_384_r384 --per_bin 3
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract import load_encoder  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

LAYERS = (2, 4, 8, 12, 16)


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


class Editor:
    """Hooks on patch_embed + blocks: records every layer's output and applies an edit at one layer."""

    def __init__(self, enc):
        self.fns, self.out = None, []
        enc.patch_embed.register_forward_hook(self._hook(0))
        for i, b in enumerate(enc.blocks):
            b.register_forward_hook(self._hook(i + 1))

    def _hook(self, l):
        def h(m, i, o):
            x = o[0] if isinstance(o, tuple) else o
            if self.fns and l in self.fns:
                x = self.fns[l](x[0].float()).to(x.dtype)[None]
            self.out.append(x[0])
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        return h

    def run(self, enc, video, layer=None, fn=None, fns=None):
        """fn edits one layer; fns = {layer: fn} edits several."""
        self.fns, self.out = (fns if fns is not None else ({layer: fn} if fn is not None else None)), []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            enc(video)
        return torch.stack(self.out).half()


def set_proj(x, w, c, rows=None):
    """Set the projection on unit w to c (all tokens, or only `rows`)."""
    p = x @ w
    delta = (c - p)[:, None] * w[None]
    if rows is not None:
        m = torch.zeros(len(x), 1, device=x.device)
        m[rows] = 1
        delta = delta * m
    return x + delta


def patch_dir(x, w, ref):
    """Replace each token's component along unit w with the reference (empty twin's) component."""
    return x + ((ref @ w) - (x @ w))[:, None] * w[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--n_rand", type=int, default=2)
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    rng = np.random.default_rng(args.seed)
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    LOC, GLO, metas = V["local"], V["glob"], V["meta"]  # raw space
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(args.bins)])
    L1, D = LOC.shape[1], LOC.shape[2]
    W = {b: unit(unit(LOC[hbin != b]).mean(0)).cuda() for b in range(args.bins)}  # (L1, D)
    Gd = {b: unit(unit(GLO[hbin != b]).mean(0)).cuda() for b in range(args.bins)}
    R = unit(torch.from_numpy(rng.standard_normal((args.n_rand, L1, D))).float()).cuda()

    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    enc = load_encoder(cfg["model"]).cuda()
    ed = Editor(enc)
    acc = {}  # (cond, l, l', metric) -> list

    def add(cond, l, lp, k, v):
        acc.setdefault((cond, l, lp, k), []).append(float(v))

    t_start = time.time()
    for k, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        vp = s["labels"]["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        om = tl["obj_mask"] & vis[:, None, None]
        B = torch.nonzero(om.flatten())[:, 0].cuda()
        dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 3, stride=1, padding=1)[:, 0] > 0
        Fb = torch.nonzero(~dil.flatten())[:, 0].cuda()
        op = tl["obj_patch"]
        vt = torch.nonzero(vis)[:, 0].tolist()
        w, g = W[hbin[si]], Gd[hbin[si]]
        x_re, x_em = s["video"]["reappear"][None].cuda(), s["video"]["empty"][None].cuda()
        H_re, H_em = ed.run(enc, x_re), ed.run(enc, x_em)
        per = lambda f: torch.stack([f(l_) for l_ in range(L1)])
        c = per(lambda l_: (H_em[l_].float() @ w[l_]).mean())       # (L1,) baseline projection on w
        cg = per(lambda l_: (H_em[l_].float() @ g[l_]).mean())
        den_B = per(lambda l_: (H_re[l_, B].float() - H_em[l_, B].float()).norm(dim=-1).mean())
        den_F = per(lambda l_: (H_re[l_, Fb].float() - H_em[l_, Fb].float()).norm(dim=-1).mean())
        den_dir = per(lambda l_: ((H_re[l_, B].float() @ w[l_]) - c[l_]).mean())

        def loc(h, lp, score):
            hits = []
            sc = score.view(Tt, G, G)
            for t in vt:
                a = int(sc[t].flatten().argmax())
                hits.append(max(abs(a // G - int(op[t, 0])), abs(a % G - int(op[t, 1]))) <= 1)
            return np.mean(hits)

        def readout(cond, l, H):
            for lp in range(l, L1):
                h, he, hr = H[lp].float(), H_em[lp].float(), H_re[lp].float()
                d, dr = h - he, hr - he
                add(cond, l, lp, "ball_eff", d[B].norm(dim=-1).mean() / den_B[lp])
                add(cond, l, lp, "bg_eff", d[Fb].norm(dim=-1).mean() / den_F[lp])
                add(cond, l, lp, "dir", ((h[B] @ w[lp]) - c[lp]).mean() / den_dir[lp])
                add(cond, l, lp, "loc_dir", loc(h, lp, h @ w[lp]))
                add(cond, l, lp, "loc_any", loc(h, lp, d.norm(dim=-1)))
                do = d[B] - (d[B] @ w[lp])[:, None] * w[lp]
                dro = dr[B] - (dr[B] @ w[lp])[:, None] * w[lp]
                add(cond, l, lp, "orth_cos", F.cosine_similarity(do, dro, dim=-1).mean())
                add(cond, l, lp, "dmg", d.norm(dim=-1).mean() / he.norm(dim=-1).mean())

        for l in layers:
            pre = H_re[l].float()

            E = lambda l_: H_em[l_].float()
            readout("abl_local", l, ed.run(enc, x_re, l, lambda x: patch_dir(x, w[l], E(l))))
            readout("abl_global", l, ed.run(enc, x_re, l, lambda x: patch_dir(x, g[l], E(l))))
            for q in range(args.n_rand):
                readout("abl_rand", l, ed.run(enc, x_re, l, lambda x, q=q: patch_dir(x, R[q, l], E(l))))
            later = range(l, L1)
            readout("abl_local_all", l, ed.run(enc, x_re, fns={j: (lambda x, j=j: patch_dir(x, w[j], E(j))) for j in later}))
            readout("abl_both_all", l, ed.run(enc, x_re, fns={j: (lambda x, j=j: patch_dir(patch_dir(x, w[j], E(j)), g[j], E(j)))
                                                                for j in later}))
            readout("abl_rand_all", l, ed.run(enc, x_re, fns={j: (lambda x, j=j: patch_dir(x, R[0, j], E(j))) for j in later}))
            edit_norm = (pre @ w[l] - E(l) @ w[l]).abs()  # per-token size of abl_local's edit
            gen = torch.Generator(device="cuda").manual_seed(int(si) * 100 + l)

            def noise(x, en=edit_norm, gen=gen):
                z = unit(torch.randn(x.shape, device=x.device, generator=gen))
                return x + z * en[:, None]
            readout("noise", l, ed.run(enc, x_re, l, noise))
            amp = (pre[B] @ w[l]) - c[l]  # the real ball's projection at its tokens

            def inj(x, d=w[l]):
                x = x.clone()
                x[B] = x[B] + amp[:, None] * d[None]
                return x
            readout("inj_local", l, ed.run(enc, x_em, l, inj))
            readout("inj_rand", l, ed.run(enc, x_em, l, lambda x: inj(x, R[0, l])))

            def patch(x):
                x = x.clone()
                x[B] = pre[B]
                return x
            readout("patch_full", l, ed.run(enc, x_em, l, patch))
            readout("dmg_local", l, ed.run(enc, x_em, l, lambda x: set_proj(x, w[l], c[l])))
        del H_re, H_em
        el = time.time() - t_start
        print(f"scene {k + 1}/{len(pick)} ({metas[si]['id']:04d}) {el / (k + 1):.0f}s/scene, "
              f"~{el / (k + 1) * (len(pick) - k - 1) / 60:.0f} min left", flush=True)

    out = [dict(cond=c_, layer=l, readout_layer=lp, metric=m, mean=float(np.mean(v)), sem=float(np.std(v) / np.sqrt(len(v))))
           for (c_, l, lp, m), v in sorted(acc.items())]
    (fd / "gcd" / "perturb.json").write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick], rows=out), indent=1))
    summarize(acc, layers, L1)
    print(f"-> {fd}/gcd/perturb.json")


def summarize(acc, layers, L1):
    get = lambda c_, l, lp, m: np.mean(acc.get((c_, l, lp, m), [np.nan]))
    lp = L1 - 1
    print(f"\nreadout at the last layer ({lp}); values are means over scenes")
    print(f"{'edit@':>5} {'condition':<13} ball_eff bg_eff   dir  loc_dir loc_any orth_cos   dmg")
    for l in layers:
        for c_ in ("abl_local", "abl_global", "abl_rand", "noise", "abl_local_all", "abl_both_all", "abl_rand_all",
                   "inj_local", "inj_rand", "patch_full", "dmg_local"):
            print(f"{l:5d} {c_:<13} " + " ".join(f"{get(c_, l, lp, m):7.3f}" for m in
                                                ("ball_eff", "bg_eff", "dir", "loc_dir", "loc_any", "orth_cos", "dmg")))
        print()


if __name__ == "__main__":
    main()
