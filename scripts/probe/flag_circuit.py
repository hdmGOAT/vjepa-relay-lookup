"""How is the clip-wide "object exists" flag written into tokens far from the ball?

V-JEPA 2 ViT-L. Flag readout: d = h_reappear - h_empty at far-background tokens (never within 2 patches of
the trajectory), projected on the global direction g (ball_gcd's `glob`, final layer).

1. Attribution. The residual stream is a sum: h_24 = h_0 + sum_l (attn_l + mlp_l), so
       d_24 . g = d_0 . g + sum_l (d attn_l . g + d mlp_l . g)
   exactly; per head through attn.proj (head h writes  o_h @ W_proj[:, h]^T ).
2. Knockouts (attention masks, applied identically to the reappear and empty runs):
       ball_out    no token off the ball may read a ball token (ball tokens = input pixels differ from empty);
                   at all layers this must give exactly 0 (sanity check); per band: when information leaves
       far_direct  far tokens may not read ball tokens (the direct route)
       far_path    far tokens may not read anything within 2 patches of the trajectory
   at all layers, and in bands of layers, to see where and through which route the flag is written.
   Readouts at the last layer: flag at far tokens (vs. none) and the ball's own effect on ball tokens.

    .venv/bin/python scripts/probe/flag_circuit.py out/features/vjepa2_vit_large_r256 --n 12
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


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


class Probe:
    """Hooks recording, per block, the attention-out and MLP-out projected on g at the readout tokens,
    the per-head attention contributions, and the residual stream; optional attention masks per layer."""

    def __init__(self, enc, g):
        self.g, self.masks, self.rec, self.idx = g, {}, None, None
        self.hs = []
        H = enc.blocks[0].attn.num_heads
        D = enc.embed_dim
        self.H, self.hd = H, D // H
        for l, b in enumerate(enc.blocks):
            a = b.attn
            orig = a.forward

            def fwd(x, mask=None, attn_mask=None, _o=orig, _l=l, **kw):
                m = self.masks.get(_l)
                return _o(x, mask=mask, attn_mask=m if m is not None else attn_mask, **kw)
            a.forward = fwd
            Wg = (a.proj.weight.T.float() @ g).view(H, self.hd)  # per head: o_h . Wg[h] = contribution . g
            self.hs.append(a.proj.register_forward_pre_hook(
                lambda m, i, _l=l, _W=Wg: self._head(_l, i[0], _W)))
            self.hs.append(a.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "attn", o)))
            self.hs.append(b.mlp.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "mlp", o)))
            self.hs.append(b.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "res", o)))
        self.hs.append(enc.patch_embed.register_forward_hook(lambda m, i, o: self._put(-1, "res", o)))

    def _head(self, l, x, Wg):
        if self.rec is None:
            return
        o = x[0, self.idx].float().view(len(self.idx), self.H, self.hd)
        self.rec[("head", l)] = (o * Wg[None]).sum(-1).mean(0)  # (H,)

    def _put(self, l, kind, o):
        if self.rec is None:
            return
        o = o[0] if isinstance(o, tuple) else o
        if kind == "res":
            self.rec[("res", l)] = o[0].detach()  # (N, D) full residual (kept only for the last layer later)
            self.rec[("res_g", l)] = float((o[0, self.idx].float() @ self.g).mean())
        else:
            self.rec[(kind, l)] = float((o[0, self.idx].float() @ self.g).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    GLO, LOC, metas = V["glob"], V["local"], V["meta"]
    L1 = GLO.shape[1]
    last = L1 - 1
    g = unit(unit(GLO[:, last]).mean(0)).cuda()
    wl = unit(unit(LOC[:, last]).mean(0)).cuda()
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(metas), size=args.n, replace=False)

    enc = load_encoder(cfg["model"]).cuda()
    pr = Probe(enc, g)
    nL = len(enc.blocks)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    bands = {"all": range(nL), "0-7": range(0, 8), "8-15": range(8, 16), "16-23": range(16, 24), "20-23": range(20, 24)}
    conds = ["none"] + [f"{k}@{b}" for k in ("ball_out", "far_direct", "far_path") for b in bands]
    attr = {v: [] for v in ("reappear", "empty")}
    ko = {c: [] for c in conds}
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        N = Tt * G * G
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        # ball tokens = tokens whose input pixels differ between reappear and empty (C, T, H, W -> Tt, G, G)
        dpx = (x["reappear"][0] - x["empty"][0]).abs().amax(0)
        om = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        path = (F.max_pool2d(om.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0)
        far = (~path)[None].expand(Tt, G, G).flatten()
        ball = om.flatten()
        pathT = path[None].expand(Tt, G, G).flatten()
        far_i, ball_i = torch.nonzero(far)[:, 0].cuda(), torch.nonzero(ball)[:, 0].cuda()

        def run(v, layers=(), kind=None):
            if kind == "ball_out":  # no query off the ball may read ball keys: information cannot leave the ball
                M = ~((~ball)[:, None] & ball[None, :])
            elif kind == "far_direct":  # far queries may not read ball keys (the direct route ball -> far)
                M = ~(far[:, None] & ball[None, :])
            elif kind == "far_path":  # far queries may not read anything near the trajectory
                M = ~(far[:, None] & pathT[None, :])
            pr.masks = {l: M.cuda()[None, None] for l in layers} if kind else {}
            pr.rec, pr.idx = {}, far_i
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                enc(x[v])
            rec = pr.rec
            out = dict(res_last=rec[("res", nL - 1)].float(), rec=rec)
            pr.rec, pr.masks = None, {}
            return out

        # 1. attribution, unmasked
        R = {v: run(v) for v in ("reappear", "empty")}
        for v in R:
            rec = R[v]["rec"]
            attr[v].append(dict(
                emb=rec[("res_g", -1)],
                attn=[rec[("attn", l)] for l in range(nL)], mlp=[rec[("mlp", l)] for l in range(nL)],
                head=torch.stack([rec[("head", l)] for l in range(nL)]).cpu(),
                res=[rec[("res_g", l)] for l in range(nL)]))
        # 2. knockouts
        for c in conds:
            if c == "none":
                hr, he = R["reappear"]["res_last"], R["empty"]["res_last"]
            else:
                kind, b = c.split("@")
                hr = run("reappear", bands[b], kind)["res_last"]
                he = run("empty", bands[b], kind)["res_last"]
            d = hr - he
            ko[c].append(dict(flag=float((d[far_i] @ g).mean()), ball_loc=float((d[ball_i] @ wl).mean()),
                              ball_norm=float(d[ball_i].norm(dim=-1).mean())))
        del R
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(pick)} {(time.time() - t0) / (n + 1):.0f}s/scene", flush=True)

    # ---- report
    A = {k: np.mean([np.asarray(r[k]) if k != "head" else r[k].numpy() for r in attr["reappear"]], 0)
         - np.mean([np.asarray(r[k]) if k != "head" else r[k].numpy() for r in attr["empty"]], 0)
         for k in ("emb", "attn", "mlp", "head", "res")}
    total = A["res"][-1]
    print(f"\nflag at far tokens, final layer: d.g = {total:.2f}  (embedding {A['emb']:+.2f}; "
          f"sum of writes {A['emb'] + A['attn'].sum() + A['mlp'].sum():.2f})")
    print(f"{'layer':>5} | attn write  mlp write | cumulative d.g")
    for l in range(nL):
        print(f"{l:5d} | {A['attn'][l]:+10.2f} {A['mlp'][l]:+9.2f} | {A['res'][l]:+8.2f}")
    hd = A["head"]
    top = np.dstack(np.unravel_index(np.argsort(-np.abs(hd).ravel()), hd.shape))[0][:12]
    print("\ntop heads by |write to g| at far tokens: " + ", ".join(f"L{l}h{h} {hd[l, h]:+.2f}" for l, h in top))
    print(f"share of all head writes carried by the top 12: "
          f"{sum(hd[l, h] for l, h in top) / hd.sum():.0%} (attn total {hd.sum():+.2f})")
    print(f"\nknockouts (same mask on reappear and empty), readout at the last layer")
    base = {k: np.mean([r[k] for r in ko["none"]]) for k in ko["none"][0]}
    print(f"{'condition':>17} | flag at far   ball local dir   ball ||d||")
    for c in conds:
        m = {k: np.mean([r[k] for r in ko[c]]) for k in ko[c][0]}
        print(f"{c:>17} | {m['flag']:+7.2f} ({m['flag'] / base['flag']:4.0%})  {m['ball_loc']:+8.2f} ({m['ball_loc'] / base['ball_loc']:4.0%})"
              f"  {m['ball_norm']:7.2f} ({m['ball_norm'] / base['ball_norm']:4.0%})")
    out = fd / "gcd" / "flag_circuit.json"
    out.write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick],
                                   attr={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in A.items()},
                                   knockout={c: ko[c] for c in conds}), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
