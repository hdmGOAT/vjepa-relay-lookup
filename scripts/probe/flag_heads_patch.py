"""Causal test of the flag circuit: patch the early ball-reader heads with their output from the empty video.

V-JEPA 2 ViT-L. Heads (block, head) found by flag_heads.py: L1h2, L3h14, L5h11, L8h0, L14h12.
Patch = that head's output (input to attn.proj, its slice) replaced by the empty run's at the same tokens,
at every token off the ball ("bcast": stops the head carrying the ball elsewhere, leaves the ball's own
tokens alone) or at every token ("all"). Control: 5 random heads in the same blocks (3 draws).

Readouts
  encoder (full clip, last layer): flag = (h_re - h_em) . g at far tokens; ball local direction and ||d|| at
                                   ball tokens
  predictor (context = tubelets < t_re, the expected reappearance; the edit applied to the context pass;
             targets = the next 2 tubelets of layer_norm(encoder(full clip))), same-target contrasts
                                   M_re = S(empty ctx > re tgt) - S(ball ctx > re tgt)
                                   M_em = S(ball ctx > empty tgt) - S(empty ctx > empty tgt)
                                   on the path and at far tokens

    .venv/bin/python scripts/probe/flag_heads_patch.py out/features/vjepa2_vit_large_r256 --per_bin 3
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
sys.path.insert(0, str(HERE.parent / "kubric"))
from extract import REPO  # noqa: E402,F401
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

CIRCUIT = {1: [2], 3: [14], 5: [11], 8: [0], 14: [12]}


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


class HeadPatch:
    def __init__(self, enc):
        self.mode, self.heads, self.ref, self.qm = None, {}, {}, None
        self.hd = enc.embed_dim // enc.blocks[0].attn.num_heads
        for b, blk in enumerate(enc.blocks):
            blk.attn.proj.register_forward_pre_hook(lambda m, i, _b=b: self._hook(_b, i))

    def _hook(self, b, inp):
        if b not in self.heads or self.mode is None:
            return None
        x = inp[0]
        if self.mode == "record":
            self.ref[b] = x[0].detach().clone()
            return None
        x = x.clone()
        for h in self.heads[b]:
            sl = slice(h * self.hd, (h + 1) * self.hd)
            if self.qm is None:
                x[0, :, sl] = self.ref[b][:, sl]
            else:
                x[0, self.qm, sl] = self.ref[b][self.qm, sl]
        return (x,)

    def run(self, enc, x, heads, qm, masks=None):
        """Record the reference pass first (caller), then run x with the heads patched."""
        self.mode, self.heads, self.qm = "patch", heads, qm
        try:
            return enc(x, masks=masks) if masks is not None else enc(x)
        finally:
            self.mode = None

    def record(self, enc, x, heads, masks=None):
        self.mode, self.heads, self.ref = "record", heads, {}
        try:
            return enc(x, masks=masks) if masks is not None else enc(x)
        finally:
            self.mode = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n_rand", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    GLO, LOC, metas = V["glob"].float(), V["local"].float(), V["meta"]
    g = unit(unit(GLO[:, -1]).mean(0)).cuda()
    wl = unit(unit(LOC[:, -1]).mean(0)).cuda()
    rng = np.random.default_rng(args.seed)
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(args.bins)])

    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    nH = enc.blocks[0].attn.num_heads
    hp = HeadPatch(enc)
    rg = np.random.default_rng(args.seed + 1)
    rand_sets = [{b: [int(h) for h in rg.choice([h for h in range(nH) if h not in hs], size=len(hs), replace=False)]
                  for b, hs in CIRCUIT.items()} for _ in range(args.n_rand)]
    conds = dict(none=({}, "bcast"), circuit_bcast=(CIRCUIT, "bcast"), circuit_all=(CIRCUIT, "all"))
    for i, rs in enumerate(rand_sets):
        conds[f"rand{i}_bcast"] = (rs, "bcast")
        conds[f"rand{i}_all"] = (rs, "all")
    print("random head sets:", rand_sets)

    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    res = {c: [] for c in conds}
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        dpx = (x["reappear"][0] - x["empty"][0]).abs().amax(0)
        ball = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).flatten().cuda()
        path = (F.max_pool2d(ball.view(Tt, G, G).any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0)
        far = (~path)[None].expand(Tt, G, G).flatten()
        far_i, ball_i = torch.nonzero(far)[:, 0], torch.nonzero(ball)[:, 0]
        # predictor setup at the expected reappearance
        t_re = s["meta"]["hidden"][1] // 2
        ctx = torch.arange(t_re * P, device="cuda")[None]
        tg = torch.arange(t_re * P, (t_re + args.k) * P, device="cuda")[None]
        dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 3, stride=1, padding=1)[:, 0] > 0
        obj_t = dil[t_re: t_re + args.k].flatten().cuda()
        far_t = ~(F.max_pool2d(dil[t_re: t_re + args.k].float()[:, None], 5, stride=1, padding=2)[:, 0] > 0).flatten().cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            tgt = {v: F.layer_norm(enc(x[v]).float()[0], (enc.embed_dim,)) for v in x}
            z_em_ctx = enc(x["empty"], masks=[ctx])
            p_em = pred(z_em_ctx, [ctx], [tg])
            p_em = (p_em[0] if isinstance(p_em, tuple) else p_em)[0].float()
            for c, (heads, where) in conds.items():
                # encoder, full clip
                hp.record(enc, x["empty"], heads)
                he = enc(x["empty"]).float()[0]
                qm = None if where == "all" else ~ball
                hr = hp.run(enc, x["reappear"], heads, qm).float()[0] if heads else enc(x["reappear"]).float()[0]
                d = hr - he
                row = dict(flag=float((d[far_i] @ g).mean()), ball_loc=float((d[ball_i] @ wl).mean()),
                           ball_norm=float(d[ball_i].norm(dim=-1).mean()))
                # predictor: patched context
                if heads:
                    hp.record(enc, x["empty"], heads, masks=[ctx])
                    z_re = hp.run(enc, x["reappear"], heads, None if where == "all" else ~ball[ctx[0]], masks=[ctx])
                else:
                    z_re = enc(x["reappear"], masks=[ctx])
                p_re = pred(z_re, [ctx], [tg])
                p_re = (p_re[0] if isinstance(p_re, tuple) else p_re)[0].float()
                err = {(cv, tv): (pp - tgt[tv][tg[0]]).abs().mean(-1)
                       for cv, pp in (("re", p_re), ("em", p_em)) for tv in ("reappear", "empty")}
                for name, m in (("path", obj_t), ("far", far_t)):
                    row[f"Mre_{name}"] = float(err[("em", "reappear")][m].mean() - err[("re", "reappear")][m].mean())
                    row[f"Mem_{name}"] = float(err[("re", "empty")][m].mean() - err[("em", "empty")][m].mean())
                res[c].append(row)
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(pick)} {(time.time() - t0) / (n + 1):.0f}s/scene", flush=True)

    def summ(c):
        return {k: float(np.mean([r[k] for r in res[c]])) for k in res[c][0]}
    S = {c: summ(c) for c in conds}
    keys = ("flag", "ball_loc", "ball_norm", "Mre_far", "Mem_far", "Mre_path", "Mem_path")
    print(f"\n{len(pick)} scenes; % of the unpatched value")
    print(f"{'condition':>14} | " + " ".join(f"{k:>14}" for k in keys))
    rows = ["none", "circuit_bcast", "circuit_all"] + [f"rand_{w}" for w in ("bcast", "all")]
    for w in ("bcast", "all"):
        S[f"rand_{w}"] = {k: float(np.mean([S[f"rand{i}_{w}"][k] for i in range(args.n_rand)])) for k in keys}
    for c in rows:
        print(f"{c:>14} | " + " ".join(f"{S[c][k]:+7.3f} ({S[c][k] / S['none'][k]:4.0%})" for k in keys))
    out = fd / "gcd" / "flag_heads_patch.json"
    out.write_text(json.dumps(dict(circuit={str(k): v for k, v in CIRCUIT.items()},
                                   rand_sets=[{str(k): v for k, v in r.items()} for r in rand_sets],
                                   scenes=[int(metas[i]["id"]) for i in pick], per_scene=res, summary=S), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
