"""Which heads write the flag, at which layer, and where do they read it from?

V-JEPA 2 ViT-L. The flag at layer l = the consistent clip-wide difference at far tokens, direction g_l
(per-layer mean of ball_gcd's `glob`). For block b (output = layer b+1) and head h, at far query tokens i:
    write_h(i) = sum_j a_ij (v_j . Wg_h),   Wg_h = W_proj[:, h]^T g_{b+1}
split by key category j in {ball, path, occluder, far}:
    ball      tokens whose input pixels differ between reappear and empty
    path      within 2 patches of the trajectory (any time), not ball, not the wall
    occluder  the wall's projected box (inside the trajectory strip), not ball
    far       everything else
Computed in the reappear and the empty run; the difference (reappear - empty) per category is where the
flag written by that head comes from. Also: attention mass on each category, and the MLP's write.
Sanity: the rebuilt attention output at the sampled queries is compared to the module's own.

    .venv/bin/python scripts/probe/flag_heads.py out/features/vjepa2_vit_large_r256 --n 12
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
from extract import REPO, load_encoder  # noqa: E402,F401
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402
import geometry  # noqa: E402
from src.models.utils.modules import rotate_queries_or_keys  # noqa: E402

CATS = ("ball", "path", "occluder", "far")


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def qkv_rot(a, x, T=None, Hp=None, Wp=None):
    B, N, C = x.shape
    qkv = a.qkv(x).unflatten(-1, (3, a.num_heads, -1)).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if T is None or Hp is None or Wp is None:
        ids = torch.arange(int(N // (a.grid_size ** 2) * a.grid_size ** 2), device=x.device)
    else:
        ids = torch.arange(int(T * Hp * Wp), device=x.device)
    dm, hm, wm = a.separate_positions(ids, Hp, Wp)
    s, qs, ks = 0, [], []
    for dim, pos in ((a.d_dim, dm), (a.h_dim, hm), (a.w_dim, wm)):
        qs.append(rotate_queries_or_keys(q[..., s:s + dim], pos=pos))
        ks.append(rotate_queries_or_keys(k[..., s:s + dim], pos=pos))
        s += dim
    if s < a.head_dim:
        qs.append(q[..., s:])
        ks.append(k[..., s:])
    return torch.cat(qs, -1)[0], torch.cat(ks, -1)[0], v[0]  # (H, N, hd)


def occluder_tokens(meta, res, G, Tt, patch=16):
    w = meta["occ_width"]
    pts = np.array([[-w / 2, -geometry.OCC_HALF_DEPTH, 0.0], [w / 2, -geometry.OCC_HALF_DEPTH, 0.0],
                    [-w / 2, -geometry.OCC_HALF_DEPTH, 1.5], [w / 2, -geometry.OCC_HALF_DEPTH, 1.5]])
    px = geometry.project(pts, res)
    c0, c1 = px[:, 0].min(), px[:, 0].max()
    r0, r1 = px[:, 1].min(), px[:, 1].max()
    cen = (np.arange(G) + 0.5) * patch
    cm = (cen >= c0) & (cen <= c1)
    rm = (cen >= r0) & (cen <= r1)
    m = torch.from_numpy(rm[:, None] & cm[None, :])
    return m[None].expand(Tt, G, G).flatten()


class Capture:
    def __init__(self, enc, gdirs):
        self.on, self.q_idx, self.cat, self.res = False, None, None, None
        self.H = enc.blocks[0].attn.num_heads
        self.hd = enc.embed_dim // self.H
        self.Wg = []
        for b, blk in enumerate(enc.blocks):
            a = blk.attn
            self.Wg.append((a.proj.weight.T.float() @ gdirs[b + 1]).view(self.H, self.hd))
            a.register_forward_pre_hook(lambda m, args, kw, _b=b: self._attn(_b, m, args, kw), with_kwargs=True)
            a.proj.register_forward_pre_hook(lambda m, i, _b=b: self._proj(_b, i[0]))
            blk.mlp.register_forward_hook(lambda m, i, o, _b=b: self._mlp(_b, o, gdirs[_b + 1]))

    @torch.no_grad()
    def _attn(self, b, a, args, kw):
        if not self.on:
            return
        x = args[0].float()
        q, k, v = qkv_rot(a, x, kw.get("T"), kw.get("H_patches"), kw.get("W_patches"))
        q, k, v = q.float(), k.float(), v.float()
        Q = self.q_idx
        att = torch.softmax((q[:, Q] @ k.transpose(1, 2)) * a.scale, dim=-1)  # (H, nQ, N)
        c = (v * self.Wg[b][:, None]).sum(-1)  # (H, N) value . Wg_h
        out = torch.zeros(len(CATS), 2, self.H, device=x.device)  # cat x (mass, write) x head
        for ci, m in enumerate(self.cat):
            am = att[:, :, m]
            out[ci, 0] = am.sum(-1).mean(-1)
            out[ci, 1] = (am * c[:, None, m]).sum(-1).mean(-1)
        self.res[("attn", b)] = out.cpu()
        self.res[("recon", b)] = (att @ v).transpose(0, 1).reshape(len(Q), -1).cpu()  # (nQ, C)

    def _proj(self, b, x):
        if self.on:
            self.res[("actual", b)] = x[0, self.q_idx].float().cpu()

    def _mlp(self, b, o, g):
        if self.on:
            self.res[("mlp", b)] = float((o[0, self.q_idx].float() @ g).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n_q", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    GLO, metas = V["glob"].float(), V["meta"]
    gd = unit(unit(GLO[:, 1:]).mean(0))
    gdirs = torch.cat([torch.zeros(1, gd.shape[1]), gd]).cuda()  # index = layer; layer 0 unused
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(metas), size=args.n, replace=False)
    enc = load_encoder(cfg["model"]).cuda()
    cap = Capture(enc, gdirs)
    nL = len(enc.blocks)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    acc, recon_err = {v: [] for v in ("reappear", "empty")}, []
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        dpx = (x["reappear"][0] - x["empty"][0]).abs().amax(0)
        ball = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        path = (F.max_pool2d(ball.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0)
        pathT = path[None].expand(Tt, G, G).flatten()
        ballT = ball.flatten()
        occ = occluder_tokens(s["meta"], cfg["res"], G, Tt) & ~ballT  # the wall lies inside the trajectory strip
        far = ~pathT
        cat = [ballT, pathT & ~ballT & ~occ, occ, far]
        qpool = torch.nonzero(~pathT)[:, 0]  # same query set as flag_circuit's "far" (not near the path)
        cap.q_idx = qpool[torch.from_numpy(rng.choice(len(qpool), size=min(args.n_q, len(qpool)), replace=False))].cuda()
        cap.cat = [m.cuda() for m in cat]
        for v in ("reappear", "empty"):
            cap.on, cap.res = True, {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                enc(x[v])
            cap.on = False
            r = cap.res
            recon_err.append(max(float((r[("recon", b)] - r[("actual", b)]).norm() / r[("actual", b)].norm())
                                 for b in range(nL)))
            acc[v].append(dict(attn=torch.stack([r[("attn", b)] for b in range(nL)]).numpy(),  # (L, cat, 2, H)
                               mlp=np.array([r[("mlp", b)] for b in range(nL)])))
        print(f"scene {n + 1}/{len(pick)} {(time.time() - t0) / (n + 1):.0f}s/scene  recon err {recon_err[-1]:.3f}", flush=True)

    A = {v: np.mean([r["attn"] for r in acc[v]], 0) for v in acc}
    Mx = {v: np.mean([r["mlp"] for r in acc[v]], 0) for v in acc}
    dW = A["reappear"][:, :, 1] - A["empty"][:, :, 1]  # (L, cat, H) flag written, by source
    dM = A["reappear"][:, :, 0] - A["empty"][:, :, 0]  # attention mass change
    mass = A["empty"][:, :, 0]
    print(f"\nmax relative reconstruction error of the attention output: {max(recon_err):.4f}")
    print("\nflag written onto g_(b+1) at far tokens (reappear - empty), by block and by where the heads read it")
    print(f"{'block':>5} | {'attn total':>10} = " + " ".join(f"{c:>9}" for c in CATS) + f" | {'mlp':>6} | "
          f"attn mass on ball (empty) -> change   | top heads")
    for b in range(nL):
        tot = dW[b].sum()
        top = np.argsort(-np.abs(dW[b].sum(0)))[:3]
        print(f"{b:5d} | {tot:+10.2f} = " + " ".join(f"{dW[b, ci].sum():+9.2f}" for ci in range(len(CATS))) +
              f" | {Mx['reappear'][b] - Mx['empty'][b]:+6.2f} | {mass[b, 0].mean():.4f} -> {dM[b, 0].mean():+.4f}"
              f"            | " + ", ".join(f"h{h} {dW[b, :, h].sum():+.2f}" for h in top))
    out = fd / "gcd" / "flag_heads.json"
    out.write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick], cats=CATS,
                                   dW=dW.tolist(), dM=dM.tolist(), mass_empty=mass.tolist(),
                                   mlp=(Mx["reappear"] - Mx["empty"]).tolist(), recon_err=max(recon_err)), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
