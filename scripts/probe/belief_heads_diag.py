"""Why do the memory heads not carry the belief-probe signal? (V-JEPA 2, xie context mode; see belief_probe.py)

All edits on the pre-norm residual at the last block (where g, the past-only calibrated flag direction from
gcd/circuit_sym_dirs_gcal.pt, lives), at post-event context tokens only; the predictor is untouched.
    1. heads: per head set, the flag at post-event context tokens, (r_main - r_never) . g (near-band rows vs far),
       and the belief e(main) - e(never) with both runs under the same heads.
    2. decomposition of patch_hidden: del_g (remove the g component of r_main - r_never), only_g (keep only it),
       patch_all (sanity: = patch_hidden), patch_near (rows adjacent to the band), patch_far (the rest).
    3. steering: add the scene's own flag (its mean g component, x1 and x3) along g to the never-world's post-event
       tokens; the change in e(never) gives the sign of g's effect on the forecast.

    .venv/bin/python scripts/probe/belief_heads_diag.py --out out/belief_v1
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
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from belief_probe import NW, TE, geometry, render, to_tensor  # noqa: E402
from reveal_quad_intervene import HeadZero  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
FD = REPO / "out" / "features" / "vjepa2_vit_large_r256" / "gcd"


class NormEdit:
    """forward-pre-hook on enc.norm: record the pre-norm residual, optionally replace it via self.fn(r)."""
    def __init__(self, enc):
        self.fn, self.rec = None, None
        enc.norm.register_forward_pre_hook(self.hook)

    def hook(self, m, i):
        r = i[0]
        self.rec = r[0].detach().float()
        if self.fn is None:
            return None
        return (self.fn(r[0].float()).to(r.dtype)[None],)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/belief_v1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    res, G = 256, 16
    P, T = G * G, NW // 2
    scenes = [(R, K, s) for R in (4, 8, 16, 32) for K in (0, 2, 4) for s in range(5)]
    scenes = scenes[: a.limit] if a.limit else scenes
    hs = json.loads((FD / "head_sets.json").read_text())["sets"]
    heads = {k.replace("_far", ""): v for k, v in hs.items() if "_far" in k}
    hconds = ["none", "top4", "top12", "rand12_0", "rand12_1", "rand12_2"]
    from src.hub import backbones
    enc, pred = backbones.vjepa2_vit_large(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D = enc.embed_dim
    g = torch.load(FD / "circuit_sym_dirs_gcal.pt")["g"].cuda().float()
    g = g / g.norm()
    hz, ne = HeadZero(enc), NormEdit(enc)
    rows, t0 = [], time.time()
    for n, (R, K, s) in enumerate(scenes):
        for m in ("moving", "stationary"):
            band, reg = geometry(R, m, G)
            brow = band[:, 0]
            near_rows = np.zeros(G, bool)
            idx = np.flatnonzero(brow)
            near_rows[max(idx.min() - 1, 0)] = near_rows[min(idx.max() + 1, G - 1)] = True
            bflat = torch.from_numpy(band.flatten()).cuda()
            pre = torch.arange(TE * P, device="cuda")
            post = torch.arange(TE * P, T * P, device="cuda")
            post_keep = post[~bflat.repeat(T - TE)]
            tg = post[bflat.repeat(T - TE)]
            ctx = torch.cat([pre, post_keep])[None]
            pos = {int(v): i for i, v in enumerate(tg.tolist())}
            ri = [torch.from_numpy(np.flatnonzero(r)).cuda() + t * P for t, r in zip(range(TE, T), reg)]
            sel = [torch.tensor([pos[int(v)] for v in r.tolist()], device="cuda") for r in ri]
            npre = TE * P
            # context-token masks (positions within ctx): post-event, and near-band rows among them
            crow = (ctx[0] % P) // G
            is_post = torch.arange(ctx.shape[1], device="cuda") >= npre
            is_near = is_post & torch.from_numpy(near_rows).cuda()[crow]
            is_far = is_post & ~is_near

            xP = to_tensor(render(R, K, s, m, "present"), res)
            xA = to_tensor(render(R, K, s, m, "absent"), res)
            xN = to_tensor(render(R, K, s, m, "never"), res)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                zP = F.layer_norm(enc(xP).float()[0], (D,))
                zA = F.layer_norm(enc(xA).float()[0], (D,))
            zP, zA = [zP[i] for i in ri], [zA[i] for i in ri]
            den = [(p_ - a_).abs().mean() for p_, a_ in zip(zP, zA)]

            def belief(z):
                o = pred(z, [ctx], [tg[None]])
                q = (o[0] if isinstance(o, tuple) else o)[0].float()
                dP = torch.stack([(q[i] - p_).abs().mean(-1).mean() for i, p_ in zip(sel, zP)])
                dA = torch.stack([(q[i] - a_).abs().mean(-1).mean() for i, a_ in zip(sel, zA)])
                return ((dA - dP) / torch.stack(den)).cpu().numpy()

            def run(x, fn=None):
                ne.fn = fn
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    z = enc(x, masks=[ctx])
                    e = belief(z)
                ne.fn = None
                return ne.rec.clone(), e

            rec = dict(R=R, K=K, seed=s, motion=m, heads={}, patch={}, steer={})
            # 1. heads
            for c in hconds:
                hz.set(heads.get(c))
                rN, eN = run(xN)
                rM, eM = run(xA)
                hz.set(None)
                dg = (rM - rN) @ g
                rec["heads"][c] = dict(flag_near=float(dg[is_near].mean()), flag_far=float(dg[is_far].mean()),
                                       flag_pre=float(dg[~is_post].mean()),
                                       dnorm_post=float((rM - rN)[is_post].norm(dim=-1).mean()),
                                       e_main=eM.tolist(), e_ctrl=eN.tolist())
                if c == "none":
                    r_never, e_never, r_main, flag = rN, eN, rM, float(dg[is_post].mean())
            # 2. decomposition (no heads)
            gg = g[None]

            def mk(kind):
                def fn(r):
                    out = r.clone()
                    d = r - r_never
                    if kind == "del_g":
                        new = r - (d @ g)[:, None] * gg
                        msk = is_post
                    elif kind == "only_g":
                        new = r_never + (d @ g)[:, None] * gg
                        msk = is_post
                    else:
                        new = r_never
                        msk = dict(patch_all=is_post, patch_near=is_near, patch_far=is_far)[kind]
                    out[msk] = new[msk]
                    return out
                return fn
            for kind in ("del_g", "only_g", "patch_all", "patch_near", "patch_far"):
                _, e = run(xA, mk(kind))
                rec["patch"][kind] = e.tolist()
            rec["patch"]["none"] = rec["heads"]["none"]["e_main"]
            # 3. steering the never world along g
            for k in (1, 3):
                def add(r, k=k):
                    out = r.clone()
                    out[is_post] = r[is_post] + k * flag * gg
                    return out
                _, e = run(xN, add)
                rec["steer"][f"x{k}"] = e.tolist()
            rec["steer"]["x0"] = e_never.tolist()
            rec["flag_post"] = flag
            rows.append(rec)
        print(f"scene {n + 1}/{len(scenes)} R{R} K{K} s{s} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    dst = pathlib.Path(a.out) / "belief_heads_diag_vjepa2.json"
    dst.write_text(json.dumps(rows))
    print(f"-> {dst}")
    summarize(rows)


def summarize(rows):
    L = slice(2, None)  # decisions from 0.53 s on
    for m in ("moving", "stationary"):
        rr = [r for r in rows if r["motion"] == m]
        A = lambda f: np.array([f(r) for r in rr])  # noqa: E731
        print(f"\n=== {m} (n={len(rr)}), late = decisions >= 0.53 s")
        print("1. heads: flag along g at post-event context (near-band / far / pre-event), belief e(main) - e(ctrl)")
        b0 = A(lambda r: np.mean(r["heads"]["none"]["e_main"][L]) - np.mean(r["heads"]["none"]["e_ctrl"][L])).mean()
        f0 = A(lambda r: r["heads"]["none"]["flag_far"]).mean()
        for c in rr[0]["heads"]:
            h = lambda k: A(lambda r: r["heads"][c][k])  # noqa: E731
            b = A(lambda r: np.mean(r["heads"][c]["e_main"][L]) - np.mean(r["heads"][c]["e_ctrl"][L]))
            print(f"   {c:9s} flag near {h('flag_near').mean():+7.3f} far {h('flag_far').mean():+7.3f} "
                  f"[{100 * h('flag_far').mean() / f0:4.0f}%] pre {h('flag_pre').mean():+7.3f} "
                  f"|d| {h('dnorm_post').mean():6.2f}   belief {b.mean():+.4f} [{100 * b.mean() / b0:4.0f}%]")
        print("2. decomposition of the hidden-token memory: belief e(main) - e(never)")
        for k in rr[0]["patch"]:
            b = A(lambda r: np.mean(r["patch"][k][L]) - np.mean(r["heads"]["none"]["e_ctrl"][L]))
            print(f"   {k:10s} {b.mean():+.4f} [{100 * b.mean() / b0:4.0f}%] ({(b > 0).mean():.0%} > 0)")
        print("3. steering the never world along +g (flag size x k): e(never+g) - e(never)")
        for k in ("x1", "x3"):
            d = A(lambda r: np.mean(r["steer"][k][L]) - np.mean(r["steer"]["x0"][L]))
            print(f"   {k}: {d.mean():+.4f} ({(d > 0).mean():.0%} > 0)")
        print(f"   flag size (mean g component, post-event): {A(lambda r: r['flag_post']).mean():+.3f}")


if __name__ == "__main__":
    main()
