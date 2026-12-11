"""How much of the way towards predicting the reappearing ball does the predictor go?

Same scenes as extrapolate.py. Context ends at --ctx (h0 = first fully hidden tubelet, i.e. just after the
ball disappears; h1 = last fully hidden tubelet, the whole hiding seen). The predictor predicts tubelets up to
h1 + 1 + --k; read at the ball's tokens (its disc, obj_mask) in the emerging tubelets h1+1 .. h1+k.
y_b / y_e = answer keys (target features) of the ball and empty clips; p_b / p_e = predictions from the ball /
empty pasts. Per token, L1 error e(p, y) = mean |p - y|.

  gap closed (L1)  = [e(p_e, y_b) - e(p_b, y_b)] / [e(p_e, y_b) - e(p_e, y_e)]
                     memory, over what the ball in the answer key costs a predictor that never saw it
  projection beta  = sum <p_b - p_e, y_b - y_e> / sum |y_b - y_e|^2      (0: no move, 1: all the way)
  cosine           = cos(p_b - p_e, y_b - y_e), the direction of the move, ignoring its size
  far / local      the same at far tokens (outside the 5x5-dilated path) in the same tubelets, where only the
                   clip-wide flag can help; and beta / cosine with the clip-wide part (per tubelet, the mean
                   difference over far tokens) removed from both differences = the ball-specific prediction
  oracle check     the same three with the context ending AFTER the reappearance (tubelets <= h1 + k + 1 seen,
                   targets = the next tubelets on the ball's path), so a ball the model can see: how much of the
                   gap the predictor closes when it knows where the ball is

    .venv/bin/python scripts/probe/gap_closed.py out/features/vjepa2_1_vit_large_384_r384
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
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    is21 = "2_1" in cfg["model"]
    S = json.loads((fd / "surprise" / "extrapolate_open.json").read_text())["scenes"]  # same scenes
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    id2dir = {m["id"]: pathlib.Path(m["dir"]).name for m in V["meta"]}
    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D = enc.embed_dim
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    rows, t0 = [], time.time()
    for n, sc in enumerate(S):
        s = ds[id2i[sc["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        h0, h1 = sc["h0"], sc["h1"]
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        if is21:
            tdir = pathlib.Path(cfg["root"]) / "teacher" / id2dir[sc["id"]]
            y = {v: torch.load(tdir / f"{v}.pt").cuda().float() for v in x}
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                y = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in x}
        r = {}
        settings = [("ctx_h0", h0, h1 + 1), ("ctx_h1", h1 + 1, h1 + 1)]
        t_or = h1 + 1 + a.k
        if t_or + a.k <= Tt:
            settings.append(("oracle", t_or, t_or))  # ball visible in the context, still on its way
        for name, tc, t_first in settings:
            t_last = min(t_first + a.k, Tt)
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, t_last * P, device="cuda")[None]
            p = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in x:
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    p[v] = (o[0] if isinstance(o, tuple) else o)[0].float()
            om = tl["obj_mask"][tc:t_last].clone()
            om[: t_first - tc] = False  # only the emerging tubelets (or the oracle's next ones)
            dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 5, stride=1, padding=2)[:, 0] > 0
            fm = ~dil[tc:t_last]
            fm[: t_first - tc] = False
            e = lambda q, t: (q - t).abs().mean(-1)
            DY = y["reappear"][tg[0]] - y["empty"][tg[0]]
            DP = p["reappear"] - p["empty"]
            # clip-wide part: per tubelet, the mean difference over far tokens (the flag)
            nt = t_last - tc
            fmv = fm.view(nt, P).cuda()
            cw_y = torch.stack([DY.view(nt, P, -1)[i][fmv[i]].mean(0) if fmv[i].any() else torch.zeros_like(DY[0])
                                for i in range(nt)])
            cw_p = torch.stack([DP.view(nt, P, -1)[i][fmv[i]].mean(0) if fmv[i].any() else torch.zeros_like(DP[0])
                                for i in range(nt)])
            ent = {}
            for where, m in (("ball", om), ("far", fm)):
                sel = m.flatten().cuda()
                idx = tg[0][sel]
                yb, ye, pb, pe = y["reappear"][idx], y["empty"][idx], p["reappear"][sel], p["empty"][sel]
                num = (e(pe, yb) - e(pb, yb)).mean()
                den = (e(pe, yb) - e(pe, ye)).mean()
                dy, dp = DY[sel], DP[sel]
                ent[f"{where}_gap_l1"] = float(num / den)
                ent[f"{where}_mem"], ent[f"{where}_cost"] = float(num), float(den)
                ent[f"{where}_beta"] = float((dp * dy).sum() / (dy * dy).sum())
                ent[f"{where}_cos"] = float(F.cosine_similarity(dp, dy, dim=-1).mean())
                if where == "ball":  # ball-specific: clip-wide part removed from both differences
                    tb = torch.arange(nt, device="cuda").repeat_interleave(P)[sel]
                    dyl, dpl = dy - cw_y[tb], dp - cw_p[tb]
                    ent["local_beta"] = float((dpl * dyl).sum() / (dyl * dyl).sum())
                    ent["local_cos"] = float(F.cosine_similarity(dpl, dyl, dim=-1).mean())
                    ent["cw_share_y"] = float((cw_y[tb] ** 2).sum() / (dy ** 2).sum())  # how much of dy is clip-wide
                    # ghost control: the prediction change 5 rows above / below each ball token (same tubelet and
                    # column, no ball there ever), projected on the BALL token's answer-key difference. If the
                    # alignment is as strong there, the "ball-specific" move is a non-uniform clip-wide pattern.
                    gi = torch.nonzero(sel)[:, 0]
                    r_, c_ = (gi % P) // G, gi % G
                    for off, tag in ((-5, "up"), (5, "down")):
                        rg = r_ + off
                        okg = (rg >= 0) & (rg < G)
                        g_idx = (gi - gi % P) + rg.clamp(0, G - 1) * G + c_
                        dpg = DP[g_idx] - cw_p[tb]
                        ent[f"ghost_{tag}_beta"] = float((dpg[okg] * dyl[okg]).sum() / (dyl[okg] ** 2).sum())
                        ent[f"ghost_{tag}_cos"] = float(F.cosine_similarity(dpg[okg], dyl[okg], dim=-1).mean())
            r[name] = ent
        rows.append(dict(id=sc["id"], duration=sc["duration"], **r))
        del x, y, p
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(S)} " + " ".join(f"{k}: ball gap {v['ball_gap_l1']:+.3f} far gap {v['far_gap_l1']:+.3f} local beta {v['local_beta']:+.3f}" for k, v in r.items())
              + f" ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    print(f"\n{cfg['model']}, {len(rows)} scenes, ball tokens in the {a.k} emerging tubelets (mean ± s.e.; share > 0)")
    for name in ("ctx_h0", "ctx_h1", "oracle"):
        R = [q[name] for q in rows if name in q]
        line = f"  {name:>7} (n={len(R)}): "
        for k in ("ball_gap_l1", "far_gap_l1", "ball_beta", "far_beta", "local_beta", "local_cos", "ghost_up_beta", "ghost_up_cos",
                  "ghost_down_beta", "ghost_down_cos", "cw_share_y"):
            v = np.array([q[k] for q in R])
            line += f"\n      {k:>12} {v.mean():+.4f} ± {v.std() / np.sqrt(len(v)):.4f}  ({(v > 0).mean():.0%} > 0)"
        print(line)
    dst = fd / "surprise" / "gap_closed.json"
    dst.write_text(json.dumps(rows, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
