"""Does the clip-wide flag count objects? V-JEPA 2 ViT-L on the multi-ball set (multi_scene.py).

Variants per scene: n0 (no balls), n1, n2, n3 (balls 0..k-1, all reappear), n2_v0 (leader never comes out),
n2_v1 (follower never comes out). All balls share one lane, so "far" = tokens outside the lane strip
(any ball's pixel-difference tokens, dilated by 2 patches).

1. count     flag_l(v) = mean over far tokens of (h_v - h_n0) . g_l, every layer (g_l from the single-ball set)
             bit -> n1 = n2 = n3;   counter -> n2 = 2 n1, n3 = 3 n1;  also against the balls' total visible area
2. vanish    flag in n2_v1 / n2_v0 vs n1 and n2
3. memory    predictor, context = tubelets before a ball's expected reappearance, next 2 tubelets as targets:
               first ball   (alone):          M_re = S(n0 > n1) - S(n1 > n1),   M_em = S(n1 > n0) - S(n0 > n0)
               second ball  (leader known):   M_re = S(n1 > n2) - S(n2 > n2),   M_em = S(n2 > n2_v1) - S(n1 > n2_v1)
             (ctx > tgt; S = mean L1 to layer_norm(encoder(full target clip))), on the ball's path and at far tokens.
             bit -> the second ball adds ~0 memory once the first is known.

    .venv/bin/python scripts/probe/multi_flag.py out/multi_v1 out/features/vjepa2_vit_large_r256
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kubric"))
from extract import REPO  # noqa: E402,F401
from occlusion_dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
import geometry  # noqa: E402

VARS = ("n0", "n1", "n2", "n3", "n2_v0", "n2_v1")


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def load_video(d, res):
    files = sorted(d.glob("rgba_*.png"))
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    x = torch.from_numpy(x).permute(3, 0, 1, 2).float() / 255.0
    if res != x.shape[-1]:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)


def disc_tokens(p, i, n, res, patch=16, tubelet=2):
    """(Tt, G, G) patches ball i's disc overlaps (last frame of each tubelet), ignoring occlusion."""
    q = dict(p, t_offset=p["t_offset"] + i * p["gap"])
    c, rad = geometry.object_pixels(q, n, res)
    last = np.arange(tubelet - 1, n, tubelet)
    c, rad = torch.tensor(c[last]), torch.tensor(rad[last])
    G = res // patch
    cen = (torch.arange(G) + 0.5) * patch
    dx = (c[:, 0, None] - cen[None]).abs().sub(patch / 2).clamp(min=0)
    dy = (c[:, 1, None] - cen[None]).abs().sub(patch / 2).clamp(min=0)
    return (dy[:, :, None] ** 2 + dx[:, None, :] ** 2) <= rad[:, None, None] ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("feat_dir", help="single-ball feature dir (for the flag directions)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--no_pred", action="store_true", help="encoder readouts only (e.g. V-JEPA 2.1 without its teacher)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--res", type=int, default=None, help="override the input resolution (resolution control)")
    ap.add_argument("--teacher", action="store_true",
                    help="V-JEPA 2.1: targets = cached ViT-G teacher features (teacher_cache.py), not the encoder's own")
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    res = args.res or cfg["res"]
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    gl = unit(unit(V["glob"].float()[:, 1:]).mean(0))
    gdirs = torch.cat([torch.zeros(1, gl.shape[1]), gl]).cuda()  # (L+1, D)
    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D = enc.embed_dim
    outs = []
    enc.patch_embed.register_forward_hook(lambda m, i, o: outs.append(o))
    for b in enc.blocks:
        b.register_forward_hook(lambda m, i, o: outs.append(o[0] if isinstance(o, tuple) else o))

    scenes = sorted(d for d in (pathlib.Path(args.root) / "scenes").iterdir() if (d / "DONE").exists())
    if args.teacher:  # only scenes whose teacher targets are cached
        scenes = [d for d in scenes if all((pathlib.Path(args.root) / "teacher" / d.name / f"{v}.pt").exists() for v in VARS)]
    rows = []
    t0 = time.time()
    for n_, d in enumerate(scenes):
        metas = {v: json.loads((d / v / "meta.json").read_text()) for v in VARS}
        p = metas["n3"]["params"]
        nF = metas["n3"]["n_frames"]
        x = {v: load_video(d / v, res)[None].cuda() for v in VARS}
        G = res // 16
        assert outs is not None
        Tt = nF // 2
        P = G * G
        # far = outside the lane strip
        dpx = (x["n3"][0] - x["n0"][0]).abs().amax(0)
        diff = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6
        lane = F.max_pool2d(diff.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        far = (~lane)[None].expand(Tt, G, G).flatten()
        H, tgt = {}, {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for v in VARS:
                outs.clear()
                z = enc(x[v])
                H[v] = torch.stack([o[0, far].float().mean(0) for o in outs])  # (L+1, D) far-token mean per layer
                if not args.no_pred:
                    if args.teacher:  # distilled 2.1 students predict the ViT-G teacher's features
                        tgt[v] = torch.load(pathlib.Path(args.root) / "teacher" / d.name / f"{v}.pt").cuda()  # fp16
                    else:
                        tgt[v] = F.layer_norm(z.float()[0], (D,))
                if v == "n0":
                    lastn0 = outs[-1][0].float()
                if v in ("n1", "n2", "n3"):
                    dd = outs[-1][0].float() - lastn0  # per-tubelet flag at the last layer
                    fm = far.view(Tt, P)
                    H[v + "_t"] = torch.stack([(dd.view(Tt, P, D)[t][fm[t]] @ gdirs[-1]).mean() for t in range(Tt)]).cpu()
        flag = {v: ((H[v] - H["n0"]) * gdirs).sum(-1).cpu().numpy() for v in VARS}  # (L+1,)
        cosn = {v: float(F.cosine_similarity(H[v][-1] - H["n0"][-1], H["n1"][-1] - H["n0"][-1], dim=0))
                for v in VARS if v != "n0"}
        area = {v: int(sum(sum(b["visible_px"]) for b in metas[v]["balls"])) for v in VARS}
        # predictor memory
        mem = {}
        for name, ball_i, (ctx_with, ctx_without), (t_has, t_lacks) in (
                ("first", 0, ("n1", "n0"), ("n1", "n0")),
                ("second", 1, ("n2", "n1"), ("n2", "n2_v1"))) if not args.no_pred else ():
            h1 = metas["n2"]["balls"][ball_i]["hidden_frames"][1]
            t_re = h1 // 2
            if t_re + args.k > Tt:
                continue
            ctx = torch.arange(t_re * P, device="cuda")[None]
            tg = torch.arange(t_re * P, (t_re + args.k) * P, device="cuda")[None]
            dil = F.max_pool2d(disc_tokens(p, ball_i, nF, res).float()[:, None], 3, stride=1, padding=1)[:, 0] > 0
            on = dil[t_re: t_re + args.k].flatten().cuda()
            off = far.view(Tt, P)[t_re: t_re + args.k].flatten().cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                pr = {}
                for cv in (ctx_with, ctx_without):
                    z = enc(x[cv], masks=[ctx])
                    o = pred(z, [ctx], [tg])
                    pr[cv] = (o[0] if isinstance(o, tuple) else o)[0].float()
            S = {(cv, tv): (pr[cv] - tgt[tv][tg[0]].float()).abs().mean(-1) for cv in pr for tv in (t_has, t_lacks)}
            for loc, m in (("path", on), ("far", off)):
                mem[f"{name}_Mre_{loc}"] = float(S[(ctx_without, t_has)][m].mean() - S[(ctx_with, t_has)][m].mean())
                mem[f"{name}_Mem_{loc}"] = float(S[(ctx_with, t_lacks)][m].mean() - S[(ctx_without, t_lacks)][m].mean())
        rows.append(dict(scene=d.name, duration=metas["n3"]["duration"], radius=p["radius"],
                         flag={v: flag[v].tolist() for v in VARS}, cos_with_n1=cosn, area=area, mem=mem,
                         flag_t={v: H[v + "_t"].tolist() for v in ("n1", "n2", "n3")}))
        del x, tgt, H
        outs.clear()
        torch.cuda.empty_cache()  # free each scene's 6 clips + targets (2.1 at 384 px otherwise runs out of memory)
        print(f"{d.name}: flag L24 n1 {flag['n1'][-1]:.1f} n2 {flag['n2'][-1]:.1f} n3 {flag['n3'][-1]:.1f} "
              f"n2_v1 {flag['n2_v1'][-1]:.1f} n2_v0 {flag['n2_v0'][-1]:.1f}  ({time.time() - t0:.0f}s)", flush=True)
    suffix = "_teacher" if args.teacher else ""
    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.root) / f"multi_flag_{cfg['model']}_r{res}{suffix}.json"
    out.write_text(json.dumps(rows, indent=1))
    report(rows)
    print(f"-> {out}")


def report(rows):
    F_ = {v: np.array([r["flag"][v] for r in rows]) for v in VARS}  # (S, L+1)
    L1 = F_["n1"].shape[1]
    print(f"\n{len(rows)} scenes. flag (far tokens, projection on the layer's single-ball flag direction), "
          f"and the ratio to one ball (mean of per-scene ratios)")
    print(f"{'layer':>5} | {'n1':>6} {'n2':>6} {'n3':>6} | n2/n1  n3/n1 | n2_v1/n1  n2_v0/n1")
    for l in [1, 2, 4, 6, 8, 12, 16, 20, 22, 23, 24]:
        if l >= L1:
            continue
        r = lambda v: np.mean(F_[v][:, l] / F_["n1"][:, l])
        print(f"{l:5d} | {F_['n1'][:, l].mean():6.1f} {F_['n2'][:, l].mean():6.1f} {F_['n3'][:, l].mean():6.1f} |"
              f" {r('n2'):5.2f}  {r('n3'):5.2f} |   {r('n2_v1'):5.2f}     {r('n2_v0'):5.2f}")
    c = {v: np.mean([r["cos_with_n1"][v] for r in rows]) for v in ("n2", "n3", "n2_v1", "n2_v0")}
    print("direction of the last-layer far shift vs. one ball's (cos): " + "  ".join(f"{k} {x:.3f}" for k, x in c.items()))
    a = np.array([[r["area"]["n1"], r["flag"]["n1"][-1]] for r in rows])
    if len(a) > 2:
        print(f"one ball: flag vs its visible area across scenes, r = {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f}")
    allv = np.array([[r["area"][v], r["flag"][v][-1]] for r in rows for v in ("n1", "n2", "n3")])
    print(f"n1..n3 pooled: flag vs total visible area, r = {np.corrcoef(allv[:, 0], allv[:, 1])[0, 1]:+.2f}")
    keys = sorted({k for r in rows for k in r["mem"]})
    if not keys:
        return
    print("\npredictor memory (positive = remembers; mean, and % of scenes > 0)")
    for k in keys:
        x = np.array([r["mem"][k] for r in rows if k in r["mem"]])
        print(f"  {k:18s} {x.mean():+.4f}  ({(x > 0).mean():.0%}, n={len(x)})")


if __name__ == "__main__":
    main()
