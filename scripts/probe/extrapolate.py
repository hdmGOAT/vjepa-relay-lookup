"""Where does the predictor expect a hidden ball to be? (input to the extrapolation visualisation)

For each scene the encoder sees only the tubelets before the ball is fully hidden (context end = h0), and
the predictor predicts every later tubelet up to --after tubelets past the reappearance. The expectation map
is the change in the prediction caused by having seen the ball:
    d(t, r, c) = || pred(reappear ctx)[t, r, c] - pred(empty ctx)[t, r, c] ||_2
No targets are needed; the contexts differ only in the ball (pixel-matched). Alongside it the per-token
memory map  m = |pred(empty ctx) - y| - |pred(reappear ctx) - y|  against the reappear target y (ViT-G teacher
for 2.1 when cached, else the model's own encoder of the full clip), x1e3; > 0 = seeing the ball helps here. Per target tubelet the map is
reduced to a column profile over the ball's lane (its row +-1), minus the median over the other rows (the
clip-wide part, e.g. V-JEPA 2's flag), and normalised by the profile's peak at the first predicted tubelet.

    .venv/bin/python scripts/probe/extrapolate.py out/features/vjepa2_1_vit_large_384_r384
    .venv/bin/python scripts/probe/extrapolate.py out/features/vjepa2_vit_large_r256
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
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=6)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--after", type=int, default=6, help="tubelets predicted past the reappearance")
    ap.add_argument("--min_hidden", type=int, default=3, help="min fully hidden tubelets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="open", choices=("open", "rolling"),
                    help="open: one context ending at h0, predict all later tubelets; rolling: context end tc "
                         "from h0 on, predict the next --k tubelets, keep the first")
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    metas = V["meta"]
    rng = np.random.default_rng(a.seed)
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * a.bins).astype(int), a.bins - 1)
    ok = np.array([m["hidden"][1] - m["hidden"][0] >= 2 * a.min_hidden + 2 for m in metas])
    if "2_1" in cfg["model"]:  # distilled students predict teacher features: only scenes with cached targets
        troot = pathlib.Path(cfg["root"]) / "teacher"
        ok &= np.array([(troot / pathlib.Path(m["dir"]).name / "reappear.pt").exists() for m in metas])
    pick = np.concatenate([rng.choice(np.flatnonzero((hbin == b) & ok), size=min(a.per_bin, ((hbin == b) & ok).sum()),
                                      replace=False) for b in range(a.bins)])
    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    out, t0 = [], time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        hid_t = torch.nonzero(tl["hidden"])[:, 0]
        h0, h1 = int(hid_t[0]), int(hid_t[-1])  # first / last fully hidden tubelet
        t_end = min(Tt, h1 + 1 + a.after)
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        tdir = pathlib.Path(cfg["root"]) / "teacher" / pathlib.Path(metas[si]["dir"]).name
        if "2_1" in cfg["model"]:  # V-JEPA 2.1: ViT-G teacher targets
            tgt = torch.load(tdir / "reappear.pt").cuda().float()
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tgt = F.layer_norm(enc(x["reappear"]).float()[0], (enc.embed_dim,))

        def run(tc, n_t):
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, (tc + n_t) * P, device="cuda")[None]
            p = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in x:
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    p[v] = (o[0] if isinstance(o, tuple) else o)[0].float()
            dd = (p["reappear"] - p["empty"]).norm(dim=-1).view(n_t, G, G).cpu()
            y = tgt[tg[0]]
            mm = ((p["empty"] - y).abs().mean(-1) - (p["reappear"] - y).abs().mean(-1)).view(n_t, G, G).cpu()
            return dd, mm
        if a.mode == "open":
            d, m = run(h0, t_end - h0)
        else:
            t_end = min(t_end, Tt - a.k + 1)
            r = [run(tc, a.k) for tc in range(h0, t_end)]
            d, m = torch.stack([q[0][0] for q in r]), torch.stack([q[1][0] for q in r])
        row = int(tl["obj_patch"][h0 - 1, 0])
        lane = torch.zeros(G, dtype=torch.bool)
        lane[max(row - 1, 0): row + 2] = True
        base = d[:, ~lane, :].flatten(1).median(1).values
        prof = d[:, lane, :].mean(1) - base[:, None]  # (t, G)
        prof = prof / prof[0].max().clamp(min=1e-6)
        mprof = m[:, lane, :].mean(1) - m[:, ~lane, :].flatten(1).median(1).values[:, None]
        tr = h1 + 1 - h0  # first emerging tubelet, relative
        c = s["labels"]["centre_px"][torch.arange(1, Tt * 2, 2)][:, 0] / 16 - 0.5  # true column (patch units)
        occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
        cols = torch.nonzero(occ.any(0))[:, 0]
        out.append(dict(id=int(metas[si]["id"]), duration=s["meta"]["duration"], G=G, h0=h0, h1=h1, t_end=t_end,
                        true_col=[round(float(v), 2) for v in c[h0 - 1: t_end]],  # from last-seen tubelet h0-1
                        wall=[int(cols.min()), int(cols.max())], base=[round(float(v), 4) for v in base],
                        prof=[[round(float(v), 3) for v in r] for r in prof],
                        mprof=[[round(float(v) * 1e3, 3) for v in r] for r in mprof], row=row,
                        dmap_re=[[round(float(v), 3) for v in r] for r in d[tr]],
                        mmap_re=[[round(float(v) * 1e3, 3) for v in r] for r in m[tr]]))
        del x, d, m, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(pick)} D={s['meta']['duration']} hidden tubelets {h0}-{h1} "
              f"({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    dst = fd / "surprise" / f"extrapolate_{a.mode}.json"
    dst.write_text(json.dumps(dict(model=cfg["model"], scenes=out)))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
