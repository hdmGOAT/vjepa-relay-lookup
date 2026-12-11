"""Dimensionality of the object code: ablate a k-dim subspace at every layer >= l and see what survives.

Basis per layer = [shared direction, top PCs of the object tokens' difference] (subspace.py --bases_only),
estimated without the test scene's hue bin. Ablation = directional patching from the empty twin
(each token's component in span(Q) replaced by the empty video's at the same token). Control: a random
k-dim subspace, same edit.

Readouts at the last layer (B = object tokens, visible tubelets):
  ball_eff   mean_B ||h - h_empty|| / mean_B ||h_re - h_empty||
  loc_any    arg-max over the frame of ||h - h_empty|| within 1 patch of the object
  probe      a linear "object here?" probe (logistic, trained on clean single videos of OTHER scenes at the
             last layer: object tokens vs. background tokens) applied to the edited video: AUC object
             tokens vs. background. Tests whether a downstream linear reader still sees the object.

    .venv/bin/python scripts/probe/curve.py out/features/vjepa2_1_vit_large_384_r384 --per_bin 2 --from_layer 4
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
from perturb import Editor  # noqa: E402


def patch_sub(x, Q, ref):
    """Replace each token's component in span(Q) (orthonormal columns) by ref's."""
    return x + ((ref - x) @ Q) @ Q.T


def auc(pos, neg):
    s = torch.cat([pos, neg])
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, len(s) + 1, dtype=s.dtype, device=s.device)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train_probe(fd, metas, exclude, layer, n_scenes=40, rng=None):
    """Logistic probe on cached clean reappear features: object tokens vs background (other scenes)."""
    Xs, ys = [], []
    pool = [i for i in range(len(metas)) if i not in exclude]
    for i in rng.choice(pool, size=min(n_scenes, len(pool)), replace=False):
        r = torch.load(fd / f"{metas[i]['id']:04d}.pt", weights_only=False)
        L = r["labels"]
        Tt, G = L["obj_mask"].shape[:2]
        sel = r["sel"]
        tt, rr, cc = sel // (G * G), (sel // G) % G, sel % G
        vp = r["frame_labels"]["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        on = torch.tensor([bool(L["obj_mask"][t, a, b]) and bool(vis[t]) for t, a, b in zip(tt, rr, cc)])
        bg = r["sel_kind"] == 1
        X = r["feats"]["reappear"][layer].float()
        Xs += [X[on], X[bg]]
        ys += [torch.ones(int(on.sum())), torch.zeros(int(bg.sum()))]
    X, y = torch.cat(Xs).cuda(), torch.cat(ys).cuda()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    pw = (1 - y).sum() / y.sum()

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xn @ w + b, y, pos_weight=pw) + 1e-3 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda Z: ((Z - mu) / sd) @ w + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=2)
    ap.add_argument("--from_layer", type=int, default=4)
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    rng = np.random.default_rng(args.seed)
    Bz = torch.load(fd / "gcd" / "subspace_bases_all.pt", weights_only=False)
    bases, bins = Bz["bases"], Bz["bins"]
    metas = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)["meta"]
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * bins).astype(int), bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(bins)])
    L1 = 25
    last = L1 - 1
    probe = train_probe(fd, metas, set(pick.tolist()), last, rng=rng)

    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    enc = load_encoder(cfg["model"]).cuda()
    ed = Editor(enc)
    D = enc.embed_dim
    acc = {}
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        vp = s["labels"]["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        B = torch.nonzero((tl["obj_mask"] & vis[:, None, None]).flatten())[:, 0].cuda()
        dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 3, stride=1, padding=1)[:, 0] > 0
        Fb = torch.nonzero(~dil.flatten())[:, 0].cuda()
        op, vt = tl["obj_patch"], torch.nonzero(vis)[:, 0].tolist()
        x_re, x_em = s["video"]["reappear"][None].cuda(), s["video"]["empty"][None].cuda()
        H_re, H_em = ed.run(enc, x_re), ed.run(enc, x_em)
        he, hr = H_em[last].float(), H_re[last].float()
        den = (hr[B] - he[B]).norm(dim=-1).mean()

        def readout(name, h):
            d = h - he
            acc.setdefault((name, "ball_eff"), []).append(float(d[B].norm(dim=-1).mean() / den))
            sc = d.norm(dim=-1).view(Tt, G, G)
            hits = [max(abs(int(sc[t].flatten().argmax()) // G - int(op[t, 0])),
                        abs(int(sc[t].flatten().argmax()) % G - int(op[t, 1]))) <= 1 for t in vt]
            acc.setdefault((name, "loc_any"), []).append(float(np.mean(hits)))
            z = probe(h)
            acc.setdefault((name, "probe"), []).append(auc(z[B], z[Fb]))

        readout("clean", hr)
        for k in ks:
            Qs = {j: bases[(j, int(hbin[si]))][:, :k].float().cuda() for j in range(args.from_layer, L1)}
            g = torch.Generator().manual_seed(int(si) * 1000 + k)
            Rs = {j: torch.linalg.qr(torch.randn(D, k, generator=g))[0].cuda() for j in range(args.from_layer, L1)}
            for name, QQ in ((f"sub{k}", Qs), (f"rand{k}", Rs)):
                fns = {j: (lambda x, j=j, Q=QQ[j]: patch_sub(x, Q, H_em[j].float())) for j in QQ}
                readout(name, ed.run(enc, x_re, fns=fns)[last].float())
        del H_re, H_em
        el = time.time() - t0
        print(f"scene {n + 1}/{len(pick)} {el / (n + 1):.0f}s/scene", flush=True)
    rows = {f"{a}|{b}": [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))] for (a, b), v in acc.items()}
    out = fd / "gcd" / f"curve_from{args.from_layer}.json"
    out.write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick], ks=ks, rows=rows), indent=1))
    print(f"\nablate span(top-k object components) at every layer >= {args.from_layer}; readout at layer {last}")
    print(f"{'':>6} | {'object subspace: ball_eff loc_any probeAUC':<44} | random subspace: ball_eff loc_any probeAUC")
    g = lambda n, m: rows[f"{n}|{m}"][0]
    print(f"{'clean':>6} | {g('clean', 'ball_eff'):8.3f} {g('clean', 'loc_any'):7.3f} {g('clean', 'probe'):8.3f}")
    for k in ks:
        print(f"{'k=' + str(k):>6} | {g(f'sub{k}', 'ball_eff'):8.3f} {g(f'sub{k}', 'loc_any'):7.3f} {g(f'sub{k}', 'probe'):8.3f}"
              f"{'':<18} | {g(f'rand{k}', 'ball_eff'):8.3f} {g(f'rand{k}', 'loc_any'):7.3f} {g(f'rand{k}', 'probe'):8.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
