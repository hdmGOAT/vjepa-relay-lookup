"""Where does V-JEPA 2.1's location-specific memory of a hidden ball live? (no assumed direction)

Same setting as surprise.py at the expected reappearance: the context = tubelets < t_re (past only), the
predictor predicts the next --k tubelets, targets = cached ViT-G teacher features (--teacher) or the
encoder's own (V-JEPA 2). Memory readouts, same-target contrasts (see surprise.py):
    M_re(path), M_re(far), and the location-specific part  path - far.

1. Token-group erasure. In the reappear context pass, a group of context tokens is overwritten by the empty
   context's activations at EVERY layer (patch embedding included), so whatever those tokens carry is
   erased while every other token is left free. Groups:
     ball_px       tokens whose pixels differ from empty (the visible ball)        -> sanity: ~all memory
     prehide_all   every token before the ball is first fully hidden
     lastseen      the 2 tubelets just before hiding, minus ball_px
     hidden_all    every token while the ball is fully hidden
     hidden_path   the hidden trajectory (dilated 1 patch) during hiding
     hidden_edges  the wall's left/right edges (+-1 patch) during hiding, minus hidden_path
     hidden_other  the rest of the hidden-period tokens
     far_all       far background (outside the 5x5-dilated trajectory), all context tubelets
   hidden_all vs prehide_all asks whether the memory is MAINTAINED by tokens during the occlusion, or
   read by the predictor straight from the frames where the ball was last seen.
2. Subspace ablation (the ball's 32-dim object subspace from subspace.py, held out by hue, all context
   tokens, layers >= --from_layer) vs. a random 32-dim subspace, and the top-8 subspace.

    .venv/bin/python scripts/probe/loc_memory.py out/features/vjepa2_1_vit_large_384_r384 --teacher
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
from curve import patch_sub  # noqa: E402
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402
from perturb import Editor  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
GROUPS = ("ball_px", "prehide_all", "lastseen", "hidden_all", "hidden_path", "hidden_edges", "hidden_other", "far_all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--from_layer", type=int, default=8)
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", default="groups", choices=("groups", "followup"),
                    help="groups: token groups + subspaces; followup: ball tokens erased from layer l on, "
                         "pre-hiding non-ball tokens, and the 8 object components one at a time")
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    metas = V["meta"]
    rng = np.random.default_rng(args.seed)  # same scene pick as surprise.py
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(args.bins)])
    Bz = torch.load(fd / "gcd" / "subspace_bases_all.pt", weights_only=False)
    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, L1 = enc.embed_dim, len(enc.blocks) + 1
    ed = Editor(enc)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    if args.set == "groups":
        conds = ["none"] + list(GROUPS) + ["sub8", "sub32", "rand32"]
    else:
        conds = (["none", "sub8"] + [f"ball_from{l}" for l in (1, 4, 8, 12, 16, 20)] + ["prehide_nonball"]
                 + [f"comp{i}" for i in range(8)] + ["sub8_nomean"])
    res = {c: [] for c in conds}
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        t_re = s["meta"]["hidden"][1] // 2
        hid_t = torch.nonzero(tl["hidden"])[:, 0]
        h0 = int(hid_t[0]) if len(hid_t) else t_re  # D=2: may have no fully hidden tubelet; hidden groups empty
        if args.teacher:
            tdir = pathlib.Path(cfg["root"]) / "teacher" / pathlib.Path(metas[si]["dir"]).name
            tgt = {v: torch.load(tdir / f"{v}.pt").cuda().float() for v in x}
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in x}
        # token groups (global indices within the context)
        dpx = (x["reappear"][0] - x["empty"][0]).abs().amax(0)
        ball = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 3, stride=1, padding=1)[:, 0] > 0
        lane = F.max_pool2d(dil.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
        cols = torch.nonzero(occ.any(0))[:, 0]
        rows = occ.any(1)
        edge = torch.zeros(G, G, dtype=torch.bool)
        for c in (int(cols.min()), int(cols.max())):
            edge[rows, max(c - 1, 0): c + 2] = True
        T = torch.arange(Tt)[:, None, None].expand(Tt, G, G)
        inctx = T < t_re
        hidden = tl["hidden"][:, None, None].expand(Tt, G, G) & inctx
        pre = (T < h0) & inctx
        hp = dil & hidden
        he = edge[None] & hidden & ~hp
        grp = dict(ball_px=ball & inctx, prehide_all=pre, lastseen=((T >= h0 - 2) & (T < h0)) & ~ball,
                   hidden_all=hidden, hidden_path=hp, hidden_edges=he, hidden_other=hidden & ~hp & ~he,
                   far_all=(~lane)[None] & inctx, prehide_nonball=pre & ~ball)
        grp = {k: torch.nonzero(v.flatten())[:, 0].cuda() for k, v in grp.items()}
        ctx = torch.arange(t_re * P, device="cuda")[None]
        tg = torch.arange(t_re * P, (t_re + args.k) * P, device="cuda")[None]
        obj = dil[t_re: t_re + args.k].flatten().cuda()
        far = ~(F.max_pool2d(dil[t_re: t_re + args.k].float()[:, None], 5, stride=1, padding=2)[:, 0] > 0).flatten().cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            ed.fns, ed.out = None, []
            z_em = enc(x["empty"], masks=[ctx])
            H0 = ed.out[0].float()  # patch embedding, all tokens (masking happens after it)
            H = [H0] + [o.float() for o in ed.out[1:]]
            o = pred(z_em, [ctx], [tg])
            p_em = (o[0] if isinstance(o, tuple) else o)[0].float()
            gq = torch.Generator().manual_seed(int(si))
            R32 = torch.linalg.qr(torch.randn(D, 32, generator=gq))[0].cuda()
            row = {}
            for c in conds:
                if c == "none":
                    fns = None
                elif c in GROUPS or c == "prehide_nonball" or c.startswith("ball_from"):
                    idx = grp["ball_px" if c.startswith("ball_from") else c]
                    first = int(c[len("ball_from"):]) if c.startswith("ball_from") else 0  # 0 = embedding too

                    def mk(j, idx=idx):
                        def f(h):
                            h = h.clone()
                            h[idx] = H[j][idx]
                            return h
                        return f
                    fns = {j: mk(j) for j in range(first, L1)}
                else:
                    fns = {}
                    for j in range(args.from_layer, L1):
                        B8 = Bz["bases"][(j, int(hbin[si]))].float().cuda()
                        if c == "rand32":
                            Q = R32
                        elif c.startswith("comp"):
                            i_ = int(c[4:])
                            Q = B8[:, i_:i_ + 1]  # column 0 = the shared ball direction, then the top PCs
                        elif c == "sub8_nomean":
                            Q = B8[:, 1:8]
                        else:
                            Q = B8[:, :8 if c == "sub8" else 32]
                        fns[j] = (lambda h, j=j, Q=Q: patch_sub(h, Q, H[j]))
                ed.fns, ed.out = fns, []
                z = enc(x["reappear"], masks=[ctx])
                ed.fns = None
                o = pred(z, [ctx], [tg])
                p_re = (o[0] if isinstance(o, tuple) else o)[0].float()
                e = {(cv, tv): (pp - tgt[tv][tg[0]]).abs().mean(-1)
                     for cv, pp in (("re", p_re), ("em", p_em)) for tv in ("reappear", "empty")}
                r = {}
                for name, m in (("path", obj), ("far", far)):
                    r[f"Mre_{name}"] = float(e[("em", "reappear")][m].mean() - e[("re", "reappear")][m].mean())
                    r[f"Mem_{name}"] = float(e[("re", "empty")][m].mean() - e[("em", "empty")][m].mean())
                r["loc"] = r["Mre_path"] - r["Mre_far"]
                row[c] = r
            for c in conds:
                res[c].append(dict(row[c], duration=s["meta"]["duration"], sizes={k: int(len(v)) for k, v in grp.items()}))
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(pick)} D={s['meta']['duration']} loc none {row['none']['loc']:+.4f} "
              f"({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    base = {k: np.mean([r[k] for r in res["none"]]) for k in ("loc", "Mre_path", "Mre_far")}
    print(f"\n{len(pick)} scenes. location-specific memory (path - far M_re) and its parts; % of the unedited value")
    print(f"{'condition':>13} | {'path-far':>16} | {'M_re path':>16} | {'M_re far':>16} | loc>0")
    for c in conds:
        m = {k: np.mean([r[k] for r in res[c]]) for k in base}
        pos = np.mean([r["loc"] > 0 for r in res[c]])
        print(f"{c:>13} | {m['loc']:+.4f} ({m['loc'] / base['loc']:5.0%}) | {m['Mre_path']:+.4f} ({m['Mre_path'] / base['Mre_path']:5.0%}) |"
              f" {m['Mre_far']:+.4f} ({m['Mre_far'] / base['Mre_far']:5.0%}) | {pos:.0%}")
    tag = "_teacher" if args.teacher else ""
    out = fd / "surprise" / f"loc_memory{tag}{'' if args.set == 'groups' else '_' + args.set}.json"
    out.write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick], results=res), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
