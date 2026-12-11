"""Why does V-JEPA 2 notice one of two balls missing at the reveal, if its encoder flag barely counts?

Reveal set (reveal_scene.py), the swing of reveal_surprise.py: dS = S(impossible ctx -> possible tgt) -
S(possible ctx -> possible tgt), averaged after the wall falls (onset +2 .. +10) minus before it moves
(-4 .. 0), all tokens. The impossible context's encoder pass is edited, against the matched possible clip's
activations at the same context (no edit to the possible one):
    flag    every token's component along the clip-wide flag direction g_l (perturb.py's global direction,
            from the occlusion set) replaced by the possible clip's, at every layer 1..L
    rand    the same along a random unit direction per layer (control)
    erase   the tokens where the impossible clip's pixels differ from the possible clip's before the switch
            (the extra ball while visible) set to the possible clip's activations at every layer incl. the
            patch embedding, i.e. the extra ball is erased from the context
    both    flag + erase
Pairs: vanish2 = gone2_1 vs stop1 (one of two missing; erase = the second ball), vanish1 = gone1 vs none
(erase = the only ball).
If "flag" removes the vanish2 swing, the flag's magnitude carries the count; if only "erase" does, the
predictor reads the extra ball's own history from the context.

    .venv/bin/python scripts/probe/reveal_mech.py out/reveal_v1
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
from multi_flag import load_video  # noqa: E402
from perturb import Editor, unit  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
PAIRS = dict(vanish2=("gone2_1", "stop1"), vanish1=("gone1", "none"))
CONDS = ("none", "flag", "rand", "erase", "both")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--feat_dir", default="out/features/vjepa2_vit_large_r256", help="for the flag directions")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    V = torch.load(pathlib.Path(a.feat_dir) / "gcd" / "vectors.pt", weights_only=False)
    gd = unit(unit(V["glob"].float()[:, 1:]).mean(0))  # (L, D), layers 1..L
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, L, G = enc.embed_dim, len(enc.blocks), a.res // 16
    P = G * G
    gdirs = [None] + [gd[l].cuda() for l in range(L)]
    gen = torch.Generator().manual_seed(a.seed)
    rdirs = [None] + [unit(torch.randn(D, generator=gen)).cuda() for _ in range(L)]
    ed = Editor(enc)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    rows, t0 = [], time.time()
    for n, d in enumerate(scenes):
        meta = json.loads((d / "none" / "meta.json").read_text())
        p, nf = meta["params"], meta["n_frames"]
        Tt = nf // 2
        t_on = (p["reveal"] - 1) // 2
        lastvis = max(max([f for f, v in enumerate(b["visible_px"][: p["switch"] - 1]) if v > 0] or [0])
                      for v in ("stop2",) for b in json.loads((d / v / "meta.json").read_text())["balls"])
        t_hid = lastvis // 2 + 1
        vs = {v for pr in PAIRS.values() for v in pr}
        x = {v: load_video(d / v, a.res)[None].cuda() for v in vs}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in ("stop1", "none")}
        rec = dict(scene=d.name, delay=p["delay"], rel={})
        for tc in range(max(t_hid, t_on - 4), min(Tt - a.k + 1, t_on + 11)):
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, (tc + a.k) * P, device="cuda")[None]
            r = {}
            for pr, (imp, pos) in PAIRS.items():
                dpx = (x[imp][0] - x[pos][0]).abs().amax(0)
                extra = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6)
                extra[(p["switch"] - 1) // 2:] = False
                idx = torch.nonzero(extra.flatten()[: tc * P])[:, 0].cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    ed.fns, ed.out = None, []
                    z = enc(x[pos], masks=[ctx])
                    H = [o.float() for o in ed.out]
                    o = pred(z, [ctx], [tg])
                    p_pos = (o[0] if isinstance(o, tuple) else o)[0].float()
                    y = tgt[pos][tg[0]]
                    e_pos = (p_pos - y).abs().mean(-1).mean()
                    for c in CONDS:
                        fns = {}
                        if c in ("flag", "rand", "both"):
                            dirs = rdirs if c == "rand" else gdirs
                            for j in range(1, L + 1):
                                fns[j] = (lambda h, j=j, u=dirs[j]: h + ((H[j] - h) @ u)[:, None] * u[None])
                        if c in ("erase", "both"):
                            for j in range(0, L + 1):
                                prev = fns.get(j)

                                def f(h, j=j, prev=prev):
                                    h = prev(h) if prev else h.clone()
                                    if len(idx):
                                        h[idx] = H[j][idx]
                                    return h
                                fns[j] = f
                        ed.fns, ed.out = (fns or None), []
                        z = enc(x[imp], masks=[ctx])
                        ed.fns = None
                        o = pred(z, [ctx], [tg])
                        p_imp = (o[0] if isinstance(o, tuple) else o)[0].float()
                        r[f"{pr}_{c}"] = float((p_imp - y).abs().mean(-1).mean() - e_pos)
                    del H
            rec["rel"][tc - t_on] = r
        rows.append(rec)
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    print(f"\n{a.model}, {len(rows)} scenes. swing = dS after the wall falls (+2..+10) - before it moves (-4..0), "
          f"x1e3, mean ± s.e.; % of the unedited swing")
    out = {}
    for pr in PAIRS:
        base = None
        for c in CONDS:
            sw = []
            for r in rows:
                rel = {int(k): v for k, v in r["rel"].items()}
                pre = [rel[k][f"{pr}_{c}"] for k in range(-4, 1) if k in rel]
                post = [rel[k][f"{pr}_{c}"] for k in range(2, 11) if k in rel]
                if pre and post:
                    sw.append((np.mean(post) - np.mean(pre)) * 1e3)
            sw = np.array(sw)
            base = sw.mean() if c == "none" else base
            out[f"{pr}_{c}"] = sw.tolist()
            print(f"  {pr} {c:>5}: swing {sw.mean():+6.2f} ± {sw.std() / np.sqrt(len(sw)):.2f}  ({sw.mean() / base:5.0%})  >0 in {np.mean(sw > 0):.0%}")
    dst = root / f"reveal_mech_{a.model}.json"
    dst.write_text(json.dumps(dict(swings=out, scenes=rows)))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
