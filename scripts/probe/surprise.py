"""Predictor surprise around the occlusion, with optional ablation of the object direction in the context.

V-JEPA 2 only: its predictor is trained to predict its own (target) encoder's features. (The distilled
V-JEPA 2.1 ViT-L/B predictors predict the ViT-G teacher's features, which we do not have.)

For each context end tc (in tubelets), the encoder sees only tubelets < tc (later tokens are dropped
before the transformer, as in training, so nothing leaks from the future). The predictor predicts the
next --k tubelets; the target is layer_norm(encoder(full clip)) at those tokens. Surprise = mean L1.

  S_all     over every target token
  S_obj     over target tokens on the object's trajectory (dilated by 1 patch), i.e. where the ball is
            (or would be) during the predicted tubelets

Every context (reappear / vanish / empty) is scored against every target. Comparing different targets
is confounded by content (a ball is harder to predict than background: reappear and vanish have identical
contexts, hence identical predictions, at the reappearance), so the readouts are same-target contrasts:
  M_re = S(empty ctx > reappear tgt) - S(ball ctx > reappear tgt)   having seen the ball helps predict it
  M_em = S(ball ctx > empty tgt)     - S(empty ctx > empty tgt)     having seen it makes absence surprising
both > 0 = the model carries the hidden object; their decay with time hidden = how long it lasts.

--ablate edits the context pass at every layer >= --from_layer: each token's component along the
direction is replaced by the empty context's at the same token (local / global / both / rand).

    .venv/bin/python scripts/probe/surprise.py out/features/vjepa2_vit_large_r256 --per_bin 3 --ablate none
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
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402
from perturb import Editor, patch_dir, unit  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--k", type=int, default=2, help="tubelets predicted per context end")
    ap.add_argument("--ablate", default="none", choices=("none", "local", "global", "both", "rand"))
    ap.add_argument("--from_layer", type=int, default=8)
    ap.add_argument("--min_ctx", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--teacher", action="store_true",
                    help="V-JEPA 2.1 students: targets = cached ViT-G teacher features (teacher_cache.py)")
    ap.add_argument("--print_scenes", action="store_true", help="print the picked scene dirs and exit")
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    assert cfg["model"].startswith("vjepa2_vit") or args.teacher, "distilled 2.1 models need --teacher targets"
    rng = np.random.default_rng(args.seed)
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    LOC, GLO, metas = V["local"], V["glob"], V["meta"]
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(args.bins)])
    L1, D = LOC.shape[1], LOC.shape[2]
    if args.print_scenes:
        print(",".join(pathlib.Path(metas[i]["dir"]).name for i in pick))
        return
    W = {b: unit(unit(LOC[hbin != b]).mean(0)).cuda() for b in range(args.bins)}
    Gd = {b: unit(unit(GLO[hbin != b]).mean(0)).cuda() for b in range(args.bins)}
    Rd = unit(torch.randn(L1, D, generator=torch.Generator().manual_seed(args.seed))).cuda()

    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    ed = Editor(enc)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    tag = args.tag or (args.ablate if args.ablate == "none" else f"{args.ablate}_from{args.from_layer}")
    tag += "_teacher" if args.teacher else ""
    out_rows = []
    t0 = time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        dil = F.max_pool2d(tl["obj_mask"].float()[:, None], 3, stride=1, padding=1)[:, 0] > 0  # (Tt, G, G)
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "vanish", "empty")}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if args.teacher:  # distilled students predict the ViT-G teacher's (layer-normed) features
                tdir = pathlib.Path(cfg["root"]) / "teacher" / pathlib.Path(metas[si]["dir"]).name
                tgt = {v: torch.load(tdir / f"{v}.pt").cuda().float() for v in x}
            else:
                tgt = {v: F.layer_norm(ed.run(enc, x[v])[-1].float(), (D,)) for v in x}  # final layer = encoder output
        b = hbin[si]
        dirs = dict(local=[W[b]], global_=[Gd[b]], both=[W[b], Gd[b]], rand=[Rd[None].expand(1, L1, D)[0]]).get(
            "global_" if args.ablate == "global" else args.ablate, [])
        rec = dict(id=int(metas[si]["id"]), duration=s["meta"]["duration"], hidden=s["meta"]["hidden"],
                   switch=s["meta"]["switch_frame"], hue=float(hue[si]), tc=[], S_all={}, S_obj={}, S_far={})
        for tc in range(args.min_ctx, Tt - args.k + 1):
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, (tc + args.k) * P, device="cuda")[None]
            obj = dil[tc: tc + args.k].flatten().cuda()
            far = ~(F.max_pool2d(dil[tc: tc + args.k].float()[:, None], 5, stride=1, padding=2)[:, 0] > 0).flatten().cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ed.fns, ed.out = None, []
                z_em = enc(x["empty"], masks=[ctx])
                ed.out[0] = ed.out[0][ctx[0]]  # patch_embed sees all tokens; masking happens after it
                H_em = torch.stack(ed.out)  # context-only empty run, every layer (reference for ablation)
                Z = {"empty": z_em}
                for v in ("reappear", "vanish"):
                    fns = None
                    if dirs:
                        fns = {}
                        for j in range(args.from_layer, L1):
                            def f(h, j=j):
                                r = H_em[j].float()
                                for d in dirs:
                                    h = patch_dir(h, d[j], r)
                                return h
                            fns[j] = f
                    ed.fns, ed.out = fns, []
                    Z[v] = enc(x[v], masks=[ctx])
                ed.fns = None
                for ctxv in ("reappear", "vanish", "empty"):
                    p = pred(Z[ctxv], [ctx], [tg])
                    p = (p[0] if isinstance(p, tuple) else p)[0].float()
                    for tgv in ("reappear", "vanish", "empty"):
                        err = (p - tgt[tgv][tg[0]]).abs().mean(-1)  # per target token
                        key = f"{ctxv}>{tgv}"
                        rec["S_all"].setdefault(key, []).append(float(err.mean()))
                        rec["S_obj"].setdefault(key, []).append(float(err[obj].mean()) if obj.any() else float("nan"))
                        rec["S_far"].setdefault(key, []).append(float(err[far].mean()))
            rec["tc"].append(tc)
        out_rows.append(rec)
        el = time.time() - t0
        print(f"[{tag}] scene {n + 1}/{len(pick)} ({rec['id']:04d} D={rec['duration']}) {el / (n + 1):.0f}s/scene", flush=True)
    od = fd / "surprise"
    od.mkdir(exist_ok=True)
    (od / f"{tag}.json").write_text(json.dumps(dict(args=vars(args), scenes=out_rows), indent=1))
    summarize(out_rows, args.k, tag)
    print(f"-> {od}/{tag}.json")


def reappear_tc(rec):
    """First context end whose targets include the first visible-again tubelet."""
    h1 = rec["hidden"][1]  # last fully hidden frame (1-based)
    t_re = h1 // 2          # tubelet holding frame h1 + 1 (0-based tubelet index of frame h1+1 is h1 // 2)
    return t_re


def memory_effects(r, i, key="S_obj"):
    """Same-target contrasts at context end index i (positive = the earlier sight of the ball matters).
      M_re : S(empty ctx > reappear tgt) - S(ball ctx > reappear tgt)   seeing the ball helps predict its return
      M_em : S(ball ctx > empty tgt)     - S(empty ctx > empty tgt)     seeing the ball makes absence surprising
    ball ctx = the reappear context (identical to vanish's until the switch + hidden frames)."""
    S = {k_: v[i] for k_, v in r[key].items()}
    return S["empty>reappear"] - S["reappear>reappear"], S["reappear>empty"] - S["empty>empty"]


def summarize(rows, k, tag):
    print(f"\n[{tag}] same-target memory effects at the expected reappearance (positive = remembers)")
    print(f"{'D':>3} | on the path: M_re  M_em | far background: M_re  M_em | path - far: M_re (>0)   M_em (>0)")
    by = {}
    for r in rows:
        t = reappear_tc(r)
        if t not in r["tc"]:
            continue
        i = r["tc"].index(t)
        by.setdefault(r["duration"], []).append(memory_effects(r, i, "S_obj") + memory_effects(r, i, "S_far"))
    for d in sorted(by):
        x = np.array(by[d])
        dr, de = x[:, 0] - x[:, 2], x[:, 1] - x[:, 3]
        print(f"{d:3d} |       {x[:, 0].mean():+.4f} {x[:, 1].mean():+.4f} |       {x[:, 2].mean():+.4f} {x[:, 3].mean():+.4f} |"
              f"   {dr.mean():+.4f} ({(dr > 0).mean():.0%})  {de.mean():+.4f} ({(de > 0).mean():.0%})")
    # decay: only contexts that end before the ball is visible again
    print(f"\n[{tag}] path-minus-far memory vs. context end (tubelets after the first fully hidden one), "
          f"contexts ending no later than the reappearance")
    dec = {}
    for r in rows:
        h0, t_re = (r["hidden"][0] - 1) // 2, reappear_tc(r)
        for i, tc in enumerate(r["tc"]):
            if tc <= t_re:
                a = memory_effects(r, i, "S_obj")
                b = memory_effects(r, i, "S_far")
                dec.setdefault(tc - h0, []).append((a[0] - b[0], a[1] - b[1], b[0], b[1]))
    for rel in sorted(dec):
        if -4 <= rel <= 13:
            x = np.array(dec[rel])
            print(f"  {rel:+3d}: path-far M_re {x[:, 0].mean():+.4f}  M_em {x[:, 1].mean():+.4f} | far M_re {x[:, 2].mean():+.4f}"
                  f"  M_em {x[:, 3].mean():+.4f}  (n={len(x)})")


if __name__ == "__main__":
    main()
