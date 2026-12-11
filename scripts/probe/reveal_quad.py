"""IntPhys-style quadruplet test on the reveal set (Garrido et al.-style surprise, own targets).

Per scene, four clips crossed 2x2, pixel-identical in pairs:
                    ball seen before (history)     no ball seen before
    ball at reveal  stop1   possible               appear1 impossible
    empty at reveal gone1   impossible             none    possible
plus exit1 (25 scenes): history, but the ball visibly left, empty at the reveal: possible.
Surprise S(v) = per-token L1 error of the prediction from v's context against v's OWN target (2.1: cached ViT-G
teacher; V-JEPA 2: its encoder on the full clip, layer-normed), averaged over a region. Decomposition:
    quad (interaction) = [S(gone1) + S(appear1)] - [S(stop1) + S(none)]    > 0: impossible more surprising
    history            = [S(gone1) + S(stop1)]   - [S(none) + S(appear1)]  having seen a ball
    content            = [S(stop1) + S(appear1)] - [S(none) + S(gone1)]    a ball in view at the reveal
    absence            =  S(gone1) - S(exit1)                              both saw a ball, both empty now;
                                                                           only gone1 is impossible
Two context schemes:
    rolling  context = tubelets < tc, predict the next --k, tc from onset-4 .. onset+10; pre = -4..0,
             post = +2..+10, score = post - pre (the swing) and post alone
    open     context ends at the onset tubelet (no wall motion seen), predict --horizon tubelets ahead;
             score = mean over the tubelets from the onset + 2 on
Shared targets ("_sh" keys): every clip is also scored against the target of its history-free twin (none's
for gone1 / none / exit1, appear1's for stop1 / appear1), only at target tubelets where the twins are
pixel-identical. A full-clip target encoder is bidirectional, so after the switch a clip's OWN target still
carries its past (the ball seen before); with shared targets only the predictions differ.
Regions: all tokens; 'ball' = tokens where stop1 and gone1 differ in pixels after the onset (where the ball
should be). Garrido-style pairwise accuracy = share of scenes with quad > 0.

    .venv/bin/python scripts/probe/reveal_quad.py out/reveal_v1 --model vjepa2_vit_large --res 256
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

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
QUAD = ("stop1", "appear1", "gone1", "none")


def combos(S):
    out = {}
    for sfx in ("", "_sh"):
        if "gone1" + sfx in S:
            T = {k[: len(k) - len(sfx)] if sfx else k: v for k, v in S.items() if (k.endswith(sfx) if sfx else not k.endswith("_sh"))}
            out.update({k + sfx: v for k, v in _combos(T).items()})
    return out


def _combos(S):
    out = dict(quad=S["gone1"] + S["appear1"] - S["stop1"] - S["none"],
               history=S["gone1"] + S["stop1"] - S["none"] - S["appear1"],
               content=S["stop1"] + S["appear1"] - S["none"] - S["gone1"])
    if "exit1" in S:
        out["absence"] = S["gone1"] - S["exit1"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and (d / "appear1" / "meta.json").exists())
    scenes = scenes[: a.limit] if a.limit else scenes
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    rows, t0 = [], time.time()
    for n, d in enumerate(scenes):
        p = json.loads((d / "none" / "meta.json").read_text())["params"]
        Tt = json.loads((d / "none" / "meta.json").read_text())["n_frames"] // 2
        t_on = (p["reveal"] - 1) // 2
        vs = list(QUAD) + (["exit1"] if (d / "EXIT1_OK").exists() else [])
        x = {v: load_video(d / v, a.res)[None].cuda() for v in vs}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is21:
                tgt = {v: torch.load(root / "teacher" / d.name / f"{v}.pt").cuda().float() for v in vs}
            else:
                tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in vs}
        dpx = (x["stop1"][0] - x["gone1"][0]).abs().amax(0)
        ball = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6
        ball[:t_on] = False
        ball = ball.flatten()
        twin = dict(gone1="none", none="none", exit1="none", stop1="appear1", appear1="appear1")
        same = lambda u, w: (x[u][0] - x[w][0]).abs().amax((0, 2, 3)).view(Tt, 2).amax(1) == 0
        ident = same("gone1", "none") & same("stop1", "appear1")
        if "exit1" in vs:
            ident &= same("exit1", "none")

        def scores(ctx_end, t_lo, t_hi):
            ctx = torch.arange(ctx_end * P, device="cuda")[None]
            tg = torch.arange(t_lo * P, t_hi * P, device="cuda")[None]
            S = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in vs:
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    q = (o[0] if isinstance(o, tuple) else o)[0].float()
                    S[v] = (q - tgt[v][tg[0]]).abs().mean(-1)
                    S[v + "_sh"] = (q - tgt[twin[v]][tg[0]]).abs().mean(-1)
            return S, tg[0]
        rec = dict(scene=d.name, delay=p["delay"], rolling={}, open={})
        for tc in range(max(0, t_on - 4), min(Tt - a.k + 1, t_on + 11)):
            S, idx = scores(tc, tc, tc + a.k)
            if not bool(ident[tc: tc + a.k].all()):
                S = {k: v for k, v in S.items() if not k.endswith("_sh")}
            bm = ball[idx]
            rec["rolling"][tc - t_on] = {f"{c}_{reg}": float(v.mean() if reg == "all" else v[bm].mean())
                                         for c, v in combos(S).items() for reg in ("all", "ball")
                                         if reg == "all" or bool(bm.any())}
        t_end = min(Tt, t_on + a.horizon)
        S, idx = scores(t_on, t_on, t_end)
        for i in range(t_end - t_on):
            sl = slice(i * P, (i + 1) * P)
            bm = ball[idx][sl]
            Si = S if bool(ident[t_on + i]) else {k: v for k, v in S.items() if not k.endswith("_sh")}
            rec["open"][i] = {f"{c}_{reg}": float(v[sl].mean() if reg == "all" else v[sl][bm].mean())
                              for c, v in combos(Si).items() for reg in ("all", "ball") if reg == "all" or bool(bm.any())}
        rows.append(rec)
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    print(f"\n{a.model}, {len(rows)} scenes (absence: {sum('absence_all' in r['open'].get(2, {}) for r in rows)}); own targets, x1e3, "
          f"mean ± s.e. (share > 0 = pairwise accuracy for quad / absence)")
    for scheme, pre, post in (("rolling swing", range(-4, 1), range(2, 11)), ("rolling post", None, range(2, 11)),
                              ("open", None, range(2, a.horizon))):
        print(f"  {scheme}")
        for c in ("quad", "history", "content", "absence", "quad_sh", "history_sh", "content_sh", "absence_sh"):
            cells = []
            for reg in ("all", "ball"):
                key = f"{c}_{reg}"
                vals = []
                for r in rows:
                    R = {int(k): v for k, v in r["rolling" if scheme != "open" else "open"].items()}
                    po = [R[k][key] for k in post if k in R and key in R[k]]
                    if not po:
                        continue
                    s = np.mean(po)
                    if pre is not None:
                        pr = [R[k][f"{c}_all"] for k in pre if k in R and f"{c}_all" in R[k]]
                        if not pr:
                            continue
                        s -= np.mean(pr)
                    vals.append(s * 1e3)
                v = np.array(vals)
                cells.append(f"{reg} {v.mean():+7.2f}±{v.std() / np.sqrt(len(v)):.2f} ({(v > 0).mean():4.0%})" if len(v) else f"{reg} -")
            print(f"    {c:>8}: " + "   ".join(cells))
    dst = root / f"reveal_quad_{a.model}.json"
    dst.write_text(json.dumps(rows))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
