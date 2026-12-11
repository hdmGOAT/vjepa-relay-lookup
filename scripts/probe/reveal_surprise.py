"""Reveal surprise: the wall falls while the balls must still be behind it (reveal_scene.py). Is the predictor
surprised when a ball that must be there is not?

For each scene and context end tc (in tubelets, around the first moving frame of the wall), the encoder sees
tubelets < tc only and the predictor predicts the next --k tubelets. Per target token, L1 error against target
features (V-JEPA 2.1: cached ViT-G teacher; V-JEPA 2: its own encoder on the full clip).

Matched pairs are pixel-identical from the switch (the frame before the wall moves) on; they differ only in
what was seen before:
    vanish1 = gone1 vs none       one ball went behind and is not there   vs   there never was a ball
    vanish2 = gone2_1 vs stop1    two went behind, one is there           vs   only one ever went behind
Surprise contrast, same target for both (the possible clip's, so target content and any leak in the
bidirectional target encoder cancel):
    dS = S(impossible ctx -> possible tgt) - S(possible ctx -> possible tgt)
> 0: having seen the extra ball makes the (identical) revealed scene harder to predict = surprise at absence.
Also with each clip scored on its own target (Garrido-style, dS_own). Regions: all tokens; the wall's upright
box (dilated 1 patch); 'ball' = tokens where the possible-for-the-extra-ball clip (stop1 for vanish1, stop2 for
vanish2) differs in pixels from the matched impossible clip after the switch, i.e. where the missing ball
should have been revealed.

    .venv/bin/python scripts/probe/reveal_surprise.py out/reveal_v1 --model vjepa2_1_vit_large_384 --res 384
    .venv/bin/python scripts/probe/reveal_surprise.py out/reveal_v1 --model vjepa2_vit_large --res 256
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
from multi_flag import load_video  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
VARS = ("none", "stop1", "gone1", "stop2", "gone2_1")
PAIRS = dict(vanish1=("gone1", "none", "stop1"), vanish2=("gone2_1", "stop1", "stop2"),  # impossible, matched, ball-ref
             null1=("exit1", "none", "stop1"))  # null: a ball went behind, came out and left the frame; nothing missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--before", type=int, default=8)
    ap.add_argument("--after", type=int, default=10)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    rows, t0 = [], time.time()
    for n, d in enumerate(scenes):
        meta = json.loads((d / "none" / "meta.json").read_text())
        p, nf = meta["params"], meta["n_frames"]
        Tt = nf // 2
        t_on = (p["reveal"] - 1) // 2   # tubelet holding the first moving frame
        t_sw = (p["switch"] - 1) // 2   # tubelet holding the switch frame
        vars_ = [v for v in VARS + ("exit1",) if (d / v / "meta.json").exists() and (v != "exit1" or (d / "EXIT1_OK").exists())]
        pairs = {k: v for k, v in PAIRS.items() if all(u in vars_ for u in v)}
        x = {v: load_video(d / v, a.res)[None].cuda() for v in vars_}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is21:
                tgt = {v: torch.load(root / "teacher" / d.name / f"{v}.pt").cuda().float() for v in vars_}
            else:
                tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in vars_}
        wall = occluder_tokens(dict(occ_width=p["occ_width"]), a.res, G, Tt).view(Tt, G, G)
        wall = (F.max_pool2d(wall.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0).flatten().cuda()
        ballm = {}
        for pr, (imp, mat, ref) in pairs.items():
            dpx = (x[ref][0] - x[imp][0]).abs().amax(0)  # (T, H, W)
            m = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6
            m[: t_on] = False  # only the revealed ball, not the balls seen before hiding
            ballm[pr] = m.flatten()
        # baseline: start once every ball is out of sight in all clips (targets pixel-identical within each pair
        # from there on), so the pre-reveal contrast (= the flag / "not coming out") is measured too
        def lastvis(vs):
            return max(max([f for f, v in enumerate(b["visible_px"][: p["switch"] - 1]) if v > 0] or [0])
                       for v in vs for b in json.loads((d / v / "meta.json").read_text())["balls"])
        # per pair: the first tubelet entirely after the last frame any ball of the pair is visible (0-based)
        t_hid = {pr: lastvis(v[:2]) // 2 + 1 for pr, v in pairs.items()}
        rec = dict(scene=d.name, delay=p["delay"], t_on=t_on, t_sw=t_sw, t_hid=t_hid, rel={})
        for tc in range(max(min(t_hid.values()), t_on - a.before), min(Tt - a.k + 1, t_on + a.after + 1)):
            ctx = torch.arange(tc * P, device="cuda")[None]
            tg = torch.arange(tc * P, (tc + a.k) * P, device="cuda")[None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                pr_ = {}
                for v in vars_:
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    pr_[v] = (o[0] if isinstance(o, tuple) else o)[0].float()
            e = lambda c, t: (pr_[c] - tgt[t][tg[0]]).abs().mean(-1)
            r = {}
            for pr, (imp, mat, ref) in pairs.items():
                if tc < t_hid[pr]:
                    continue
                shared = e(imp, mat) - e(mat, mat)
                own = e(imp, imp) - e(mat, mat)
                bm = ballm[pr][tg[0]]
                for reg, m in (("all", None), ("wall", wall[tg[0]]), ("ball", bm)):
                    if m is not None and not bool(m.any()):
                        continue
                    r[f"{pr}_{reg}"] = float(shared.mean() if m is None else shared[m].mean())
                    r[f"{pr}_{reg}_own"] = float(own.mean() if m is None else own[m].mean())
            rec["rel"][tc - t_on] = r
        rows.append(rec)
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} delay {p['delay']} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    rels = sorted({k for r in rows for k in r["rel"]})
    print(f"\n{a.model}, {len(rows)} scenes. dS = S(impossible ctx) - S(matched possible ctx), same (possible) target, "
          f"x1e3; context ends at tubelet onset + rel, targets = next {a.k}; mean ± s.e. (share > 0)")
    for pr in PAIRS:
        print(f"  {pr}: {PAIRS[pr][0]} vs {PAIRS[pr][1]}")
        print(f"   {'rel':>4} | {'all':>18} | {'wall':>18} | {'ball (where it should be)':>26} | ball, own targets")
        for rel in rels:
            cells = []
            for reg in ("all", "wall", "ball", "ball_own"):
                key = f"{pr}_{reg}"
                v = np.array([r["rel"][rel][key] for r in rows if rel in r["rel"] and key in r["rel"][rel]]) * 1e3
                cells.append(f"{v.mean():+7.2f}±{v.std() / np.sqrt(len(v)):.2f} ({(v > 0).mean():4.0%})" if len(v) else " " * 18)
            print(f"   {rel:+4d} | " + " | ".join(cells))
    dst = root / f"reveal_surprise_{a.model}{a.tag}.json"
    dst.write_text(json.dumps(rows))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
