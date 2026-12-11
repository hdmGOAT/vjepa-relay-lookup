"""Consequence test: does the predictor's open-loop reveal signal depend on the encoder's object memory?

Reveal set, open loop (context ends at the reveal onset; predict --horizon tubelets), shared targets, as in
reveal_quad.py. The four clips (stop1, appear1, gone1, none; + exit1) give
    quad    = [S(gone1) + S(appear1)] - [S(stop1) + S(none)]   impossible - possible
    history = [S(gone1) + S(stop1)]   - [S(none) + S(appear1)] having seen a ball
    content = [S(stop1) + S(appear1)] - [S(none) + S(gone1)]   a ball in view at the reveal (control)
    absence =  S(gone1) - S(exit1)
scored at the ball's spot ('ball' region) and over all tokens. Interventions, all inside the encoder or on its
output, the predictor untouched:
    none          baseline (reproduces reveal_quad.py open-loop *_sh numbers)
    patch_hidden  encoder outputs at context tubelets where a clip is pixel-identical to its history-free twin
                  (gone1/exit1 <- none, stop1 <- appear1) are replaced by the twin's: the memory carried by the
                  hidden-period tokens is deleted; the tokens where the ball was visible are kept
    patch_visible the complement: tubelets where the clip differs from its twin (ball visible) are replaced,
                  the hidden-period tokens (memory) are kept
    top4 / top12 / rand4_k / rand12_k  zero these encoder heads (gcd/head_sets.json of the base set) at every
                  token, the held-out ablation sets of circuit_sym.py
Retained share = intervention / none, per quantity.

    .venv/bin/python scripts/probe/reveal_quad_intervene.py out/reveal_v1 --model vjepa2_vit_large --res 256 \
        --head_sets out/features/vjepa2_vit_large_r256/gcd/head_sets.json
"""
import argparse
import ast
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
from reveal_quad import QUAD, _combos  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
TWIN = dict(gone1="none", none="none", exit1="none", stop1="appear1", appear1="appear1")


class HeadZero:
    def __init__(self, enc):
        self.ablate = {}
        H = enc.blocks[0].attn.num_heads
        hd = enc.embed_dim // H
        for l, b in enumerate(enc.blocks):
            def hook(m, i, _l=l):
                hs = self.ablate.get(_l)
                if not hs:
                    return None
                x = i[0].clone()
                x.view(*x.shape[:-1], H, hd)[..., hs, :] = 0
                return (x,)
            b.attn.proj.register_forward_pre_hook(hook)

    def set(self, pairs):
        self.ablate = {}
        for l, h in pairs or []:
            self.ablate.setdefault(int(l), []).append(int(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--head_sets", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and (d / "appear1" / "meta.json").exists())
    scenes = scenes[: a.limit] if a.limit else scenes
    hs = json.loads(pathlib.Path(a.head_sets).read_text())["sets"]
    hs = ast.literal_eval(hs) if isinstance(hs, str) else hs
    heads = {k.replace("_far", ""): v for k, v in hs.items() if k.endswith("_far") or "_far_" in k}
    heads = {k.replace("_far", ""): v for k, v in heads.items()}
    conds = ["none", "patch_hidden", "patch_visible"] + sorted(heads)
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    hz = HeadZero(enc)
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    rows, t0 = [], time.time()
    for n, d in enumerate(scenes):
        meta = json.loads((d / "none" / "meta.json").read_text())
        p, Tt = meta["params"], meta["n_frames"] // 2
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
        same = lambda u, w: (x[u][0] - x[w][0]).abs().amax((0, 2, 3)).view(Tt, 2).amax(1) == 0
        ident = same("gone1", "none") & same("stop1", "appear1")
        if "exit1" in vs:
            ident &= same("exit1", "none")
        t_end = min(Tt, t_on + a.horizon)
        ctx = torch.arange(t_on * P, device="cuda")[None]
        tg = torch.arange(t_on * P, t_end * P, device="cuda")[None]
        # per clip: context tubelets identical to its twin (hidden period) -> token mask over the context
        hid = {v: same(v, TWIN[v])[:t_on].repeat_interleave(P) for v in vs}
        rec = dict(scene=d.name, n_hidden_ctx={v: int(hid[v].sum()) // P for v in vs}, open={})
        for c in conds:
            hz.set(heads.get(c))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                z = {v: enc(x[v], masks=[ctx]) for v in vs}
                if c.startswith("patch"):
                    z0 = dict(z)
                    for v in vs:
                        if TWIN[v] == v:
                            continue
                        m = hid[v] if c == "patch_hidden" else ~hid[v]
                        zz = z0[v].clone()
                        zz[0, m] = z0[TWIN[v]][0, m]
                        z[v] = zz
                S = {}
                for v in vs:
                    o = pred(z[v], [ctx], [tg])
                    q = (o[0] if isinstance(o, tuple) else o)[0].float()
                    S[v] = (q - tgt[TWIN[v]][tg[0]]).abs().mean(-1)  # shared targets
            hz.set(None)
            out = {}
            for i in range(2, t_end - t_on):
                if not bool(ident[t_on + i]):
                    continue
                sl = slice(i * P, (i + 1) * P)
                bm = ball[tg[0]][sl]
                for k, v in _combos(S).items():
                    out.setdefault(f"{k}_all", []).append(float(v[sl].mean()))
                    if bool(bm.any()):
                        out.setdefault(f"{k}_ball", []).append(float(v[sl][bm].mean()))
            rec["open"][c] = {k: float(np.mean(v)) for k, v in out.items()}
        rows.append(rec)
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} hidden ctx tubelets {rec['n_hidden_ctx'].get('gone1')} "
              f"({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    print(f"\n{a.model}, {len(rows)} scenes, open loop, shared targets, x1e3: mean ± s.e. (share > 0) [retained vs none]")
    for q in ("quad", "history", "content", "absence"):
        for reg in ("ball", "all"):
            key = f"{q}_{reg}"
            base = np.array([r["open"]["none"].get(key, np.nan) for r in rows]) * 1e3
            print(f"  {key}")
            for c in conds:
                v = np.array([r["open"][c].get(key, np.nan) for r in rows]) * 1e3
                ok = ~np.isnan(v) & ~np.isnan(base)
                if not ok.any():
                    continue
                v_, b_ = v[ok], base[ok]
                print(f"    {c:>14}: {v_.mean():+7.2f}±{v_.std() / np.sqrt(len(v_)):.2f} ({(v_ > 0).mean():4.0%}) "
                      f"[{100 * v_.mean() / b_.mean():5.0f}%]  n={ok.sum()}")
    dst = root / f"reveal_quad_intervene_{a.model}.json"
    dst.write_text(json.dumps(rows))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
