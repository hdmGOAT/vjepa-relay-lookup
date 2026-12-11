"""Belief probe with a pixel occluder (variant of belief_probe.py, Xie & Alanwar's probe).

Same scenes, but the ball is hidden by an opaque wall, not by dropping tokens: at the event a wall drops in over the
trajectory (x >= ball_x(event) - R - 4, y >= 190 - R - 30, so it extends above the band and its removal is visible)
and is removed at tubelet t_c = event + d (d in --delays tubelets). While the wall is up the worlds are pixel-identical
(present: the ball continues / stays; absent: removed at the event; never: no ball). From t_c on the band tokens are
dropped from the context and the predictor infers them.
    past: context = tubelets < t_c (all tokens) + tubelet t_c outside the band
    xie : context = tubelets < t_c + every later tubelet outside the band
Decisions at t_c and t_c + 1 (region: R+8 px box at the true ball position), references = full clip of the present /
absent world with the same wall (V-JEPA 2: layer-normed own encoder; 2.1: layer-normed ViT-G teacher).
Interventions: none, patch_hidden (wall-period tubelets <- never world), patch_visible (pre-event tubelets <- never
world), top12 / rand12_0 heads.

    .venv/bin/python scripts/probe/belief_occ.py --model vjepa2_vit_large --res 256 \
        --head_sets out/features/vjepa2_vit_large_r256/gcd/head_sets.json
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
from belief_probe import EVENT, NW, S, TE, W0, Y, ball_x, render, to_tensor  # noqa: E402
from reveal_quad_intervene import HeadZero  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def render_occ(R, K, s, m, world, tc):
    v = render(R, K, s, m, world).copy()
    rng = np.random.default_rng(10_000 + s)
    x0 = int(ball_x(EVENT, m) - R - 4)
    y0 = Y - R - 30
    wall = np.zeros((S - y0, S - x0, 3), np.uint8)
    wall[:] = rng.integers(150, 200, 3)
    wall[::8] = wall[::8] // 2  # horizontal stripes, so the wall has texture
    for i in range(NW):
        t = i // 2
        if TE <= t < tc:
            v[i, y0:, x0:] = wall
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--head_sets", required=True)
    ap.add_argument("--delays", default="2,4,8")
    ap.add_argument("--out", default="out/belief_v1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    is21 = "2_1" in a.model
    G = a.res // 16
    P, T = G * G, NW // 2
    delays = [int(d) for d in a.delays.split(",")]
    scenes = [(R, K, s) for R in (4, 8, 16, 32) for K in (0, 2, 4) for s in range(5)]
    scenes = scenes[: a.limit] if a.limit else scenes
    motions = ("moving", "stationary")
    hs = json.loads(pathlib.Path(a.head_sets).read_text())["sets"]
    heads = {k.replace("_far", ""): v for k, v in hs.items() if k in ("top12_far", "rand12_far_0")}
    conds = ["none", "patch_hidden", "patch_visible"] + sorted(heads)
    p = S / G
    lo = np.arange(G) * p
    hi = lo + p

    def geo(R, m, tc):
        rows = (hi > Y - R - 8) & (lo < Y + R + 8)
        band = np.zeros((G, G), bool)
        band[rows] = True
        reg = []
        for t in (tc, tc + 1):
            cx = ball_x(np.array([W0 + 2 * t, W0 + 2 * t + 1]), m).mean()
            cols = (hi > cx - R - 8) & (lo < cx + R + 8)
            reg.append(torch.from_numpy(np.flatnonzero(rows[:, None] & cols[None])).cuda() + t * P)
        return torch.from_numpy(band.flatten()).cuda(), reg

    from src.hub import backbones
    t0 = time.time()
    if is21:
        from teacher import load_teacher
        tenc = load_teacher()
        tgt_fn = lambda x: F.layer_norm(tenc(x.half()).float()[0], (1664,))  # noqa: E731
    else:
        enc, pred = getattr(backbones, a.model)(pretrained=True)
        enc, pred = enc.cuda().eval(), pred.cuda().eval()
        tgt_fn = lambda x: F.layer_norm(enc(x).float()[0], (enc.embed_dim,))  # noqa: E731
    refs = {}
    for (R, K, s) in scenes:
        for m in motions:
            for d in delays:
                tc = TE + d
                _, reg = geo(R, m, tc)
                for w in ("present", "absent"):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        z = tgt_fn(to_tensor(render_occ(R, K, s, m, w, tc), a.res))
                    refs[(R, K, s, m, d, w)] = [z[i].half().cpu() for i in reg]
    print(f"references done ({time.time() - t0:.0f}s)", flush=True)
    if is21:
        del tenc
        torch.cuda.empty_cache()
        enc, pred = getattr(backbones, a.model)(pretrained=True)
        enc, pred = enc.cuda().eval(), pred.cuda().eval()
    hz = HeadZero(enc)

    rows = []
    for n, (R, K, s) in enumerate(scenes):
        for m in motions:
            for d in delays:
                tc = TE + d
                bflat, reg = geo(R, m, tc)
                allt = torch.arange(T * P, device="cuda")
                tub = allt // P
                inband = bflat.repeat(T)
                ctxs = dict(past=allt[(tub < tc) | ((tub == tc) & ~inband)],
                            xie=allt[(tub < tc) | (~inband)])
                tg = allt[(tub >= tc) & inband]
                pos = {int(v): i for i, v in enumerate(tg.tolist())}
                sel = [torch.tensor([pos[int(v)] for v in r.tolist()], device="cuda") for r in reg]
                zP = [r.cuda().float() for r in refs[(R, K, s, m, d, "present")]]
                zA = [r.cuda().float() for r in refs[(R, K, s, m, d, "absent")]]
                den = [(p_ - a_).abs().mean() for p_, a_ in zip(zP, zA)]
                xs = dict(main=to_tensor(render_occ(R, K, s, m, "absent", tc), a.res),
                          ctrl=to_tensor(render_occ(R, K, s, m, "never", tc), a.res))
                rec = dict(R=R, K=K, seed=s, motion=m, delay=d, res={})
                for mode, ctx in ctxs.items():
                    ct = tub[ctx]
                    hid = (ct >= TE) & (ct < tc)
                    vis = ct < TE
                    ctrl_e = None
                    for c in conds:
                        hz.set(heads.get(c))
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                            todo = ["main", "ctrl"] if (c == "none" or c in heads) else ["main"]
                            z = {k: enc(xs[k], masks=[ctx[None]]) for k in todo}
                            if c.startswith("patch"):
                                zn = enc(xs["ctrl"], masks=[ctx[None]])
                                msk = hid if c == "patch_hidden" else vis
                                zz = z["main"].clone()
                                zz[0, msk] = zn[0, msk]
                                z["main"] = zz
                            out = {}
                            for k, zc in z.items():
                                o = pred(zc, [ctx[None]], [tg[None]])
                                q = (o[0] if isinstance(o, tuple) else o)[0].float()
                                dP = [(q[i] - p_).abs().mean(-1).mean() for i, p_ in zip(sel, zP)]
                                dA = [(q[i] - a_).abs().mean(-1).mean() for i, a_ in zip(sel, zA)]
                                out[k] = dict(present=[bool(p_ < a_) for p_, a_ in zip(dP, dA)],
                                              e=[float((a_ - p_) / d_) for p_, a_, d_ in zip(dP, dA, den)])
                        hz.set(None)
                        if c == "none":
                            ctrl_e = out["ctrl"]
                        out.setdefault("ctrl", ctrl_e)
                        rec["res"][f"{mode}/{c}"] = out
                rows.append(rec)
        print(f"scene {n + 1}/{len(scenes)} R{R} K{K} s{s} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    dst = pathlib.Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / f"belief_occ_{a.model}.json"
    f.write_text(json.dumps(rows))
    print(f"-> {f}")
    summarize(rows)


def summarize(rows):
    for m in ("moving", "stationary"):
        for mode in ("past", "xie"):
            print(f"\n[{m}] {mode}: P(present) main / ctrl and e - ctrl (mean of the 2 decisions), by delay")
            for c in rows[0]["res"]:
                if not c.startswith(mode):
                    continue
                line = []
                for d in sorted({r["delay"] for r in rows}):
                    rr = [r for r in rows if r["motion"] == m and r["delay"] == d]
                    Pm = np.mean([r["res"][c]["main"]["present"] for r in rr])
                    Pc = np.mean([r["res"][c]["ctrl"]["present"] for r in rr])
                    sp = np.array([np.mean(r["res"][c]["main"]["e"]) - np.mean(r["res"][c]["ctrl"]["e"]) for r in rr])
                    line.append(f"d{d}: P {Pm:.2f}/{Pc:.2f} e-c {sp.mean():+.3f} ({(sp > 0).mean():.0%})")
                print(f"  {c:20s} " + " | ".join(line))


if __name__ == "__main__":
    main()
