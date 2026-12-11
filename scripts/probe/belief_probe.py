"""Xie & Alanwar's belief probe (arXiv 2610.07355) on our models, with our encoder interventions.

Scenes rebuilt from the paper's stated parameters (code not released): 256 px, 64-frame clip at 7.5 fps, event at
the midpoint (frame 32), probe window = 32 frames from 4 frames before the event (16 tubelets; event = tubelet 2).
16 px background tiles (grey 70-130), K in {0,2,4} rectangles 36-56 x 48-72 px at y <= 130, ball radius
R in {4,8,16,32} on row y = 190 moving x = 28 -> 228 at 3.2 px/frame, 4 px two-red checker. 4 R x 3 K x 5 seeds = 60.
'stationary' stops the ball four frames before the event.
Worlds: present (ball stays), absent (ball removed from the event on), never (no ball at all; control).

Probe (their Sec. 3.2): context = all tokens before the event + post-event tokens outside the trajectory band
(token rows meeting y = 190 +- (R+8)); the predictor infers the band from the event on. References z_present /
z_absent = the target space on the full clip of each world (V-JEPA 2: layer-normed encoder, as in the paper;
2.1: layer-normed ViT-G teacher, which is what the 2.1 predictor is trained to predict). Readout region per tubelet:
tokens meeting a box of R+8 px around the ball's centre. Per tubelet and scene:
    dP, dA   mean over region tokens of the per-token mean |z_hat - z|
    present  dP < dA          P(present) = share of scenes
    e        (dA - dP) / mean-per-token-L1(z_present - z_absent)      (their Eq. 1)
Control: the never world under the same mask, scored against the same references.
Mode 'past' (ours): context = the 2 pre-event tubelets only (past-only); same targets.

Interventions (encoder only, predictor untouched; references never changed):
    none, patch_hidden (post-event context tokens <- never-world's: deletes the memory held by hidden-period
    tokens), patch_visible (pre-event tokens <- never-world's: keeps only the hidden-period memory),
    top4 / top12 / rand4_k / rand12_k head zeroing (held-out head sets of the base set, gcd/head_sets.json).

    .venv/bin/python scripts/probe/belief_probe.py --model vjepa2_vit_large --res 256 \
        --head_sets out/features/vjepa2_vit_large_r256/gcd/head_sets.json --out out/belief_v1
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
from occlusion_dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from reveal_quad_intervene import HeadZero  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

S, NF, EVENT, W0, NW, Y = 256, 64, 32, 28, 32, 190
TE = (EVENT - W0) // 2  # event tubelet in the window (2)


def ball_x(f, motion):
    f = np.minimum(f, EVENT - 4) if motion == "stationary" else f
    return 28 + 3.2 * f


def render(R, K, seed, motion, world):
    """(NW, S, S, 3) uint8 window."""
    rng = np.random.default_rng(seed * 100 + R * 10 + K)
    bg = rng.integers(70, 131, (S // 16, S // 16)).repeat(16, 0).repeat(16, 1)
    img = np.repeat(bg[..., None], 3, -1).astype(np.uint8)
    for _ in range(K):
        w, h = rng.integers(36, 57), rng.integers(48, 73)
        x0, y0 = rng.integers(0, S - w), rng.integers(0, 131 - h)
        img[y0:y0 + h, x0:x0 + w] = rng.integers(20, 236, 3)
    yy, xx = np.mgrid[:S, :S]
    chk = ((yy // 4 + xx // 4) % 2).astype(bool)
    out = np.repeat(img[None], NW, 0)
    if world == "never":
        return out
    for i in range(NW):
        f = W0 + i
        if world == "absent" and f >= EVENT:
            continue
        cx = ball_x(f, motion)
        m = (xx - cx) ** 2 + (yy - Y) ** 2 <= R * R
        out[i][m & chk] = (210, 40, 40)
        out[i][m & ~chk] = (140, 15, 25)
    return out


def to_tensor(v, res):
    x = torch.from_numpy(v).permute(3, 0, 1, 2).float() / 255.0
    if res != S:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    x = (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)
    return x[None].cuda()


def geometry(R, motion, G):
    """band token mask (G, G) and per hidden tubelet the region token mask (G, G), in 256-px coordinates."""
    p = S / G
    lo = (np.arange(G) * p)
    hi = lo + p
    rows = (hi > Y - R - 8) & (lo < Y + R + 8)
    band = np.zeros((G, G), bool)
    band[rows] = True
    reg = []
    for t in range(TE, NW // 2):
        cx = ball_x(np.array([W0 + 2 * t, W0 + 2 * t + 1]), motion).mean()
        cols = (hi > cx - R - 8) & (lo < cx + R + 8)
        reg.append(rows[:, None] & cols[None])
    return band, reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--head_sets", required=True)
    ap.add_argument("--out", default="out/belief_v1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    is21 = "2_1" in a.model
    G = a.res // 16
    P, T = G * G, NW // 2
    scenes = [(R, K, s) for R in (4, 8, 16, 32) for K in (0, 2, 4) for s in range(5)]
    scenes = scenes[: a.limit] if a.limit else scenes
    motions = ("moving", "stationary")
    hs = json.loads(pathlib.Path(a.head_sets).read_text())["sets"]
    heads = {k.replace("_far", ""): v for k, v in hs.items() if "_far" in k}
    conds = ["none", "patch_hidden", "patch_visible"] + sorted(heads)

    geo = {(R, m): geometry(R, m, G) for R in (4, 8, 16, 32) for m in motions}

    def reg_idx(R, m):  # flat token indices of the region, per hidden tubelet
        return [torch.from_numpy(np.flatnonzero(r)).cuda() + t * P
                for t, r in zip(range(TE, T), geo[(R, m)][1])]

    # ---- references (full clip of each world), region tokens only
    from src.hub import backbones
    refs = {}
    t0 = time.time()
    if is21:
        from teacher import load_teacher
        tenc = load_teacher()
        tgt_fn = lambda x: F.layer_norm(tenc(x.half()).float()[0], (1664,))  # noqa: E731
    else:
        enc, pred = getattr(backbones, a.model)(pretrained=True)
        enc, pred = enc.cuda().eval(), pred.cuda().eval()
        tgt_fn = lambda x: F.layer_norm(enc(x).float()[0], (enc.embed_dim,))  # noqa: E731
    for (R, K, s) in scenes:
        for m in motions:
            ri = reg_idx(R, m)
            for w in ("present", "absent"):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    z = tgt_fn(to_tensor(render(R, K, s, m, w), a.res))
                refs[(R, K, s, m, w)] = [z[i].half().cpu() for i in ri]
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
            band, _ = geo[(R, m)]
            bflat = torch.from_numpy(band.flatten()).cuda()
            ri = reg_idx(R, m)
            pre = torch.arange(TE * P, device="cuda")
            post = torch.arange(TE * P, T * P, device="cuda")
            post_keep = post[~bflat.repeat(T - TE)]
            tg = post[bflat.repeat(T - TE)]
            pos = {int(v): i for i, v in enumerate(tg.tolist())}
            sel = [torch.tensor([pos[int(v)] for v in r.tolist()], device="cuda") for r in ri]
            ctxs = dict(xie=torch.cat([pre, post_keep])[None], past=pre[None])
            zP = [r.cuda().float() for r in refs[(R, K, s, m, "present")]]
            zA = [r.cuda().float() for r in refs[(R, K, s, m, "absent")]]
            den = [(p_ - a_).abs().mean() for p_, a_ in zip(zP, zA)]
            # context world: 'absent' (pixel-identical to 'present' on every context token); control: 'never'
            xs = dict(main=to_tensor(render(R, K, s, m, "absent"), a.res),
                      ctrl=to_tensor(render(R, K, s, m, "never"), a.res))
            rec = dict(R=R, K=K, seed=s, motion=m, res={})
            for mode, ctx in ctxs.items():
                npre = TE * P
                for c in conds:
                    if c.startswith("patch") and mode == "past":
                        continue
                    hz.set(heads.get(c))
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        z = {k: enc(v, masks=[ctx]) for k, v in xs.items()}
                        if c == "patch_hidden":
                            zz = z["main"].clone()
                            zz[0, npre:] = z["ctrl"][0, npre:]
                            z["main"] = zz
                        elif c == "patch_visible":
                            zz = z["main"].clone()
                            zz[0, :npre] = z["ctrl"][0, :npre]
                            z["main"] = zz
                        out = {}
                        for k, zc in z.items():
                            o = pred(zc, [ctx], [tg[None]])
                            q = (o[0] if isinstance(o, tuple) else o)[0].float()
                            dP = [(q[i] - p_).abs().mean(-1).mean() for i, p_ in zip(sel, zP)]
                            dA = [(q[i] - a_).abs().mean(-1).mean() for i, a_ in zip(sel, zA)]
                            qm = [q[i].mean(0) for i in sel]
                            al = [float(((qq - a_.mean(0)) @ (p_.mean(0) - a_.mean(0)))
                                        / (p_.mean(0) - a_.mean(0)).pow(2).sum())
                                  for qq, p_, a_ in zip(qm, zP, zA)]
                            out[k] = dict(present=[bool(p_ < a_) for p_, a_ in zip(dP, dA)],
                                          e=[float((a_ - p_) / d_) for p_, a_, d_ in zip(dP, dA, den)],
                                          alpha=al)
                    hz.set(None)
                    rec["res"][f"{mode}/{c}"] = out
            rows.append(rec)
        print(f"scene {n + 1}/{len(scenes)} R{R} K{K} s{s} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)

    dst = pathlib.Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / f"belief_{a.model}.json"
    f.write_text(json.dumps(rows))
    print(f"-> {f}")
    summarize(rows)


def summarize(rows):
    secs = [f"{0.267 * i:.2f}" for i in range(14)]
    for m in ("moving", "stationary"):
        rr = [r for r in rows if r["motion"] == m]
        for key in rr[0]["res"]:
            g = lambda k, q: np.array([r["res"][key][k][q] for r in rr], float)  # noqa: E731
            Pm, Pc = g("main", "present").mean(0), g("ctrl", "present").mean(0)
            em, ec = g("main", "e"), g("ctrl", "e")
            sp = em - ec
            print(f"\n[{m}] {key}  n={len(rr)}")
            print("  t(s)     " + " ".join(f"{s:>5}" for s in secs))
            print("  P main   " + " ".join(f"{v:5.2f}" for v in Pm))
            print("  P ctrl   " + " ".join(f"{v:5.2f}" for v in Pc))
            print("  e main   " + " ".join(f"{v:+5.2f}" for v in em.mean(0)))
            print("  e-ctrl   " + " ".join(f"{v:+5.2f}" for v in sp.mean(0)))
            print(f"  e-ctrl early(0,.27) {sp[:, :2].mean():+.3f}  late(>=.53) {sp[:, 2:].mean():+.3f}"
                  f"  ({(sp[:, 2:].mean(1) > 0).mean():.0%} scenes>0)")


if __name__ == "__main__":
    main()
