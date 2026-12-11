"""Past-only memory probe for the toy JEPAs (train_toy.py), the same analysis as circuit_sym.py at toy scale.

Pairs come from toyworld.probe_pair (vanish / empty, pixel-identical once the ball is fully hidden). At hidden
tubelet t the encoder sees tubelets 0..t only (masks=[ctx]); memory d = vanish - empty at tubelet t.
Readouts as in the paper: far (tokens >= 2 patches from the ball's path, not the wall) along g, and wall (the
occluder's tokens) along w; g and w are mean unit final-layer differences on --n_cal calibration pairs,
disjoint from the --n analysed pairs.
Knockouts at every layer (circuit_sym semantics, True = may attend):
    ball_out  nobody reads ball tokens               (sanity: must be 0)
    cur_past  tubelet t may not read earlier tubelets  (sanity: must be 0)
    cur_ball  tubelet t may not read the ball's tokens  -> ~100% relay (V-JEPA 2), ~0% lookup (V-JEPA 2.1)
    cur_wall  tubelet t may not read the wall box of earlier tubelets
    cur_far   tubelet t may not read far tokens of earlier tubelets
Also: share of the final memory written by half depth (layer-wise attribution), top heads, and the
local / far ratio (memory at unchanged vs changed tokens) of section 3.

    .venv/bin/python scripts/toy/toy_probe.py out/toy/cl1_lv4_s0 --n 64
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO), str(REPO / "scripts" / "probe"), str(REPO / "scripts" / "kubric")]
from train_toy import build  # noqa: E402
from toyworld import PATCH, RES, T, TUBELET, probe_pair, to_tensor  # noqa: E402
from circuit_sym import SymProbe  # noqa: E402

KINDS = ("none", "ball_out", "cur_past", "cur_ball", "cur_wall", "cur_far")


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def pair_tokens(vanish, empty, meta):
    """Per-token boolean maps (Tt, G, G): ball (pixels differ in that tubelet), path (ball, dilated by one
    patch, any time), wall (patch centre inside the wall)."""
    G, Tt = RES // PATCH, T // TUBELET
    diff = (vanish.astype(np.int16) - empty.astype(np.int16)).__abs__().max(-1) > 0  # (T, H, W)
    ball = diff.reshape(Tt, TUBELET, G, PATCH, G, PATCH).any((1, 3, 5))
    path = ball.any(0)
    pad = np.pad(path, 1)
    path = np.stack([pad[1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).any(0)
    w = meta["scene"]["wall"]
    c = np.arange(G) * PATCH + PATCH / 2
    wall = ((c[None, :] >= w["x0"]) & (c[None, :] <= w["x1"]) & (c[:, None] >= w["y0"]) & (c[:, None] <= w["y1"]))
    return torch.from_numpy(ball), torch.from_numpy(path), torch.from_numpy(wall)


def hidden_ts(meta, k=3):
    Tt = T // TUBELET
    ts = list(range(meta["tub_hidden"], Tt))
    if len(ts) <= k:
        return ts
    return sorted({ts[0], ts[len(ts) // 2], ts[-1]})


def tok(t, ball, path, wall, dev):
    G = RES // PATCH
    P = G * G
    N = (t + 1) * P
    tub = torch.arange(N) // P
    cur, past = tub == t, tub < t
    b = ball[: t + 1].flatten()
    far = ((~path) & (~wall)).flatten().repeat(t + 1)
    wl = wall.flatten().repeat(t + 1)
    changed = b  # tokens whose pixels differ (only before t: tubelet t is hidden)
    return dict(N=N, cur=cur, past=past, ball=b, far=far, wall=wl,
                far_i=torch.nonzero(far & cur)[:, 0].to(dev), wall_i=torch.nonzero(wl & cur)[:, 0].to(dev),
                changed=changed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n_cal", type=int, default=32)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--which", default="target", choices=["target", "encoder"])
    ap.add_argument("--ckpt", default="ckpt.pt", help="checkpoint file in the run dir, e.g. snap_4000.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu")
    args = ck["args"]
    enc, _ = build(args["levels"], args["context_loss"])
    enc = enc.backbone
    enc.load_state_dict(ck[a.which])
    dev = a.device
    enc = enc.to(dev).eval()
    nL, H = len(enc.blocks), enc.blocks[0].attn.num_heads
    rng = np.random.default_rng(a.seed)
    pairs = [probe_pair(rng) for _ in range(a.n_cal + a.n)]

    def enc_out(x, N):
        with torch.no_grad():
            return enc(x.to(dev)[None], masks=[torch.arange(N, device=dev)[None]])[0].float()

    # calibration: g, w from disjoint pairs
    gs, ws = [], []
    for v, e, m in pairs[: a.n_cal]:
        ball, path, wall = pair_tokens(v, e, m)
        xv, xe = to_tensor(v), to_tensor(e)
        for t in hidden_ts(m):
            tk = tok(t, ball, path, wall, dev)
            d = enc_out(xv, tk["N"]) - enc_out(xe, tk["N"])
            if len(tk["far_i"]):
                gs.append(unit(d[tk["far_i"]]).mean(0))
            if len(tk["wall_i"]):
                ws.append(unit(d[tk["wall_i"]]).mean(0))
    g, w = unit(torch.stack(gs).mean(0)), unit(torch.stack(ws).mean(0))
    pr = SymProbe(enc, {"far": g, "wall": w})
    pr.last = nL - 1

    ko = {k: [] for k in KINDS}
    attn = {r: np.zeros(nL) for r in ("far", "wall")}
    mlp = {r: np.zeros(nL) for r in ("far", "wall")}
    heads = {r: np.zeros((nL, H)) for r in ("far", "wall")}
    loc, n_mom = [], 0
    for v, e, m in pairs[a.n_cal:]:
        ball, path, wall = pair_tokens(v, e, m)
        x = {"vanish": to_tensor(v).to(dev)[None], "empty": to_tensor(e).to(dev)[None]}
        for t in hidden_ts(m):
            tk = tok(t, ball, path, wall, dev)
            cur, past, b = tk["cur"], tk["past"], tk["ball"]
            masks = {"ball_out": lambda: ~(~b[:, None] & b[None, :]),
                     "cur_past": lambda: ~(cur[:, None] & past[None, :]),
                     "cur_ball": lambda: ~(cur[:, None] & b[None, :]),
                     "cur_wall": lambda: ~(cur[:, None] & (past & tk["wall"])[None, :]),
                     "cur_far": lambda: ~(cur[:, None] & (past & tk["far"])[None, :])}

            def go(clip, kind):
                M = masks[kind]().to(dev)[None, None] if kind != "none" else None
                pr.masks = {l: M for l in range(nL)} if M is not None else {}
                pr.rec, pr.idx = {}, {"far": tk["far_i"], "wall": tk["wall_i"]}
                with torch.no_grad():
                    enc(x[clip], masks=[torch.arange(tk["N"], device=dev)[None]])
                rec, pr.rec, pr.masks = pr.rec, None, {}
                return rec
            for kind in KINDS:
                rv, re_ = go("vanish", kind), go("empty", kind)
                d = (rv["res_last"] - re_["res_last"]).float()
                ko[kind].append(dict(far=float((d[tk["far_i"]] @ g).mean()) if len(tk["far_i"]) else np.nan,
                                     wall=float((d[tk["wall_i"]] @ w).mean()) if len(tk["wall_i"]) else np.nan))
                if kind == "none":
                    for r in ("far", "wall"):
                        if (("attn", r, 0)) not in rv:
                            continue
                        attn[r] += [rv[("attn", r, l)] - re_[("attn", r, l)] for l in range(nL)]
                        mlp[r] += [rv[("mlp", r, l)] - re_[("mlp", r, l)] for l in range(nL)]
                        heads[r] += torch.stack([rv[("head", r, l)] - re_[("head", r, l)]
                                                 for l in range(nL)]).float().cpu().numpy()
                    # spread: memory norm at the hidden tubelet's far tokens vs at the ball's last visible tokens
                    nrm = d.norm(dim=-1).cpu()
                    ch = tk["changed"]
                    if ch.any() and len(tk["far_i"]):
                        loc.append(float(nrm[tk["far_i"].cpu()].mean() / nrm[: len(ch)][ch].mean()))
            n_mom += 1
    res = {k: {r: float(np.nanmean([o[r] for o in v])) for r in ("far", "wall")} for k, v in ko.items()}
    base = res["none"]
    print(f"\n{run.name} ({a.which}; context_loss {args['context_loss']}, levels {args['levels']}, step {ck['step']}), "
          f"{a.n} pairs, {n_mom} hidden moments, past-only, final layer")
    print(f"  memory  far d.g {base['far']:.3f}   wall d.w {base['wall']:.3f}   far/changed-token norm ratio "
          f"{np.mean(loc):.2f}")
    for k in KINDS[1:]:
        print(f"  {k:>9}: far {100 * res[k]['far'] / base['far']:6.0f}%   wall {100 * res[k]['wall'] / base['wall']:6.0f}%")
    half = nL // 2 - 1
    out = dict(run=str(run), which=a.which, args=args, step=ck["step"], n=a.n, n_moments=n_mom,
               knockouts=res, spread=float(np.mean(loc)))
    for r in ("far", "wall"):
        cum = np.cumsum(attn[r] + mlp[r])
        share = cum[half] / cum[-1] if cum[-1] else np.nan
        top = np.dstack(np.unravel_index(np.argsort(-heads[r].ravel())[:6], heads[r].shape))[0]
        tops = ", ".join(f"L{l}h{h} {heads[r][l, h] / n_mom:+.3f}" for l, h in top)
        print(f"  {r:>4}: written by layer {half}: {100 * share:4.0f}%   top heads {tops}")
        out[f"half_share_{r}"] = float(share)
        out[f"heads_{r}"] = (heads[r] / n_mom).tolist()
        out[f"layer_writes_{r}"] = ((attn[r] + mlp[r]) / n_mom).tolist()
    tag = "" if a.ckpt == "ckpt.pt" else "_" + pathlib.Path(a.ckpt).stem
    (run / f"probe_{a.which}{tag}.json").write_text(json.dumps(out))
    print(f"-> {run / f'probe_{a.which}{tag}.json'}")


if __name__ == "__main__":
    main()
