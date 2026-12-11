"""How does "a ball went behind the wall" reach the CURRENT frame, with no future in view? (past-only flag circuit)

flag_circuit.py ran the encoder on the full clip, where any token may read any other, earlier or later; that
describes the full-clip computation, not memory. Here (V-JEPA 2 ViT-L, occlusion set):
    pair      vanish vs empty: pixel-identical from the moment the ball is fully hidden (it never comes out)
    context   tubelets <= t only, t = a tubelet with the ball fully hidden (--n_t per scene, spread over
              the hidden span); readout = the far tokens (>= 2 patches from the trajectory) of tubelet t
    flag      d = h_vanish - h_empty at the readout, projected on g (final-layer global direction, as in
              flag_circuit.py) and its norm ||d|| (direction-free)
1. Attribution: per layer attention / MLP write to d.g at the readout, per head (exact residual sum).
2. Knockouts (attention masks over the context tokens, identical in both runs), in bands of layers:
       ball_out     no token may read a ball token (tokens whose pixels differ: the ball while visible)
                    -> at all layers this must give exactly 0 (sanity)
       cur_ball     tubelet-t tokens may not read ball tokens (the direct route from the remembered ball)
       cur_past     tubelet-t tokens may not read any earlier tubelet (only their own frame)
                    -> the memory must reach the current frame through attention to the past; at all
                       layers d must be exactly 0
       cur_wall     tubelet-t tokens may not read the wall's box in earlier tubelets
       cur_far      tubelet-t tokens may not read far tokens of earlier tubelets (the background route)
   Readout at the last layer: flag (d.g and ||d||) at the far readout and on the wall's box at t.

    .venv/bin/python scripts/probe/flag_circuit_past.py out/features/vjepa2_vit_large_r256 --n 12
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
from extract import load_encoder  # noqa: E402
from flag_circuit import Probe, unit  # noqa: E402
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n_t", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    GLO, metas = V["glob"], V["meta"]
    g = unit(unit(GLO[:, -1]).mean(0)).cuda()
    rng = np.random.default_rng(args.seed)
    enc = load_encoder(cfg["model"]).cuda()
    pr = Probe(enc, g)
    nL = len(enc.blocks)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    bands = {"all": range(nL), "0-7": range(0, 8), "8-15": range(8, 16), "16-23": range(16, 24)}
    kinds = ("ball_out", "cur_ball", "cur_past", "cur_wall", "cur_far")
    conds = ["none"] + [f"{k}@{b}" for k in kinds for b in bands]
    attr = {v: [] for v in ("vanish", "empty")}
    ko = {c: [] for c in conds}
    order = rng.permutation(len(metas))
    t0, done = time.time(), 0
    for si in order:
        if done >= args.n:
            break
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        hid = [t for t in range(Tt) if bool(tl["hidden"][t])]
        x = {v: s["video"][v][None].cuda() for v in ("vanish", "empty")}
        dpx = (x["vanish"][0] - x["empty"][0]).abs().amax(0)
        om = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        # hidden tubelets after the ball's last visible pixels (vanish == empty from there on)
        last_vis = max([t for t in range(Tt) if om[t].any()] or [-1])
        hid = [t for t in hid if t > last_vis + 1]
        if len(hid) < args.n_t:
            continue
        ts = [hid[int(round(i))] for i in np.linspace(0, len(hid) - 1, args.n_t)]
        trajm = torch.from_numpy(np.asarray(tl["obj_mask"])).bool().any(0) if not torch.is_tensor(tl["obj_mask"]) else tl["obj_mask"].bool().any(0)
        path = F.max_pool2d((om.any(0) | trajm.cpu())[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        wall2 = occluder_tokens(dict(occ_width=s["meta"]["params"]["occ_width"]) if "params" in s["meta"] else s["meta"],
                                cfg["res"], G, 1).view(G, G)
        for t in ts:
            N = (t + 1) * P
            ctx = torch.arange(N, device="cuda")[None]
            tub = torch.arange(N) // P
            ball = om[: t + 1].flatten()
            cur = tub == t
            past = tub < t
            far = (~path).flatten().repeat(t + 1)
            wall = wall2.flatten().repeat(t + 1)
            far_i = torch.nonzero(far & cur)[:, 0].cuda()
            wall_i = torch.nonzero(wall & cur)[:, 0].cuda()

            def run(v, layers=(), kind=None):
                M = None
                if kind == "ball_out":
                    M = ~(~ball[:, None] & ball[None, :])
                elif kind == "cur_ball":
                    M = ~(cur[:, None] & ball[None, :])
                elif kind == "cur_past":
                    M = ~(cur[:, None] & past[None, :])
                elif kind == "cur_wall":
                    M = ~(cur[:, None] & (past & wall)[None, :])
                elif kind == "cur_far":
                    M = ~(cur[:, None] & (past & far)[None, :])
                pr.masks = {l: M.cuda()[None, None] for l in layers} if M is not None else {}
                pr.rec, pr.idx = {}, far_i
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    enc(x[v], masks=[ctx])
                rec = pr.rec
                out = dict(res_last=rec[("res", nL - 1)].float(), rec=rec)
                pr.rec, pr.masks = None, {}
                return out

            R = {v: run(v) for v in ("vanish", "empty")}
            for v in R:
                rec = R[v]["rec"]
                attr[v].append(dict(emb=rec[("res_g", -1)], attn=[rec[("attn", l)] for l in range(nL)],
                                    mlp=[rec[("mlp", l)] for l in range(nL)],
                                    head=torch.stack([rec[("head", l)] for l in range(nL)]).cpu(),
                                    res=[rec[("res_g", l)] for l in range(nL)]))
            for c in conds:
                if c == "none":
                    hv, he = R["vanish"]["res_last"], R["empty"]["res_last"]
                else:
                    kind, b = c.split("@")
                    hv = run("vanish", bands[b], kind)["res_last"]
                    he = run("empty", bands[b], kind)["res_last"]
                d = hv - he
                ko[c].append(dict(flag=float((d[far_i] @ g).mean()), far_norm=float(d[far_i].norm(dim=-1).mean()),
                                  wall_norm=float(d[wall_i].norm(dim=-1).mean()) if len(wall_i) else float("nan"),
                                  t_after_hide=int(t - last_vis)))
            del R
        done += 1
        torch.cuda.empty_cache()
        print(f"scene {done}/{args.n} id {metas[si]['id']} hidden tubelets {ts} ({(time.time() - t0) / done:.0f}s/scene)", flush=True)

    A = {k: np.mean([np.asarray(r[k]) if k != "head" else r[k].numpy() for r in attr["vanish"]], 0)
         - np.mean([np.asarray(r[k]) if k != "head" else r[k].numpy() for r in attr["empty"]], 0)
         for k in ("emb", "attn", "mlp", "head", "res")}
    print(f"\nPAST-ONLY flag at the current frame's far tokens (ball hidden), final layer: d.g = {A['res'][-1]:.2f} "
          f"(embedding {A['emb']:+.2f}: pixels identical -> 0)")
    print(f"{'layer':>5} | attn write  mlp write | cumulative d.g")
    for l in range(nL):
        print(f"{l:5d} | {A['attn'][l]:+10.2f} {A['mlp'][l]:+9.2f} | {A['res'][l]:+8.2f}")
    hd = A["head"]
    top = np.dstack(np.unravel_index(np.argsort(-np.abs(hd).ravel()), hd.shape))[0][:12]
    print("\ntop heads by |write to g|: " + ", ".join(f"L{l}h{h} {hd[l, h]:+.2f}" for l, h in top))
    print(f"\nknockouts (same mask on vanish and empty), last layer; % of unmasked")
    base = {k: np.nanmean([r[k] for r in ko["none"]]) for k in ("flag", "far_norm", "wall_norm")}
    print(f"{'condition':>14} | flag d.g at far   ||d|| far        ||d|| wall")
    for c in conds:
        m = {k: np.nanmean([r[k] for r in ko[c]]) for k in ("flag", "far_norm", "wall_norm")}
        print(f"{c:>14} | {m['flag']:+7.2f} ({m['flag'] / base['flag']:5.0%})  {m['far_norm']:7.2f} ({m['far_norm'] / base['far_norm']:5.0%})"
              f"  {m['wall_norm']:7.2f} ({m['wall_norm'] / base['wall_norm']:5.0%})")
    out = fd / "gcd" / "flag_circuit_past.json"
    out.write_text(json.dumps(dict(attr={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in A.items()},
                                   knockout={c: ko[c] for c in conds}), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
