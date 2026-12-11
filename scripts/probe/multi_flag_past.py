"""Does the flag count balls? Past-only redo of multi_flag.py's count test (multi-ball set, multi_scene.py).

multi_flag.py read the flag from full-clip encoder passes averaged over the whole clip, where every token can
see every ball at any time (bidirectional attention). Here the encoder sees tubelets <= t only and the flag is
read at tubelet t:
    flag_l(v, t) = mean over far tokens of tubelet t of (h_v - h_n0) . g_l      (g_l: single-ball flag direction)
    dist(v, t)   = mean over far tokens of |LN h_v - LN h_n0|, last layer        (direction-free)
For each (v, t): seen = balls with any visible pixel up to the end of tubelet t; vis_now = balls visible in t.
Readouts
    wall    (added 2026-12-02, for 2.1's occluder memory) final layer, mean over the wall's tokens of tubelet t of
            (h_v - h_n0) . w, and far tokens . g_cal, with w / g_cal the recalibrated directions of circuit_sym.py
            (gcd/circuit_sym_dirs_gcal.pt); saved as rec["wall_w"], rec["far_gcal"]
    blind   tubelets where no ball is visible in ANY variant: the frame is pixel-identical to n0 in every
            variant, so the difference is memory only. Count: n1 / n2 / n3 at matched t, ratio to n1
            (bit: n2 = n3 = n1; counter: n2 = 2 n1, n3 = 3 n1)
    all     every tubelet: flag ~ seen + vis_now (least squares, per model), and the curve per seen count
    vanish  n2_v1 (the follower never comes out) and n2_v0 (the leader never comes out) vs n2, blind tubelets
            after the missing ball's expected reappearance

    .venv/bin/python scripts/probe/multi_flag_past.py out/multi_v1 out/features/vjepa2_vit_large_r256
    .venv/bin/python scripts/probe/multi_flag_past.py out/multi_v1 out/features/vjepa2_1_vit_large_384_r384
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
from multi_flag import VARS, load_video, unit  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
LAYERS = (4, 8, 12, 16, 20, 22, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("feat_dir")
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    res = cfg["res"]
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    gl = unit(unit(V["glob"].float()[:, 1:]).mean(0))
    from src.hub import backbones
    enc, _ = getattr(backbones, cfg["model"])(pretrained=True)
    enc = enc.cuda().eval()
    nL = len(enc.blocks)
    gd = torch.cat([torch.zeros(1, gl.shape[1]), gl]).cuda()  # (L+1, D)
    layers = [l for l in LAYERS if l <= nL]
    cap = {"t": 0, "far": None, "wall": None, "out": [], "wall_out": None}
    Dg = torch.load(fd / "gcd" / "circuit_sym_dirs_gcal.pt")
    g_cal, w_cal = Dg["g"].cuda().float(), Dg["w"].cuda().float()
    from pair_sets import wall_tokens

    def hook(m, i, o):
        x = o[0] if isinstance(o, tuple) else o
        P = cap["far"].numel()
        cur = x[0, cap["t"] * P:(cap["t"] + 1) * P]
        cap["out"].append(cur[cap["far"]].float())
        cap["wall_out"] = cur[cap["wall"]].float()  # overwritten per layer: the last call is the final layer
    enc.patch_embed.register_forward_hook(hook)
    for b in enc.blocks:
        b.register_forward_hook(hook)
    scenes = sorted(d for d in (pathlib.Path(a.root) / "scenes").iterdir() if (d / "DONE").exists())
    rows, t0 = [], time.time()
    for n_, d in enumerate(scenes):
        metas = {v: json.loads((d / v / "meta.json").read_text()) for v in VARS}
        nF = metas["n3"]["n_frames"]
        Tt, G = nF // 2, res // 16
        P = G * G
        x = {v: load_video(d / v, res)[None].cuda() for v in VARS}
        dpx = (x["n3"][0] - x["n0"][0]).abs().amax(0)
        diff = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6
        lane = F.max_pool2d(diff.any(0)[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        cap["far"] = (~lane).flatten().cuda()
        cap["wall"] = wall_tokens(0.0, metas["n3"]["params"]["occ_width"], res, G).flatten().cuda()
        # per variant, per tubelet: balls seen so far, balls visible now (pixels, both frames of the tubelet)
        seen, vis_now = {}, {}
        for v in VARS:
            vp = np.array([b["visible_px"] for b in metas[v]["balls"]]).reshape(len(metas[v]["balls"]), -1) if metas[v]["balls"] else np.zeros((0, nF))
            vt = vp[:, : Tt * 2].reshape(len(vp), Tt, 2).max(-1) > 0
            seen[v] = np.cumsum(vt, 1).astype(bool).sum(0) if len(vp) else np.zeros(Tt, int)
            vis_now[v] = vt.sum(0) if len(vp) else np.zeros(Tt, int)
        rec = dict(scene=d.name, duration=metas["n3"]["duration"], t=[], seen={v: seen[v].tolist() for v in VARS},
                   vis_now={v: vis_now[v].tolist() for v in VARS}, flag={v: [] for v in VARS}, dist={v: [] for v in VARS},
                   wall_w={v: [] for v in VARS}, far_gcal={v: [] for v in VARS},
                   expected_re={"n2": [b["hidden_frames"][1] for b in metas["n2"]["balls"] if b.get("hidden_frames")]})
        for t in range(Tt):
            ctx = torch.arange((t + 1) * P, device="cuda")[None]
            H, Wt = {}, {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in VARS:
                    cap["t"], cap["out"] = t, []
                    enc(x[v], masks=[ctx])
                    H[v] = torch.stack(cap["out"])  # (L+1, n_far, D)
                    Wt[v] = cap["wall_out"]  # (n_wall, D), final layer
            rec["t"].append(t)
            for v in VARS:
                dd = H[v] - H["n0"]
                rec["flag"][v].append([float((dd[l] @ gd[l]).mean()) for l in layers])
                rec["far_gcal"][v].append(float((dd[-1] @ g_cal).mean()))
                rec["wall_w"][v].append(float(((Wt[v] - Wt["n0"]) @ w_cal).mean()))
                D = H[v].shape[-1]
                rec["dist"][v].append(float((F.layer_norm(H[v][-1], (D,)) - F.layer_norm(H["n0"][-1], (D,))).abs().mean()))
        rows.append(rec)
        del x
        torch.cuda.empty_cache()
        print(f"scene {n_ + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / (n_ + 1):.0f}s/scene)", flush=True)
    out = pathlib.Path(a.root) / f"multi_flag_past_{cfg['model']}.json"
    out.write_text(json.dumps(dict(layers=layers, rows=rows)))
    report(rows, layers, cfg["model"])
    print(f"-> {out}")


def report(rows, layers, model):
    li = len(layers) - 1
    print(f"\n{model}, {len(rows)} scenes, PAST-ONLY flag at far tokens of the current tubelet (last layer = {layers[-1]})")
    # blind tubelets: no ball visible in any variant
    B = {v: [] for v in ("n1", "n2", "n3")}
    Dd = {v: [] for v in ("n1", "n2", "n3")}
    seenB = {v: [] for v in ("n1", "n2", "n3")}
    for r in rows:
        for t in r["t"]:
            if any(r["vis_now"][v][t] for v in VARS):
                continue
            if not (r["seen"]["n1"][t] == 1 and r["seen"]["n2"][t] == 2 and r["seen"]["n3"][t] == 3):
                continue
            for v in B:
                B[v].append(r["flag"][v][t])
                Dd[v].append(r["dist"][v][t])
    nb = len(B["n1"])
    print(f"  blind tubelets with seen = 1 / 2 / 3 (frame identical to n0 everywhere; memory only): {nb}")
    if nb:
        A = {v: np.array(B[v]) for v in B}
        print(f"  {'layer':>5} | {'n1':>7} {'n2':>7} {'n3':>7} | n2/n1  n3/n1   (bit: 1, 1; counter: 2, 3)")
        for j, l in enumerate(layers):
            m = {v: A[v][:, j].mean() for v in A}
            print(f"  {l:5d} | {m['n1']:7.2f} {m['n2']:7.2f} {m['n3']:7.2f} | {m['n2'] / m['n1']:5.2f}  {m['n3'] / m['n1']:5.2f}")
        dm = {v: np.mean(Dd[v]) for v in Dd}
        print(f"  direction-free |LN diff| (x1e3): n1 {1e3 * dm['n1']:.1f}  n2 {1e3 * dm['n2']:.1f}  n3 {1e3 * dm['n3']:.1f}"
              f"   n2/n1 {dm['n2'] / dm['n1']:.2f}  n3/n1 {dm['n3'] / dm['n1']:.2f}")
    # all tubelets: flag ~ seen + vis_now
    X, Y = [], []
    for r in rows:
        for t in r["t"]:
            for v in VARS[1:]:
                X.append([1, r["seen"][v][t], r["vis_now"][v][t]])
                Y.append(r["flag"][v][t][li])
    X, Y = np.array(X, float), np.array(Y)
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - (Y - X @ b).var() / Y.var()
    print(f"\n  all tubelets, last layer: flag = {b[0]:+.2f} + {b[1]:+.2f} * seen + {b[2]:+.2f} * visible_now   (R2 {r2:.2f})")
    for k in range(4):
        m = X[:, 1] == k
        mb = m & (X[:, 2] == 0)
        if m.any():
            print(f"    seen = {k}: mean flag {Y[m].mean():+7.2f} (n={m.sum()})   with none visible now {Y[mb].mean() if mb.any() else float('nan'):+7.2f} (n={mb.sum()})")
    # vanish: after the missing ball's expected reappearance, blind tubelets
    print("\n  one ball never comes out: blind tubelets after its expected reappearance, last layer (vs n2 at the same t)")
    for v, bi in (("n2_v1", 1), ("n2_v0", 0)):
        diffs, rat = [], []
        for r in rows:
            te = r["expected_re"]["n2"][bi] // 2 + 1
            for t in r["t"]:
                if t < te or any(r["vis_now"][u][t] for u in ("n1", "n2", v)):
                    continue
                diffs.append(r["flag"][v][t][li] - r["flag"]["n2"][t][li])
                rat.append((r["flag"][v][t][li], r["flag"]["n2"][t][li], r["flag"]["n1"][t][li]))
        if rat:
            R = np.array(rat)
            print(f"    {v}: flag {R[:, 0].mean():+.2f}  n2 {R[:, 1].mean():+.2f}  n1 {R[:, 2].mean():+.2f}   ({len(R)} tubelets)")
        else:
            print(f"    {v}: no blind tubelets after the expected reappearance")


if __name__ == "__main__":
    main()
