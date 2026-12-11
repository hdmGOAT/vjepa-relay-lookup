"""Why is V-JEPA 2.1 not surprised at the reveal? Two tests on the reveal set (reveal_scene.py).

H1 does the predictor expect the ball to be revealed? stop1 and gone1 are pixel-identical up to the first moving
   frame of the wall (gone1's ball is removed, hidden, at the switch), so a context ending before the wall's motion
   is visible gives ONE prediction for both. For targets in the tubelets where the ball is uncovered in stop1, at
   the tokens where stop1 and gone1 differ in pixels (the revealed ball):
       pref   = e(pred, y_gone1) - e(pred, y_stop1)     > 0: the prediction is closer to "ball revealed"
       beta   = <pred_ball - pred_empty, y_stop1 - y_gone1> / |y_stop1 - y_gone1|^2
                pred_ball / pred_empty = predictions from stop1's / none's context (none never had a ball): how
                much having seen the ball moves the prediction towards the revealed ball (0 none, 1 all the way)
   The context ends at the onset tubelet t_on (no motion seen) and targets reach --horizon tubelets ahead, so
   the prediction has to carry the ball across the whole fall.
H3 where does having seen the ball cost (gone1 vs none, shared target none's, as in reveal_surprise.py), before
   and after the fall: on the upright wall's box, on the floor where the fallen wall lies (the region below the
   upright box down to the wall's footprint), and elsewhere. If the penalty sits on the wall and goes with it,
   the memory is attached to the occluder, not to the place where the ball is.

    .venv/bin/python scripts/probe/reveal_expect.py out/reveal_v1 --model vjepa2_1_vit_large_384 --res 384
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
import geometry  # noqa: E402
from flag_heads import occluder_tokens  # noqa: E402
from multi_flag import load_video  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
VARS = ("none", "stop1", "gone1")


def floor_tokens(w, res, G, patch=16):
    """Patches covering the floor in front of the wall, where a plank of the wall's height falls (toward the
    camera) and lies flat: x within the wall's width, y from the wall's front face to 1.5 in front, z = 0."""
    y0 = -geometry.OCC_HALF_DEPTH
    pts = np.array([[-w / 2, y0, 0.0], [w / 2, y0, 0.0], [-w / 2, y0 - 1.5, 0.0], [w / 2, y0 - 1.5, 0.0]])
    px = geometry.project(pts, res)
    cen = (np.arange(G) + 0.5) * patch
    cm = (cen >= px[:, 0].min()) & (cen <= px[:, 0].max())
    rm = (cen >= px[:, 1].min()) & (cen <= px[:, 1].max())
    return torch.from_numpy(rm[:, None] & cm[None, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--horizon", type=int, default=12)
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
        t_on = (p["reveal"] - 1) // 2
        x = {v: load_video(d / v, a.res)[None].cuda() for v in VARS}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is21:
                tgt = {v: torch.load(root / "teacher" / d.name / f"{v}.pt").cuda().float() for v in VARS}
            else:
                tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in VARS}
        t_end = min(Tt, t_on + a.horizon)
        ctx = torch.arange(t_on * P, device="cuda")[None]
        tg = torch.arange(t_on * P, t_end * P, device="cuda")[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pr_ = {}
            for v in ("stop1", "none", "gone1"):
                o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                pr_[v] = (o[0] if isinstance(o, tuple) else o)[0].float()
        same = float((pr_["stop1"] - pr_["gone1"]).abs().max())  # identical contexts -> ~0
        dpx = (x["stop1"][0] - x["gone1"][0]).abs().amax(0)
        ball = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6)[t_on:t_end].flatten().cuda()
        e = lambda q, v: (q - tgt[v][tg[0]]).abs().mean(-1)
        rec = dict(scene=d.name, delay=p["delay"], same_pred_maxdiff=same, n_ball=int(ball.sum()))
        if ball.any():
            q = pr_["stop1"]
            rec["pref"] = float((e(q, "gone1") - e(q, "stop1"))[ball].mean())
            rec["pref_rel"] = rec["pref"] / float((e(q, "gone1") + e(q, "stop1"))[ball].mean() / 2)
            dy = (tgt["stop1"][tg[0]] - tgt["gone1"][tg[0]])[ball]
            dp = (pr_["stop1"] - pr_["none"])[ball]
            rec["beta"] = float((dp * dy).sum() / (dy * dy).sum())
            rec["cos"] = float(F.cosine_similarity(dp, dy, dim=-1).mean())
            # per tubelet, how the preference evolves across the fall
            bt = ball.view(t_end - t_on, P)
            pt = (e(q, "gone1") - e(q, "stop1")).view(t_end - t_on, P)
            rec["pref_t"] = [float(pt[i][bt[i]].mean()) if bt[i].any() else None for i in range(t_end - t_on)]
        # H3: where the cost of having seen the ball sits (gone1 vs none, target none's), per target tubelet
        wall = occluder_tokens(dict(occ_width=p["occ_width"]), a.res, G, 1).view(G, G)
        flo = floor_tokens(p["occ_width"], a.res, G) & ~wall
        rest = ~(wall | flo)
        c = (e(pr_["gone1"], "none") - e(pr_["none"], "none")).view(t_end - t_on, G, G)
        rec["cost_t"] = {k: [float(c[i][m].mean()) for i in range(t_end - t_on)]
                         for k, m in (("wall", wall.cuda()), ("floor", flo.cuda()), ("rest", rest.cuda()))}
        rows.append(rec)
        del x, tgt, pr_
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} same-pred max|diff| {same:.2e} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    R = [r for r in rows if "pref" in r]
    se = lambda z: np.std(z) / np.sqrt(len(z))
    print(f"\n{a.model}: H1, context ends at the wall's onset; targets the next {a.horizon} tubelets, at the revealed ball "
          f"({len(R)} scenes with a revealed ball in range)")
    for k in ("pref", "pref_rel", "beta", "cos"):
        v = np.array([r[k] for r in R])
        print(f"  {k:>8} {v.mean():+.4f} ± {se(v):.4f}  (> 0 in {np.mean(v > 0):.0%})")
    print("  pref per tubelet after onset (x1e3):", [None if not any(r["pref_t"][i] is not None for r in R) else
          round(1e3 * np.mean([r["pref_t"][i] for r in R if r["pref_t"][i] is not None]), 2) for i in range(a.horizon)])
    print(f"\nH3: cost of having seen the ball (gone1 vs none, target none's), x1e3, per target tubelet from the onset")
    for k in ("wall", "floor", "rest"):
        M = np.array([r["cost_t"][k] + [np.nan] * (a.horizon - len(r["cost_t"][k])) for r in rows]) * 1e3
        print(f"  {k:>5}: " + " ".join(f"{v:+5.2f}" for v in np.nanmean(M, 0)))
    dst = root / f"reveal_expect_{a.model}.json"
    dst.write_text(json.dumps(rows))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
