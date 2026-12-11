"""Bridge: from our controlled forecast measure to benchmark-style surprise, on the same reveal clips.

Same clips as reveal_quad.py (stop1, appear1, gone1, none; IntPhys-style 2x2). Starting from the controlled
measure, one control is dropped per step; each step reports the effect and Garrido-style pairwise accuracy.
    L0  open loop, shared targets, ball spot, matched quad              (our consequence-test measure)
    L1  open loop, OWN targets, ball spot, quad
    L2  open loop, own targets, WHOLE FRAME, quad
    L3  ROLLING context (the reveal enters the context), own targets, whole frame, quad, post-reveal mean
    L4  clip score = MAX over rolling time (whole clip), own targets, whole frame; IntPhys pairs
        (gone1 vs none: empty at the reveal; appear1 vs stop1: ball at the reveal), relative accuracy
    L5  same clip score, AUROC over single clips (impossible = gone1, appear1; possible = none, stop1)
    L4m / L5m  as L4 / L5 with the mean over time instead of the max
Errors: per-token L1 of the predictor output against layer-normed targets (V-JEPA 2: its encoder on the full clip;
2.1: cached ViT-G teacher), past-only encoder (context tokens only). Rolling: context = tubelets < tc, predict
the next --k, tc = --t_min .. T - k.

    .venv/bin/python scripts/probe/reveal_bridge.py out/reveal_v1 --model vjepa2_vit_large --res 256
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
TWIN = dict(gone1="none", none="none", stop1="appear1", appear1="appear1")
IMP, POS = ("gone1", "appear1"), ("none", "stop1")
PAIRS = (("gone1", "none"), ("appear1", "stop1"))


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--t_min", type=int, default=2)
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
    dst = root / f"reveal_bridge_{a.model}.json"
    part = dst.with_suffix(".partial.json")  # saved after every scene; a restart skips the scenes in it
    rows = json.loads(part.read_text()) if part.exists() else []
    done = {r["scene"] for r in rows}
    if done:
        print(f"resuming: {len(done)} scenes already in {part}", flush=True)
    t0, n_new = time.time(), 0
    for n, d in enumerate(scenes):
        if d.name in done:
            continue
        meta = json.loads((d / "none" / "meta.json").read_text())
        p, Tt = meta["params"], meta["n_frames"] // 2
        t_on = (p["reveal"] - 1) // 2
        x = {v: load_video(d / v, a.res)[None].cuda() for v in QUAD}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is21:
                tgt = {v: torch.load(root / "teacher" / d.name / f"{v}.pt").cuda().float() for v in QUAD}
            else:
                tgt = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in QUAD}
        dpx = (x["stop1"][0] - x["gone1"][0]).abs().amax(0)
        ball = dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6
        ball[:t_on] = False
        ball = ball.view(Tt, P)

        def run(ctx_end, t_lo, t_hi):
            ctx = torch.arange(ctx_end * P, device="cuda")[None]
            tg = torch.arange(t_lo * P, t_hi * P, device="cuda")[None]
            own, sh = {}, {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in QUAD:
                    o = pred(enc(x[v], masks=[ctx]), [ctx], [tg])
                    q = (o[0] if isinstance(o, tuple) else o)[0].float()
                    own[v] = (q - tgt[v][tg[0]]).abs().mean(-1).view(t_hi - t_lo, P)
                    sh[v] = (q - tgt[TWIN[v]][tg[0]]).abs().mean(-1).view(t_hi - t_lo, P)
            return own, sh
        t_end = min(Tt, t_on + a.horizon)
        own, sh = run(t_on, t_on, t_end)
        bm = ball[t_on:t_end]
        rec = dict(scene=d.name, t_on=t_on, open={}, roll={})
        for v in QUAD:
            rec["open"][v] = dict(
                own_all=own[v].mean(1).tolist(), sh_all=sh[v].mean(1).tolist(),
                own_ball=[float(own[v][i][bm[i]].mean()) if bm[i].any() else None for i in range(t_end - t_on)],
                sh_ball=[float(sh[v][i][bm[i]].mean()) if bm[i].any() else None for i in range(t_end - t_on)])
        for tc in range(a.t_min, Tt - a.k + 1):
            own, _ = run(tc, tc, tc + a.k)
            rec["roll"][tc] = {v: float(own[v].mean()) for v in QUAD}
        rows.append(rec)
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(part)  # atomic: a kill mid-write cannot corrupt the saved scenes
        n_new += 1
        del x, tgt
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / n_new:.0f}s/scene)", flush=True)
    dst.write_text(json.dumps(rows))
    part.unlink(missing_ok=True)
    summarize(rows, a.model)
    print(f"-> {dst}")


def summarize(rows, model):
    def quad(s):
        return s["gone1"] + s["appear1"] - s["stop1"] - s["none"]

    def content(s):
        return s["stop1"] + s["appear1"] - s["none"] - s["gone1"]

    def mean_ok(xs):
        xs = [x for x in xs[2:] if x is not None]
        return float(np.mean(xs)) if xs else np.nan

    def line(name, q, c=None):
        q = np.array(q) * 1e3
        q = q[~np.isnan(q)]
        extra = f"  content {np.nanmean(np.array(c) * 1e3):+8.2f}" if c is not None else ""
        print(f"  {name:<44} quad {q.mean():+8.2f} ± {q.std() / np.sqrt(len(q)):.2f}  pairwise {(q > 0).mean():5.0%}{extra}")
    print(f"\n{model}, {len(rows)} scenes, x1e3. From the controlled forecast measure to benchmark surprise:")
    for lab, key in (("L0 open, shared targets, ball spot", "sh_ball"), ("L1 open, own targets, ball spot", "own_ball"),
                     ("L2 open, own targets, whole frame", "own_all")):
        S = [{v: mean_ok(r["open"][v][key]) for v in QUAD} for r in rows]
        line(lab, [quad(s) for s in S], [content(s) for s in S])
    for r in rows:
        r["roll"] = {int(k): v for k, v in r["roll"].items()}
    S = [{v: float(np.mean([r["roll"][tc][v] for tc in range(r["t_on"] + 2, r["t_on"] + 11) if tc in r["roll"]]))
          for v in QUAD} for r in rows]
    line("L3 rolling (reveal in context), own, frame", [quad(s) for s in S], [content(s) for s in S])
    for agg, tag in ((np.max, ""), (np.mean, "m")):
        clip = [{v: float(agg([val[v] for val in r["roll"].values()])) for v in QUAD} for r in rows]
        accs = [np.mean([c[i] > c[p] for c in clip]) for i, p in PAIRS]
        allp = np.mean([c[i] > c[p] for c in clip for i, p in PAIRS])
        au = auroc([c[v] for c in clip for v in IMP], [c[v] for c in clip for v in POS])
        nm = "max" if agg is np.max else "mean"
        print(f"  L4{tag} clip score ({nm} over time), IntPhys pairs: relative accuracy {allp:5.1%} "
              f"(empty reveal {accs[0]:.0%}, ball at reveal {accs[1]:.0%})")
        print(f"  L5{tag} clip score ({nm} over time), single clips: AUROC {100 * au:5.1f}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(json.loads(pathlib.Path(sys.argv[2]).read_text()), pathlib.Path(sys.argv[2]).stem)
    else:
        main()
