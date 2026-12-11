"""Where does the predictor expect a hidden ball, and does that expectation come from the encoder memory?

Extension of extrapolate.py to every occlusion scene with >= 8 hidden frames (no target-based map, so no teacher
cache is needed), with a memory-deletion intervention in the rolling mode.

Contexts reappear vs empty, pixel-identical while the ball is hidden. Expectation map, per predicted token:
    d = || pred(reappear ctx) - pred(empty ctx) ||_2           (no targets)
    open     context = tubelets < h0 (ends as the ball is fully hidden); predict h0 .. t_end, intact only
    rolling  context = tubelets < tc for tc = h0 .. t_end - k; predict the next k, keep the first
             conditions: intact; patch_hidden = the reappear context's encoder outputs at fully hidden tubelets
             [h0, tc) replaced by the empty context's (deletes the memory carried there, keeps the visible frames)
Head conditions (--cond <head set>, rolling only): the set's heads are zeroed in the encoder at every token, for
both contexts (as in the consequence test); the expectation is then pred(reappear) - pred(empty) under that encoder.
Resumable: one file per scene, out/features/<model>/surprise/extrap_ablate/<cond>/<id>.json; finished scenes are
skipped, so a run can be killed and restarted at any point.
Saved per scene: lane profile (ball's row +-1, minus the median over the other rows, raw units), the off-lane median
(clip-wide part), true column per predicted tubelet, last-seen column, wall columns.
Metric (fixed before the run; vault Experiments/Extrapolation ablation.md) is computed by extrapolate_ablate_summary.py.

    .venv/bin/python scripts/probe/extrapolate_ablate.py out/features/vjepa2_vit_large_r256                 # base
    .venv/bin/python scripts/probe/extrapolate_ablate.py out/features/vjepa2_vit_large_r256 --cond top12_far
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402
from reveal_quad_intervene import HeadZero  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--after", type=int, default=6, help="tubelets predicted past the reappearance")
    ap.add_argument("--min_frames", type=int, default=8, help="min hidden span in frames (as extrapolate.py)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cond", default="base", help="base (open + rolling intact + patch_hidden) or a head set name")
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    from src.hub import backbones
    enc, pred = getattr(backbones, cfg["model"])(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    hz = HeadZero(enc)
    if a.cond != "base":
        hz.set(json.loads((fd / "gcd" / "head_sets.json").read_text())["sets"][a.cond])
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    pick = [i for i, r in enumerate(ds.rows) if r["hidden"][1] - r["hidden"][0] >= a.min_frames]
    if a.limit:
        pick = pick[: a.limit]
    ac = torch.autocast("cuda", dtype=torch.float16)
    t0, done = time.time(), 0
    dst = fd / "surprise" / "extrap_ablate" / a.cond
    dst.mkdir(parents=True, exist_ok=True)
    for n, si in enumerate(pick):
        f_out = dst / f"{int(ds.rows[si]['id']):04d}.json"
        if f_out.exists():
            continue
        s = ds[si]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        hid_t = torch.nonzero(tl["hidden"])[:, 0]
        if len(hid_t) < 3:
            f_out.write_text(json.dumps(dict(id=int(ds.rows[si]["id"]), skipped="fewer than 3 hidden tubelets")))
            continue
        h0, h1 = int(hid_t[0]), int(hid_t[-1])
        t_end = min(Tt, h1 + 1 + a.after)
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        row = int(tl["obj_patch"][h0 - 1, 0])
        lane = torch.zeros(G, dtype=torch.bool)
        lane[max(row - 1, 0): row + 2] = True

        def reduce(dd):  # (n_t, G, G) -> lane profile (n_t, G), off-lane median (n_t,)
            base = dd[:, ~lane, :].flatten(1).median(1).values
            return (dd[:, lane, :].mean(1) - base[:, None]), base

        def encode(tc):
            ctx = torch.arange(tc * P, device="cuda")[None]
            with torch.no_grad(), ac:
                z = {v: enc(x[v], masks=[ctx]) for v in x}
            return ctx, z

        def predict(z, ctx, tg):
            with torch.no_grad(), ac:
                o = pred(z, [ctx], [tg])
            return (o[0] if isinstance(o, tuple) else o)[0].float()

        maps = []
        if a.cond == "base":  # open: context ends at h0
            ctx, z = encode(h0)
            tg = torch.arange(h0 * P, t_end * P, device="cuda")[None]
            po = {v: predict(z[v], ctx, tg) for v in z}
            maps.append(("open", (po["reappear"] - po["empty"]).norm(dim=-1).view(-1, G, G).cpu()))
        rows = {"intact": [], "patch_hidden": []} if a.cond == "base" else {a.cond: []}
        for tc in range(h0, min(t_end, Tt - a.k + 1)):
            ctx, z = encode(tc)
            tg = torch.arange(tc * P, (tc + a.k) * P, device="cuda")[None]
            pe = predict(z["empty"], ctx, tg)
            pr = predict(z["reappear"], ctx, tg)
            if a.cond == "base":
                rows["intact"].append((pr - pe).norm(dim=-1).view(a.k, G, G)[0].cpu())
                zp = z["reappear"].clone()
                zp[:, h0 * P: tc * P] = z["empty"][:, h0 * P: tc * P]
                pp = predict(zp, ctx, tg)
                rows["patch_hidden"].append((pp - pe).norm(dim=-1).view(a.k, G, G)[0].cpu())
                del zp
            else:
                rows[a.cond].append((pr - pe).norm(dim=-1).view(a.k, G, G)[0].cpu())
            del z
        c = s["labels"]["centre_px"][torch.arange(1, Tt * 2, 2)][:, 0] / 16 - 0.5  # true column per tubelet
        occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
        cols = torch.nonzero(occ.any(0))[:, 0]
        rec = dict(id=int(ds.rows[si]["id"]), duration=int(ds.rows[si]["duration"]), G=G, h0=h0, h1=h1,
                   t_end=t_end, row=row, last_col=round(float(c[h0 - 1]), 2),
                   true_col=[round(float(v), 2) for v in c[h0:t_end]], wall=[int(cols.min()), int(cols.max())])
        for name, dd in maps + [(f"rolling_{k}", torch.stack(v)) for k, v in rows.items()]:
            prof, base = reduce(dd)
            rec[name] = dict(prof=[[round(float(q), 4) for q in r] for r in prof],
                             base=[round(float(q), 4) for q in base])
        rec["model"], rec["cond"] = cfg["model"], a.cond
        f_out.write_text(json.dumps(rec))
        done += 1
        del x
        torch.cuda.empty_cache()
        print(f"[{a.cond}] scene {n + 1}/{len(pick)} id {rec['id']} D={rec['duration']} hidden {h0}-{h1} "
              f"({(time.time() - t0) / done:.0f}s/scene this run)", flush=True)
    print(f"-> {dst} ({len(list(dst.glob('*.json')))} scenes)")


if __name__ == "__main__":
    main()
