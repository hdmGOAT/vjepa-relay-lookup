"""Which stored copy of the memory does the predictor read? Region-restricted memory deletion on the reveal set.

As reveal_quad_intervene.py (open loop, context ends at the reveal onset, shared targets, predictor untouched), but
patch_hidden is restricted in space: at the context tubelets where a clip is pixel-identical to its history-free
twin (gone1/exit1 <- none, stop1 <- appear1), the encoder outputs are replaced by the twin's only at the tokens of
one region. Regions (disjoint, per scene):
    wall   occluder tokens (static before the reveal)
    lane   rows the ball covered while visible, +-1, minus the wall
    far    every other token
Conditions:
    none, all (= patch_hidden), wall, lane, far,
    rand_far_k   as many random tokens as far, drawn from the whole grid (k = 0, 1, 2)
    far_25 / far_50 / far_75   a random 25 / 50 / 75% of the far tokens (seed 0): redundancy curve
Retained share of quad (impossible - possible) and of content (ball in view at the reveal; control) per condition.
Resumable: one file per scene in <root>/region_delete/<model>/<scene>.json.

    .venv/bin/python scripts/probe/reveal_region_delete.py out/reveal_v1 --model vjepa2_vit_large --res 256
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
from reveal_quad import QUAD, _combos  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
TWIN = dict(gone1="none", none="none", exit1="none", stop1="appear1", appear1="appear1")


# conditions; files from an earlier run that lack one are completed in place (only the missing ones are computed)
CONDS = ["none", "all", "wall", "lane", "far", "offwall", "rand_far_0", "rand_far_1", "rand_far_2",
         "far_25", "far_50", "far_75"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tdir", default="teacher", help="V-JEPA 2.1 teacher targets folder under root (teacher_r256 at 256 px)")
    ap.add_argument("--tag", default=None, help="output folder name (default: the model name)")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and (d / "appear1" / "meta.json").exists())
    scenes = scenes[: a.limit] if a.limit else scenes
    dst = root / "region_delete" / (a.tag or a.model)
    dst.mkdir(parents=True, exist_ok=True)
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    t0, done = time.time(), 0
    for n, d in enumerate(scenes):
        f_out = dst / f"{d.name}.json"
        old = json.loads(f_out.read_text()) if f_out.exists() else None
        if old is not None and all(c in old["open"] for c in CONDS):
            continue
        meta = json.loads((d / "none" / "meta.json").read_text())
        p, Tt = meta["params"], meta["n_frames"] // 2
        t_on = (p["reveal"] - 1) // 2
        vs = list(QUAD) + (["exit1"] if (d / "EXIT1_OK").exists() else [])
        x = {v: load_video(d / v, a.res)[None].cuda() for v in vs}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if is21:
                tgt = {v: torch.load(root / a.tdir / d.name / f"{v}.pt").cuda().float() for v in vs}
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
        # regions on the G x G grid
        wall = occluder_tokens(dict(occ_width=p["occ_width"]), a.res, G, 1).view(G, G)
        seen = (x["gone1"][0, :, : 2 * t_on] - x["none"][0, :, : 2 * t_on]).abs().amax(0)  # ball visible, pre-reveal
        seen = seen.view(t_on, 2, G, 16, G, 16).amax((0, 1, 3, 5)) > 1e-6  # (G, G)
        rows = torch.nonzero(seen.any(1))[:, 0]
        lane = torch.zeros(G, G, dtype=torch.bool, device=wall.device)
        lane[max(int(rows.min()) - 1, 0): int(rows.max()) + 2] = True
        lane &= ~wall.to(lane.device)
        wall = wall.to(lane.device)
        far = ~wall & ~lane
        g = torch.Generator().manual_seed(int(d.name.split("_")[-1]) if d.name.split("_")[-1].isdigit() else n)
        regions = {"all": torch.ones(G, G, dtype=torch.bool), "wall": wall, "lane": lane, "far": far,
                   "offwall": lane | far}
        nf = int(far.sum())
        for k in range(3):
            m = torch.zeros(P, dtype=torch.bool)
            m[torch.randperm(P, generator=g)[:nf]] = True
            regions[f"rand_far_{k}"] = m.view(G, G)
        fi = torch.nonzero(far.flatten())[:, 0]
        perm = fi[torch.randperm(len(fi), generator=g)]
        for q in (25, 50, 75):
            m = torch.zeros(P, dtype=torch.bool)
            m[perm[: round(len(fi) * q / 100)]] = True
            regions[f"far_{q}"] = m.view(G, G)
        t_end = min(Tt, t_on + a.horizon)
        ctx = torch.arange(t_on * P, device="cuda")[None]
        tg = torch.arange(t_on * P, t_end * P, device="cuda")[None]
        hid = {v: same(v, TWIN[v])[:t_on].repeat_interleave(P) for v in vs}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            z0 = {v: enc(x[v], masks=[ctx]) for v in vs}
        rec = dict(scene=d.name, model=a.model, n_hidden_ctx=int(hid["gone1"].sum()) // P,
                   n_tokens={k: int(m.sum()) for k, m in regions.items()}, open=dict(old["open"]) if old else {})
        assert list(regions) == CONDS[1:]
        for c in [c for c in CONDS if c not in rec["open"]]:
            z = dict(z0)
            if c != "none":
                sp = regions[c].flatten().to(hid["gone1"].device).repeat(t_on)
                for v in vs:
                    if TWIN[v] == v:
                        continue
                    m = hid[v] & sp
                    zz = z0[v].clone()
                    zz[0, m] = z0[TWIN[v]][0, m]
                    z[v] = zz
            S = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in vs:
                    o = pred(z[v], [ctx], [tg])
                    q = (o[0] if isinstance(o, tuple) else o)[0].float()
                    S[v] = (q - tgt[TWIN[v]][tg[0]]).abs().mean(-1)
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
        f_out.write_text(json.dumps(rec))
        done += 1
        del x, tgt, z0
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} tokens wall/lane/far {rec['n_tokens']['wall']}/"
              f"{rec['n_tokens']['lane']}/{rec['n_tokens']['far']} ({(time.time() - t0) / done:.0f}s/scene)", flush=True)
    print(f"-> {dst} ({len(list(dst.glob('*.json')))} scenes)")


if __name__ == "__main__":
    main()
