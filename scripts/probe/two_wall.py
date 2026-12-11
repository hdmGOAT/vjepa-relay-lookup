"""Which wall is the ball behind? Per-wall traces in the two-wall set (two_wall_scene.py).

For every tubelet t and variant v in {A, AtoB, B}, per token the difference from the empty clip
    d_v(t) = mean |LN(f_v) - LN(f_empty)|  over features
for three representations: the student encoder given tubelets <= t only, read at t ("past"; no future), the
student on the full clip ("full"), and, for V-JEPA 2.1, the ViT-G teacher on the full clip ("teacher"; cached
by teacher_cache.py). Readouts per tubelet, as a ratio to the clip-wide level (median over tokens away from both
walls):
    wall A   mean over wall A's box          wall B   mean over wall B's box
and, with no empty clip involved, the direct history contrast A vs AtoB (both have a ball; a global flag of
equal strength cancels): |LN(f_A) - LN(f_AtoB)| on wall A, wall B and far tokens.
Summary over the identical tail (tubelets entirely at or after params.tail):
    selectivity = (wall A - wall B) / mean(wall A, wall B)    (> 0: A marked more, < 0: B, 0: no preference)

    .venv/bin/python scripts/probe/two_wall.py out/two_wall_v1 --model vjepa2_1_vit_large_384 --res 384
    .venv/bin/python scripts/probe/two_wall.py out/two_wall_v1 --model vjepa2_vit_large --res 256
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
from multi_flag import load_video  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
VARS = ("empty", "A", "AtoB", "B")
HEIGHT = 1.5  # wall height (2 * WALL_HALF_H in two_wall_scene.py)


def wall_tokens(cx, w, res, G, patch=16):
    """(G, G) bool: patches whose centre falls in the projected box of a wall centred at x = cx."""
    y = -geometry.OCC_HALF_DEPTH
    pts = np.array([[cx - w / 2, y, 0.0], [cx + w / 2, y, 0.0], [cx - w / 2, y, HEIGHT], [cx + w / 2, y, HEIGHT]])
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
    ap.add_argument("--no_past", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    from src.hub import backbones
    enc, _ = getattr(backbones, a.model)(pretrained=True)
    enc = enc.cuda().eval()
    D = enc.embed_dim
    G = a.res // 16
    P = G * G
    out, t0 = [], time.time()
    for n, d in enumerate(scenes):
        meta = json.loads((d / "A" / "meta.json").read_text())
        p = meta["params"]
        Tt = meta["n_frames"] // 2
        mA, mB = wall_tokens(p["cA"], p["occ_width"], a.res, G), wall_tokens(p["cB"], p["occ_width"], a.res, G)
        near = F.max_pool2d((mA | mB).float()[None, None], 3, stride=1, padding=1)[0, 0] > 0
        far = (~near).flatten()
        x = {v: load_video(d / v, a.res)[None].cuda() for v in VARS}
        reps = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            reps["full"] = {v: F.layer_norm(enc(x[v]).float()[0], (D,)).view(Tt, P, D) for v in VARS}
            if not a.no_past:
                past = {v: [] for v in VARS}
                for t in range(Tt):
                    ctx = torch.arange((t + 1) * P, device="cuda")[None]
                    for v in VARS:
                        past[v].append(F.layer_norm(enc(x[v], masks=[ctx]).float()[0, t * P:], (D,)))
                reps["past"] = {v: torch.stack(past[v]) for v in VARS}
        if is21:
            tdir = root / "teacher" / d.name
            if all((tdir / f"{v}.pt").exists() for v in VARS):
                reps["teacher"] = {v: torch.load(tdir / f"{v}.pt").cuda().float().view(Tt, P, -1) for v in VARS}
        rec = dict(scene=d.name, tail=p["tail"], hidden_A=p["hidden_A"], hidden_B=p["hidden_B"], gap_visible=p["gap_visible"])
        A_, B_ = mA.flatten().cuda(), mB.flatten().cuda()
        farc = far.cuda()
        for k, R in reps.items():
            rk = {}
            for v in ("A", "AtoB", "B"):
                dd = (R[v] - R["empty"]).abs().mean(-1)  # (Tt, P)
                base = dd[:, farc].median(1).values.clamp(min=1e-6)
                rk[v] = dict(wallA=(dd[:, A_].mean(1) / base).tolist(), wallB=(dd[:, B_].mean(1) / base).tolist(),
                             base=base.tolist())
            dh = (R["A"] - R["AtoB"]).abs().mean(-1)
            rk["A_vs_AtoB"] = dict(wallA=dh[:, A_].mean(1).tolist(), wallB=dh[:, B_].mean(1).tolist(),
                                   far=dh[:, farc].mean(1).tolist())
            rec[k] = rk
        out.append(rec)
        del x, reps
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    # summary over the identical tail: tubelets whose both frames are >= tail (1-based frame f is tubelet (f-1)//2)
    print(f"\n{a.model}, {len(out)} scenes; ratio to the clip-wide level over the identical tail "
          f"(mean ± s.e.); selectivity > 0 = wall A marked more, < 0 = wall B")
    keys = [k for k in ("teacher", "full", "past") if all(k in r for r in out)]
    summ = {}
    for k in keys:
        summ[k] = {}
        for v in ("A", "AtoB", "B"):
            wa, wb, sel = [], [], []
            for r in out:
                t_first = r["tail"] // 2  # first tubelet with both frames (2t+1, 2t+2) at or after the tail frame
                ra = np.mean(r[k][v]["wallA"][t_first:])
                rb = np.mean(r[k][v]["wallB"][t_first:])
                wa.append(ra)
                wb.append(rb)
                sel.append((ra - rb) / ((ra + rb) / 2))  # relative difference between the walls
            se = lambda z: np.std(z) / np.sqrt(len(z))
            summ[k][v] = dict(wallA=float(np.mean(wa)), wallB=float(np.mean(wb)), sel=float(np.mean(sel)),
                              sel_pos=float(np.mean(np.array(sel) > 0)))
            print(f"  {k:>7} {v:>4}: wall A {np.mean(wa):.3f}±{se(wa):.3f}  wall B {np.mean(wb):.3f}±{se(wb):.3f}  "
                  f"selectivity {np.mean(sel):+.2f}±{se(sel):.2f} (A-side in {np.mean(np.array(sel) > 0):.0%})")
        hA = [np.mean(r[k]["A_vs_AtoB"]["wallA"][(r["tail"]) // 2:]) for r in out]
        hB = [np.mean(r[k]["A_vs_AtoB"]["wallB"][(r["tail"]) // 2:]) for r in out]
        hF = [np.mean(r[k]["A_vs_AtoB"]["far"][(r["tail"]) // 2:]) for r in out]
        print(f"  {k:>7} A vs AtoB (no empty): wall A {np.mean(hA):.4f}  wall B {np.mean(hB):.4f}  far {np.mean(hF):.4f}")
        summ[k]["A_vs_AtoB"] = dict(wallA=float(np.mean(hA)), wallB=float(np.mean(hB)), far=float(np.mean(hF)))
    dst = root / f"two_wall_{a.model}.json"
    dst.write_text(json.dumps(dict(model=a.model, res=a.res, summary=summ, scenes=out)))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
