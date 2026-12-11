"""Does the encoder memory move with the hidden ball? Encoder-side counterpart of extrapolate_ablate.py.

Same scenes (every occlusion scene with >= 8 hidden frames). For each fully hidden tubelet t (h0 .. h1), the encoder
is read past-only (tubelets 0 .. t) on vanish and empty, and the memory at tubelet t is the final-block residual
difference d = h(vanish) - h(empty) (the space g and w live in). Three maps per token: ||d||, d.g, d.w (calibrated
directions, gcd/circuit_sym_dirs_gcal.pt). Saved per scene, as in extrapolate_ablate.py: lane profile (ball's row
+-1 minus the median over other rows), off-lane median, true column per hidden tubelet, last-seen column, wall.
Resumable: out/features/<model>/surprise/extrap_ablate/encoder/<id>.json.

    .venv/bin/python scripts/probe/encoder_track.py out/features/vjepa2_vit_large_r256
"""
import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    from src.hub import backbones
    enc, _ = getattr(backbones, cfg["model"])(pretrained=True)
    enc = enc.cuda().eval()
    dirs = torch.load(fd / "gcd" / "circuit_sym_dirs_gcal.pt")
    dirs = {k: (v / v.norm()).float().cuda() for k, v in dirs.items()}
    cap = {}
    enc.blocks[-1].register_forward_hook(lambda m, i, o: cap.__setitem__("res", o[0] if isinstance(o, tuple) else o))
    ds = OcclusionDataset(cfg["root"], variants=("vanish", "empty"), res=cfg["res"])
    pick = [i for i, r in enumerate(ds.rows) if r["hidden"][1] - r["hidden"][0] >= a.min_frames]
    if a.limit:
        pick = pick[: a.limit]
    dst = fd / "surprise" / "extrap_ablate" / "encoder"
    dst.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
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
        x = {v: s["video"][v][None].cuda() for v in ("vanish", "empty")}
        row = int(tl["obj_patch"][h0 - 1, 0])
        lane = torch.zeros(G, dtype=torch.bool)
        lane[max(row - 1, 0): row + 2] = True
        maps = {"norm": [], "g": [], "w": []}
        for t in range(h0, h1 + 1):
            ctx = torch.arange((t + 1) * P, device="cuda")[None]
            h = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for v in x:
                    enc(x[v], masks=[ctx])
                    h[v] = cap["res"][0, t * P:(t + 1) * P].float()
            d = h["vanish"] - h["empty"]
            maps["norm"].append(d.norm(dim=-1).view(G, G).cpu())
            maps["g"].append((d @ dirs["g"]).view(G, G).cpu())
            maps["w"].append((d @ dirs["w"]).view(G, G).cpu())
        c = s["labels"]["centre_px"][torch.arange(1, Tt * 2, 2)][:, 0] / 16 - 0.5
        occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
        cols = torch.nonzero(occ.any(0))[:, 0]
        rec = dict(id=int(ds.rows[si]["id"]), duration=int(ds.rows[si]["duration"]), G=G, h0=h0, h1=h1, row=row,
                   last_col=round(float(c[h0 - 1]), 2), true_col=[round(float(v), 2) for v in c[h0:h1 + 1]],
                   wall=[int(cols.min()), int(cols.max())], model=cfg["model"])
        for k, v in maps.items():
            dd = torch.stack(v)
            base = dd[:, ~lane, :].flatten(1).median(1).values
            prof = dd[:, lane, :].mean(1) - base[:, None]
            rec[k] = dict(prof=[[round(float(q), 5) for q in r] for r in prof], base=[round(float(q), 5) for q in base],
                          full=[[[round(float(q), 5) for q in rr] for rr in m] for m in dd])
        f_out.write_text(json.dumps(rec))
        done += 1
        del x
        torch.cuda.empty_cache()
        print(f"[encoder] scene {n + 1}/{len(pick)} id {rec['id']} D={rec['duration']} hidden {h0}-{h1} "
              f"({(time.time() - t0) / done:.1f}s/scene this run)", flush=True)
    print(f"-> {dst} ({len(list(dst.glob('*.json')))} scenes)")


if __name__ == "__main__":
    main()
