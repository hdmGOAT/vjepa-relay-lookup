"""Full-frame maps of the shared object direction, from single videos (no matched twin).

Re-encodes a hue-balanced subset of scenes and projects EVERY token at the chosen layers onto the local
object direction estimated from the other hue bins (as in color_invariance.py). Reports, for fully
visible tubelets, whether the arg-max patch over the whole frame is the object's patch (exact / within 1;
chance = 1/G^2 and 9/G^2), the localisation error in patches, and the same for random directions.
Saves the maps (all variants) for plotting, including hidden and post-vanish tubelets.

    .venv/bin/python scripts/probe/direction_maps.py out/features/vjepa2_1_vit_large_384_r384 --per_bin 5
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract import REPO, Tap, load_encoder  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

LAYERS = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24)


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=5)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--n_rand", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    rng = np.random.default_rng(args.seed)
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    sd, metas = V["channel_sd"], V["meta"]
    U = unit(V["local"] / sd[None])
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * args.bins).astype(int), args.bins - 1)
    pick = np.concatenate([rng.choice(np.flatnonzero(hbin == b), size=min(args.per_bin, (hbin == b).sum()),
                                      replace=False) for b in range(args.bins)])
    dirs = {(l, b): unit(U[hbin != b, l].mean(0)).cuda() for l in LAYERS for b in range(args.bins)}
    rand = unit(torch.from_numpy(rng.standard_normal((args.n_rand, U.shape[-1]))).float()).cuda()
    sdc = sd.cuda()

    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    enc = load_encoder(cfg["model"]).cuda()
    tap = Tap(enc)
    stats = {l: dict(exact=[], near=[], err=[], rand_exact=[], rand_near=[]) for l in LAYERS}
    maps = {}
    for k, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        vp = s["labels"]["visible_px"]["reappear"].float()
        vis = (vp >= 0.9 * vp.max())[: Tt * 2].view(Tt, 2).all(1)
        op = tl["obj_patch"]
        sm = {}
        for v in ("reappear", "vanish", "empty"):
            H = tap.run(enc, s["video"][v][None].cuda())
            sm[v] = torch.stack([((H[l].float() / sdc[l]) @ dirs[(l, hbin[si])]).view(Tt, G, G) for l in LAYERS]).cpu()
            if v == "reappear":
                for li, l in enumerate(LAYERS):
                    X = H[l].float() / sdc[l]
                    m = sm[v][li]
                    R = (X @ rand.T).view(Tt, G, G, -1).cpu()
                    for t in torch.nonzero(vis)[:, 0].tolist():
                        a = int(m[t].flatten().argmax())
                        dr, dc = abs(a // G - int(op[t, 0])), abs(a % G - int(op[t, 1]))
                        stats[l]["exact"].append(dr == 0 and dc == 0)
                        stats[l]["near"].append(max(dr, dc) <= 1)
                        stats[l]["err"].append(float(np.hypot(dr, dc)))
                        for q in range(R.shape[-1]):
                            for sgn in (1, -1):
                                a = int((sgn * R[t, :, :, q]).flatten().argmax())
                                dr, dc = abs(a // G - int(op[t, 0])), abs(a % G - int(op[t, 1]))
                                stats[l]["rand_exact"].append(dr == 0 and dc == 0)
                                stats[l]["rand_near"].append(max(dr, dc) <= 1)
            del H
        maps[int(metas[si]["id"])] = dict(maps={v: m.half() for v, m in sm.items()}, obj_patch=op, vis=vis,
                                          hidden=tl["hidden"], switch=s["meta"]["switch_frame"], hue=float(hue[si]),
                                          duration=s["meta"]["duration"])
        print(f"scene {k + 1}/{len(pick)}", end="\r", flush=True)
    G = cfg["res"] // 16
    print(f"\nwhole-frame arg-max on single reappear videos, held-out-hue direction, {G}x{G} patches "
          f"(chance exact {1 / G ** 2:.3f}, +-1 {9 / G ** 2:.3f})")
    print(f"{'L':>3} | exact  +-1   err(patches) | random dir: exact  +-1")
    out = []
    for l in LAYERS:
        st = {k2: float(np.mean(v)) for k2, v in stats[l].items()}
        out.append(dict(layer=l, **st))
        print(f"{l:3d} | {st['exact']:.3f}  {st['near']:.3f}  {st['err']:.2f}         |   {st['rand_exact']:.3f}  {st['rand_near']:.3f}")
    torch.save(dict(maps=maps, layers=LAYERS), fd / "gcd" / "direction_maps.pt")
    (fd / "gcd" / "direction_maps.json").write_text(json.dumps(dict(scenes=[int(metas[i]["id"]) for i in pick], layers=out), indent=1))
    print(f"-> {fd}/gcd/direction_maps.pt")


if __name__ == "__main__":
    main()
