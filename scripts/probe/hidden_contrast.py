"""Ball vs true absence, in the representations themselves: how much of the hidden-period difference is memory
(past only) and how much is leaked from the future (full clip, bidirectional attention)?

Per scene (same pick as extrapolate.py) and tubelet t from the first fully hidden one to --after past the
reappearance, the per-token difference between the reappear and empty clips (pixel-matched apart from the ball),
d = mean |LN(a) - LN(b)| over features, for
    teacher   2.1 only: the ViT-G teacher on the full clip (cached targets, teacher_cache.py)
    full      the student encoder on the full clip (sees the reappearance)
    past      the student encoder given tubelets <= t only, read at tubelet t (no future)
reduced to a column profile over the ball's lane (row +-1) divided by the median over the other rows
(1 = the clip-wide level, e.g. the flag). Output in extrapolate.py's per-scene format.

    .venv/bin/python scripts/probe/hidden_contrast.py out/features/vjepa2_1_vit_large_384_r384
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
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--per_bin", type=int, default=3)
    ap.add_argument("--bins", type=int, default=6)
    ap.add_argument("--after", type=int, default=6)
    ap.add_argument("--min_hidden", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    V = torch.load(fd / "gcd" / "vectors.pt", weights_only=False)
    metas = V["meta"]
    # identical scene pick to extrapolate.py
    rng = np.random.default_rng(a.seed)
    hue = np.array([json.loads((pathlib.Path(m["dir"]) / "reappear" / "meta.json").read_text())["params"]["hue"]
                    for m in metas])
    hbin = np.minimum((hue * a.bins).astype(int), a.bins - 1)
    ok = np.array([m["hidden"][1] - m["hidden"][0] >= 2 * a.min_hidden + 2 for m in metas])
    is21 = "2_1" in cfg["model"]
    troot = pathlib.Path(cfg["root"]) / "teacher"
    if is21:
        ok &= np.array([(troot / pathlib.Path(m["dir"]).name / "reappear.pt").exists() for m in metas])
    pick = np.concatenate([rng.choice(np.flatnonzero((hbin == b) & ok), size=min(a.per_bin, ((hbin == b) & ok).sum()),
                                      replace=False) for b in range(a.bins)])
    from src.hub import backbones
    enc, _ = getattr(backbones, cfg["model"])(pretrained=True)
    enc = enc.cuda().eval()
    D = enc.embed_dim
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    out, t0 = [], time.time()
    for n, si in enumerate(pick):
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        P = G * G
        hid_t = torch.nonzero(tl["hidden"])[:, 0]
        h0, h1 = int(hid_t[0]), int(hid_t[-1])
        t_end = min(Tt, h1 + 1 + a.after)
        x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
        rep = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            f = {v: F.layer_norm(enc(x[v]).float()[0], (D,)) for v in x}
            rep["full"] = (f["reappear"] - f["empty"]).abs().mean(-1).view(Tt, G, G)[h0:t_end].cpu()
            past = []
            for t in range(h0, t_end):
                ctx = torch.arange((t + 1) * P, device="cuda")[None]
                g = {v: F.layer_norm(enc(x[v], masks=[ctx]).float()[0, t * P:], (D,)) for v in x}
                past.append((g["reappear"] - g["empty"]).abs().mean(-1).view(G, G).cpu())
            rep["past"] = torch.stack(past)
        tdir = troot / pathlib.Path(metas[si]["dir"]).name
        if is21 and (tdir / "empty.pt").exists():
            ta, tb = (torch.load(tdir / f"{v}.pt").float() for v in ("reappear", "empty"))
            rep["teacher"] = (ta - tb).abs().mean(-1).view(Tt, G, G)[h0:t_end]
        row = int(tl["obj_patch"][h0 - 1, 0])
        lane = torch.zeros(G, dtype=torch.bool)
        lane[max(row - 1, 0): row + 2] = True
        c = s["labels"]["centre_px"][torch.arange(1, Tt * 2, 2)][:, 0] / 16 - 0.5
        occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
        cols = torch.nonzero(occ.any(0))[:, 0]
        rec = dict(id=int(metas[si]["id"]), duration=s["meta"]["duration"], G=G, h0=h0, h1=h1, t_end=t_end, row=row,
                   true_col=[round(float(v), 2) for v in c[h0 - 1: t_end]], wall=[int(cols.min()), int(cols.max())])
        for k, d in rep.items():
            base = d[:, ~lane, :].flatten(1).median(1).values.clamp(min=1e-6)
            rec[k] = [[round(float(v), 3) for v in r] for r in d[:, lane, :].mean(1) / base[:, None]]
            rec[k + "_base"] = [round(float(v), 4) for v in base]
        out.append(rec)
        del x, f, g, rep
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(pick)} D={s['meta']['duration']} reps {sorted(k for k in rec if k in ('full', 'past', 'teacher'))} "
              f"({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    dst = fd / "surprise" / "hidden_contrast.json"
    dst.write_text(json.dumps(dict(model=cfg["model"], scenes=out)))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
