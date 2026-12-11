"""Does the model read the wall's motion (sink / lift / fall) as unnatural? Ball-free clips (wall_motion set).

For each scene and motion, V-JEPA 2 predictor surprise S(tc) = mean L1 between the prediction of the next
--k tubelets from tubelets < tc and layer_norm(encoder(full clip)), over all tokens and over the wall's
region (its upright box, dilated by 1 patch), compared with the same scene's static-wall clip:
    dS(tc) = S_motion(tc) - S_static(tc)
around the first moving tubelet. Every motion has an unpredictable onset, so some spike is expected;
the comparison is between motions, and whether dS falls once the motion is under way (predictable) or
stays high (the model cannot follow it).

    .venv/bin/python scripts/probe/wall_surprise.py out/wall_motion
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from extract import REPO  # noqa: E402,F401
from flag_heads import occluder_tokens  # noqa: E402
from multi_flag import load_video  # noqa: E402

MOTIONS = ("sink", "lift", "fall")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D = enc.embed_dim
    seeds = sorted({d.name.split("_")[0] for d in root.iterdir() if d.is_dir()})
    rows = {m: [] for m in MOTIONS}
    for s in seeds:
        dirs = {m: root / f"{s}_{m}" / "none" for m in ("static",) + MOTIONS}
        if not all((d / "meta.json").exists() for d in dirs.values()):
            continue
        meta = json.loads((dirs["static"] / "meta.json").read_text())
        p, n = meta["params"], meta["n_frames"]
        G, Tt = a.res // 16, n // 2
        P = G * G
        wall = occluder_tokens(dict(occ_width=p["occ_width"]), a.res, G, Tt).view(Tt, G, G)
        wall = (F.max_pool2d(wall.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0)
        t_on = (p["reveal"] - 1) // 2  # tubelet holding the first moving frame
        S = {}
        for m, d in dirs.items():
            x = load_video(d, a.res)[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tgt = F.layer_norm(enc(x).float()[0], (D,))
                S[m] = {}
                for tc in range(max(3, t_on - 4), min(Tt - a.k + 1, t_on + 12)):
                    ctx = torch.arange(tc * P, device="cuda")[None]
                    tg = torch.arange(tc * P, (tc + a.k) * P, device="cuda")[None]
                    o = pred(enc(x, masks=[ctx]), [ctx], [tg])
                    e = ((o[0] if isinstance(o, tuple) else o)[0].float() - tgt[tg[0]]).abs().mean(-1)
                    wm = wall[tc: tc + a.k].flatten().cuda()
                    S[m][tc - t_on] = (float(e.mean()), float(e[wm].mean()))
        for m in MOTIONS:
            rows[m].append({rel: (S[m][rel][0] - S["static"][rel][0], S[m][rel][1] - S["static"][rel][1])
                            for rel in S[m]})
        print(f"{s}: onset tubelet {t_on}", flush=True)
    rels = sorted(set.intersection(*[set(r) for m in MOTIONS for r in rows[m]]))
    print(f"\n{len(rows['sink'])} scenes. dS = S(motion) - S(static wall); context ends at tubelet (onset + rel); "
          f"targets = the next {a.k} tubelets (so rel = -1 is the first prediction that includes motion)")
    print(f"{'rel':>4} | " + " | ".join(f"{m:>6}: all    wall" for m in MOTIONS))
    for rel in rels:
        print(f"{rel:+4d} | " + " | ".join(
            f"{np.mean([r[rel][0] for r in rows[m]]):+.4f} {np.mean([r[rel][1] for r in rows[m]]):+.4f}" for m in MOTIONS))
    out = root / f"wall_surprise_{a.model}.json"
    out.write_text(json.dumps({m: [{str(k): v for k, v in r.items()} for r in rows[m]] for m in MOTIONS}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
