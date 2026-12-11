"""IntPhys 2 surprise, following the official protocol (github.com/facebookresearch/IntPhys2, prediction_evals,
config evals/intphys2/configs/vjepa_2.yaml; metrics from github.com/facebookresearch/jepa-intuitive-physics,
evals/intuitive_physics/eval.py::compute_metrics).

Protocol (as in the official code):
  - frames: every 10th frame of the 60 fps video (6 fps, 64 frames), resized to --res
  - sliding windows of 48 frames, stride 2 frames; context lengths C in {12,18,24,30,36,42} frames
  - per window: the encoder sees the first C frames (context tokens only), the predictor predicts every later
    token of the window; target = layer_norm(target encoder(full window)) (2.1: ViT-G teacher, layer-normed);
    loss = mean L1 over predicted tokens and features -> one value per window
  - "max context mode": before the windows, contexts 2,4,...,C-2 on the first 48 frames (so an event before C
    is still scored)
  - NOTE: in practice the 2-frame early pass has the largest error in every video, so with early contexts
    max-over-time is set by the opening frames, not the event; --windows_only scores as Garrido et al. did
  - surprise per video and C = max over that time series ("avg" = mean); relative accuracy = fraction of
    possible/impossible pairs where the impossible video has the higher surprise; AUROC over single videos
Pairs: within a scene, k_Possible vs k_Impossible (k = 1, 2).

Two deviations, both exact equivalences except --official_masks:
  - targets are computed once per window and shared across C; the early-context passes are computed once per
    context length and shared across C (the official loop recomputes identical values)
  - the official get_time_masks() assumes 224 px (14x14 patches per frame) whatever the resolution; at 256 px
    that puts the context/prediction boundary mid-frame and leaves the last tokens unscored. Default here:
    masks aligned to frames ((res/16)^2 tokens per frame). --official_masks reproduces the official indices.
V-JEPA 2: the hub ships one encoder (the EMA target encoder), used for both context and targets.

    .venv/bin/python scripts/probe/intphys2_surprise.py --model vjepa2_vit_large --res 256 --split Debug
    .venv/bin/python scripts/probe/intphys2_surprise.py --model vjepa2_vit_large --res 256 --condition permanence
    .venv/bin/python scripts/probe/intphys2_surprise.py --model vjepa2_vit_large --res 256 --summarize
"""
import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]

DATA = pathlib.Path("~/data/intphys2").expanduser()
CTX = (12, 18, 24, 30, 36, 42)
FPC, STRIDE, STEP = 48, 2, 10
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load(path, res):
    from decord import VideoReader, cpu
    vr = VideoReader(str(path), ctx=cpu(0))
    x = torch.from_numpy(vr.get_batch(np.arange(0, len(vr), STEP)).asnumpy()).permute(3, 0, 1, 2).float() / 255
    x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor(MEAN).view(3, 1, 1, 1)) / torch.tensor(STD).view(3, 1, 1, 1)  # (3, T, H, W)


def rows(split, condition):
    r = list(csv.DictReader(open(DATA / split / "metadata.csv")))
    if condition != "all":
        r = [x for x in r if x["condition"].lower() == condition]
    return r


def out_dir(a):
    return REPO / "out" / "intphys2" / f"{a.model}_r{a.res}{'_offmask' if a.official_masks else ''}" / a.split


def extract(a):
    from src.hub import backbones
    is21 = "2_1" in a.model
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    if is21:
        from teacher import load_teacher, teacher_targets
        teach = load_teacher()
    D, G = enc.embed_dim, a.res // 16
    P = G * G
    Pm = 196 if a.official_masks else P  # tokens per frame-pair as the masks assume
    n_tok = (FPC // 2) * P
    dst = out_dir(a)
    dst.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows(a.split, a.condition) if not (dst / f"{r['name']}.npy").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} videos to score -> {dst}", flush=True)
    dt = torch.bfloat16

    def masks(c):
        k = Pm * c // 2
        ctx = torch.arange(k, device="cuda")[None]
        tg = torch.arange(k, min(Pm * FPC // 2, n_tok), device="cuda")[None]
        return ctx, tg

    def target(xw):
        if is21:
            return teacher_targets(teach, xw)
        return F.layer_norm(enc(xw).float(), (D,))[0]

    def loss(xw, y, c):
        ctx, tg = masks(c)
        z = enc(xw, masks=[ctx])
        p = pred(z, [ctx], [tg])
        p = (p[0] if isinstance(p, tuple) else p)[0].float()
        return float((p - y[tg[0]]).abs().mean())

    t0 = time.time()
    for i, r in enumerate(todo):
        x = load(DATA / a.split / r["file_name"], a.res)[None].cuda()
        T = x.shape[2]
        starts = list(range(0, T - FPC + 1, STRIDE))
        L = np.full((len(CTX), max(CTX) // 2 - 1 + len(starts)), np.nan, np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=dt):
            early = {}
            for j, s in enumerate(starts):
                xw = x[:, :, s:s + FPC]
                y = target(xw)
                if j == 0:  # max-context mode: contexts 2..C-2 on the first window
                    for c in range(2, max(CTX) - 1, 2):
                        early[c] = loss(xw, y, c)
                for ci, C in enumerate(CTX):
                    L[ci, C // 2 - 1 + j] = loss(xw, y, C)
        for ci, C in enumerate(CTX):
            L[ci, :C // 2 - 1] = [early[c] for c in range(2, C - 1, 2)]
        np.save(dst / f"{r['name']}.npy", L)  # (len(CTX), padded time); row ci valid up to C//2-1+len(starts)
        print(f"{i + 1}/{len(todo)} {r['condition']} {r['type']} {(time.time() - t0) / (i + 1):.0f}s/video", flush=True)


def series(L, ci, early=True):
    """Time series for context CTX[ci]; early=False drops the max-context-mode passes (Garrido et al. protocol)."""
    v = L[ci][~np.isnan(L[ci])]
    return v if early else v[CTX[ci] // 2 - 1:]


def summarize(a):
    from sklearn.metrics import roc_auc_score
    src = out_dir(a)
    R = [r for r in rows(a.split, a.condition) if (src / f"{r['name']}.npy").exists()]
    S = {r["name"]: np.load(src / f"{r['name']}.npy") for r in R}
    by_scene = {}
    for r in R:
        by_scene.setdefault(r["SceneIndex"], {})[r["type"]] = r
    res = {}
    groups = {"all": lambda r: True}
    for key in ("condition", "Difficulty", "Camera"):
        for v in sorted({r[key] for r in R}):
            groups[f"{key}={v}"] = (lambda k, v: lambda r: r[k] == v)(key, v)
    E = not a.windows_only
    print(f"{a.model} r{a.res}{' official masks' if a.official_masks else ''} {a.split}: {len(R)} videos, "
          f"{'with early contexts (IntPhys 2 code)' if E else 'windows only (Garrido et al.)'}")
    print(f"{'group':>26} {'pairs':>5} " + " ".join(f"C={c:<2}max/avg  " for c in CTX) + " AUROC(max) per C")
    for gname, f in groups.items():
        line, out = [], {}
        pairs = [(v[f"{k}_Possible"], v[f"{k}_Impossible"]) for v in by_scene.values() for k in "12"
                 if f"{k}_Possible" in v and f"{k}_Impossible" in v and f(v[f"{k}_Possible"])]
        if not pairs:
            continue
        aucs = []
        for ci, C in enumerate(CTX):
            mx = np.mean([series(S[i["name"]], ci, E).max() > series(S[p["name"]], ci, E).max() for p, i in pairs]) * 100
            av = np.mean([series(S[i["name"]], ci, E).mean() > series(S[p["name"]], ci, E).mean() for p, i in pairs]) * 100
            vids = [v for pr in pairs for v in pr]
            lab = [1 if "Impossible" in v["type"] else 0 for v in vids]
            au = roc_auc_score(lab, [series(S[v["name"]], ci, E).max() for v in vids]) * 100
            out[C] = dict(rel_max=mx, rel_avg=av, auroc_max=au)
            line.append(f"{mx:5.1f}/{av:5.1f}  ")
            aucs.append(f"{au:4.1f}")
        res[gname] = dict(pairs=len(pairs), by_context=out)
        print(f"{gname:>26} {len(pairs):5d} " + " ".join(line) + " " + " ".join(aucs))
    tag = f"{a.split}_{a.condition}{'_windows' if a.windows_only else ''}"
    (src.parent / f"summary_{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"-> {src.parent}/summary_{tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--split", default="Main", choices=("Main", "Debug"))
    ap.add_argument("--condition", default="permanence", help="permanence | solidity | immutability | continuity | all")
    ap.add_argument("--official_masks", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--windows_only", action="store_true", help="summarize without the early-context passes")
    a = ap.parse_args()
    if a.split == "Debug" and a.condition == "permanence":
        a.condition = "all"
    summarize(a) if a.summarize else extract(a)


if __name__ == "__main__":
    main()
