"""IntPhys dev set under Garrido et al.'s protocol, with our memory circuits silenced.

Data: ~/data/intphys/dev_x/dev/O{1,2,3} (permanence, shape constancy, continuity), 30 scenes x 4 clips, 100 frames,
pixel-exact 2x2 quadruplets (two clips share the start, two the end; possible / impossible on the diagonals).

Protocol (Garrido et al. 2025, A.7 and Table S3, IntPhys row): frame skip 2 (50 frames), windows of C+M = 16 frames at
stride 2; the context encoder sees the first C frames of the window (past-only, masks=[ctx]), the predictor predicts
the rest, the target is the encoder on the whole window (V-JEPA 2: layer-normed hub encoder; 2.1: layer-normed ViT-G
teacher); surprise S_t = mean |pred - target| over the predicted tokens; C in {2,4,6,8,10}; for IntPhys the minimum
over C is taken per start frame. Clip score = mean (pairs) or max (single clips) over t. Not reproduced: their model
(V-JEPA 1) and their resolution (we use each model's own: 256 / 384).

Silencing (context encoder only; targets untouched): head sets from gcd/head_sets.json (zeroed at every token), and
del_g / del_w (the flag / wall direction projected out of the pre-norm residual at the last block, every token).

    .venv/bin/python scripts/probe/intphys_eval.py --model vjepa2_vit_large --res 256 --blocks O1
    .venv/bin/python scripts/probe/intphys_eval.py --summarize out/intphys/<model>_O1.json
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from occlusion_dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from reveal_quad_intervene import HeadZero  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
DATA = pathlib.Path.home() / "data" / "intphys" / "dev_x" / "dev"
WIN, STRIDE, SKIP, CTXS = 16, 2, 2, (2, 4, 6, 8, 10)
FEATS = {"vjepa2_vit_large": "vjepa2_vit_large_r256", "vjepa2_1_vit_large_384": "vjepa2_1_vit_large_384_r384"}


def load_clip(d, res):
    files = sorted((d / "scene").glob("*.png"))[::SKIP]
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    x = torch.from_numpy(x).permute(3, 0, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor(IMAGENET_MEAN).view(3, 1, 1, 1)) / torch.tensor(IMAGENET_STD).view(3, 1, 1, 1)


class DirDel:
    """forward-pre-hook on the final norm (enc.norm; 2.1 enc.norms_block[-1]): project direction u out of the pre-norm residual at every token."""
    def __init__(self, enc):
        self.u = None
        (enc.norm if hasattr(enc, "norm") else enc.norms_block[-1]).register_forward_pre_hook(self.hook)  # 2.1: final norm

    def hook(self, m, i):
        if self.u is None:
            return None
        r = i[0].float()
        r = r - (r @ self.u)[..., None] * self.u
        return (r.to(i[0].dtype),)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--blocks", default="O1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="", help="comma list; default all")
    ap.add_argument("--out", default="out/intphys")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(json.loads(pathlib.Path(a.summarize).read_text()))
    is21 = "2_1" in a.model
    fd = REPO / "out" / "features" / FEATS[a.model] / "gcd"
    hs = json.loads((fd / "head_sets.json").read_text())["sets"]
    dirs = torch.load(fd / "circuit_sym_dirs_gcal.pt")
    conds = ["none"] + sorted(hs) + ["del_g"] + (["del_w"] if "w" in dirs else [])
    if a.conds:
        conds = [c for c in conds if c in a.conds.split(",")]
    G = a.res // 16
    P = G * G
    T = 100 // SKIP
    starts = list(range(0, T - WIN + 1, STRIDE))
    clips = []
    for blk in a.blocks.split(","):
        for s in sorted(p.name for p in (DATA / blk).iterdir()):
            for i in (1, 2, 3, 4):
                d = DATA / blk / s / str(i)
                clips.append(dict(block=blk, scene=s, clip=i, dir=str(d),
                                  possible=json.loads((d / "status.json").read_text())["header"]["is_possible"]))
    if a.limit:
        keep = sorted({(c["block"], c["scene"]) for c in clips})[: a.limit]
        clips = [c for c in clips if (c["block"], c["scene"]) in keep]
    from src.hub import backbones
    t0 = time.time()
    # targets: per clip, per window, the predicted part (tokens of frames >= 2) kept for all C.
    # Cached on disk (2.1 at 384 px with ViT-G targets is ~30 GB: too large for RAM); reused if present.
    cdir = REPO / a.out / f"cache_{a.model}"
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = lambda c: cdir / f"{c['block']}_{c['scene']}_{c['clip']}.pt"  # noqa: E731
    todo = [c for c in clips if not cpath(c).exists()]
    if is21 and todo:
        from teacher import load_teacher
        tenc = load_teacher()
        tfn = lambda x: F.layer_norm(tenc(x.half()).float(), (1664,))  # noqa: E731
    elif not is21:
        enc, pred = getattr(backbones, a.model)(pretrained=True)
        enc, pred = enc.cuda().eval(), pred.cuda().eval()
        tfn = lambda x: F.layer_norm(enc(x).float(), (enc.embed_dim,))  # noqa: E731
    for c in todo:
        x = load_clip(pathlib.Path(c["dir"]), a.res)
        W = torch.stack([x[:, s0:s0 + WIN] for s0 in starts]).cuda()  # (nW, 3, 16, H, W)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            bt = 2 if is21 else 6
            z = torch.cat([tfn(W[i:i + bt]) for i in range(0, len(W), bt)])
        torch.save(z[:, P:].half().cpu().clone(), cpath(c))  # tokens of frames >= 2
    print(f"targets done: {len(todo)} computed, {len(clips) - len(todo)} cached ({time.time() - t0:.0f}s)", flush=True)
    if is21 and todo:
        del tenc
        torch.cuda.empty_cache()
    if is21:
        enc, pred = getattr(backbones, a.model)(pretrained=True)
        enc, pred = enc.cuda().eval(), pred.cuda().eval()
    hz, dd = HeadZero(enc), DirDel(enc)
    for c in clips:
        x = load_clip(pathlib.Path(c["dir"]), a.res)
        W = torch.stack([x[:, s0:s0 + WIN] for s0 in starts]).cuda()
        Z = torch.load(cpath(c)).cuda().float()
        c["S"] = {}
        for cond in conds:
            hz.set(hs.get(cond))
            if cond.startswith("del_"):
                u = dirs[cond[-1]].cuda().float()
                dd.u = u / u.norm()
            per_c = []
            for C in CTXS:
                nc = (C // 2) * P
                ctx = torch.arange(nc, device="cuda")[None].expand(len(W), -1)
                tg = torch.arange(nc, (WIN // 2) * P, device="cuda")[None].expand(len(W), -1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    zc = enc(W, masks=[ctx])
                    o = pred(zc, [ctx], [tg])
                    q = (o[0] if isinstance(o, tuple) else o).float()
                per_c.append((q - Z[:, nc - P:]).abs().mean((1, 2)).cpu().numpy())  # (nW,)
            hz.set(None)
            dd.u = None
            c["S"][cond] = np.stack(per_c).tolist()  # (len(CTXS), nW)
        n = clips.index(c) + 1
        if n % 4 == 0:
            print(f"{n}/{len(clips)} {c['block']}/{c['scene']} ({(time.time() - t0) / n:.1f}s/clip)", flush=True)
    dst = pathlib.Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / f"{a.model}_{a.blocks.replace(',', '')}.json"
    f.write_text(json.dumps(clips))
    print(f"-> {f}")
    summarize(clips)


def summarize(clips):
    from sklearn.metrics import roc_auc_score
    conds = list(clips[0]["S"])
    for blk in sorted({c["block"] for c in clips}):
        cl = [c for c in clips if c["block"] == blk]
        scenes = sorted({c["scene"] for c in cl})
        print(f"\n=== {blk}: {len(scenes)} scenes. Garrido scoring: min over C per window; clip = mean (pairs) / max (AUROC)")
        print(f"{'cond':>14} | quad acc (mean / max)  quad Δ mean ×1e3 [kept] | pairs: same-start same-end all | AUROC(max)")
        base = None
        for cond in conds:
            sc = {}
            for c in cl:
                s = np.array(c["S"][cond]).min(0)  # min over C, per window
                sc[(c["scene"], c["clip"])] = (s.mean(), s.max(), c["possible"])
            qa_m, qa_x, dl, ss, se, al = [], [], [], [], [], []
            vids = []
            for s in scenes:
                v = {i: sc[(s, i)] for i in (1, 2, 3, 4)}
                pos = [i for i in v if v[i][2]]
                imp = [i for i in v if not v[i][2]]
                d_m = sum(v[i][0] for i in imp) - sum(v[i][0] for i in pos)
                d_x = sum(v[i][1] for i in imp) - sum(v[i][1] for i in pos)
                qa_m.append(d_m > 0)
                qa_x.append(d_x > 0)
                dl.append(d_m * 1e3)
                X = {i: np.stack([np.asarray(Image.open(f)) for f in sorted(
                    (DATA / blk / s / str(i) / "scene").glob("*.png"))[:1]]) for i in (1, 2, 3, 4)}
                for p_ in pos:
                    for i_ in imp:
                        same_start = bool((X[p_] == X[i_]).all())
                        ok = v[i_][0] > v[p_][0]
                        (ss if same_start else se).append(ok)
                        al.append(ok)
                vids += [(v[i][1], 0 if v[i][2] else 1) for i in v]
            au = roc_auc_score([y for _, y in vids], [s for s, _ in vids]) * 100
            if base is None:
                base = np.mean(dl)
            print(f"{cond:>14} | {np.mean(qa_m):5.0%} / {np.mean(qa_x):5.0%}   {np.mean(dl):+8.2f} ± {np.std(dl) / np.sqrt(len(dl)):.2f}"
                  f" [{100 * np.mean(dl) / base:4.0f}%] | {np.mean(ss):5.0%} {np.mean(se):5.0%} {np.mean(al):5.0%} | {au:5.1f}")


if __name__ == "__main__":
    main()
