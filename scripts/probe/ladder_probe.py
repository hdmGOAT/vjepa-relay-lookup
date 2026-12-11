"""How the activations change as the scene is built up one element at a time (ladder set, ladder_build.py).

Edges of the ladder (child vs parent: exactly one element differs, pixel-identical elsewhere). Per scene, per
tubelet t, per edge:
    past      encoder given tubelets <= t only (no future), every layer (patch embed = 0 .. L), read at t:
              d = mean |LN(h_child) - LN(h_parent)| per token
    pred      predictor output for tubelet t from the context < t:  |p_child - p_parent| per token
    err       each rung's own prediction error at t:  |p - y| per token, y = its own target (2.1: cached ViT-G
              teacher; V-JEPA 2: its encoder on the full clip, layer-normed)
    teacher   (2.1) |y_child - y_parent| per token: what the answer key changes
Tokens are split into 'changed' (the patch's pixels differ between child and parent in tubelet t) and
'unchanged' (identical pixels): a change at unchanged tokens is carried by context, not by the patch.

Saves per scene out/ladder_v1/probe_<model>/<scene>.npz:
    <edge>/past_layers_{changed,unchanged}   (L+1, Tt)    per-layer means
    <edge>/{past,pred,teacher}               (Tt, G, G)   final-layer / output maps
    <edge>/changed                           (Tt, G, G)   bool
    err/<rung>                               (Tt, G, G)
    .venv/bin/python scripts/probe/ladder_probe.py out/ladder_v1 --model vjepa2_vit_large --res 256
    .venv/bin/python scripts/probe/ladder_probe.py out/ladder_v1 --model vjepa2_1_vit_large_384 --res 384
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
RUNGS = ("bg", "wall", "fall", "ball", "wball", "wball_fall", "roll", "behind", "stop1", "gone1", "exit1")
EDGES = (("bg", "wall"), ("wall", "fall"), ("bg", "ball"), ("wall", "wball"), ("ball", "wball"),
         ("wball", "wball_fall"), ("fall", "wball_fall"), ("ball", "roll"), ("wball", "behind"), ("roll", "behind"),
         ("behind", "stop1"), ("stop1", "gone1"), ("fall", "gone1"), ("fall", "exit1"), ("gone1", "exit1"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--tag", default="", help="suffix for the output dir (probe_<model><tag>)")
    ap.add_argument("--past_only", action="store_true",
                    help="encoder past-only maps only: no targets, predictor or error (e.g. 2.1 at 256 px)")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    is21 = "2_1" in a.model
    dst = root / f"probe_{a.model}{a.tag}"
    dst.mkdir(exist_ok=True)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    from src.hub import backbones
    enc, pred = getattr(backbones, a.model)(pretrained=True)
    enc, pred = enc.cuda().eval(), pred.cuda().eval()
    D, L, G = enc.embed_dim, len(enc.blocks), a.res // 16
    P = G * G
    cap = {"t": 0, "out": []}

    def hook(m, i, o):
        x = o[0] if isinstance(o, tuple) else o
        t = cap["t"]
        cap["out"].append(F.layer_norm(x[0, t * P:(t + 1) * P].float(), (x.shape[-1],)).half())
    enc.patch_embed.register_forward_hook(hook)
    for b in enc.blocks:
        b.register_forward_hook(hook)
    t0 = time.time()
    for n, d in enumerate(scenes):
        if (dst / f"{d.name}.npz").exists():
            continue
        Tt = json.loads((d / "bg" / "meta.json").read_text())["n_frames"] // 2
        x = {r: load_video(d / r, a.res)[None].half() for r in RUNGS}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if a.past_only:
                tgt = {}
            elif is21:
                tgt = {r: torch.load(root / "teacher" / d.name / f"{r}.pt").cuda().float() for r in RUNGS}
            else:
                cap["t"] = -1  # hooks write nothing useful on full-clip passes
                tgt = {}
                for r in RUNGS:
                    cap["out"] = []
                    tgt[r] = F.layer_norm(enc(x[r].cuda().float()).float()[0], (D,))
        # pixel change masks per edge: (Tt, G, G)
        chg = {}
        for c, p_ in EDGES:
            dpx = (x[c][0].float() - x[p_][0].float()).abs().amax(0)
            chg[(c, p_)] = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-3)
        res = {f"{c}-{p_}/{k}": [] for c, p_ in EDGES for k in ("lc", "lu", "past", "pred")}
        err = {r: [] for r in RUNGS}
        zprev = {}
        for t in range(Tt):
            ctx = torch.arange((t + 1) * P, device="cuda")[None]
            feats, preds = {}, {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for r in RUNGS:
                    xr = x[r].cuda().float()
                    if t > 0 and not a.past_only:  # predictor for tubelet t from the context < t (the previous step's encoder pass)
                        cp = torch.arange(t * P, device="cuda")[None]
                        tg = torch.arange(t * P, (t + 1) * P, device="cuda")[None]
                        o = pred(zprev[r], [cp], [tg])
                        preds[r] = (o[0] if isinstance(o, tuple) else o)[0].float()
                        err[r].append((preds[r] - tgt[r][tg[0]]).abs().mean(-1).view(G, G).cpu())
                    else:
                        err[r].append(torch.full((G, G), float("nan")))
                    cap["t"], cap["out"] = t, []
                    zprev[r] = enc(xr, masks=[ctx])
                    feats[r] = torch.stack(cap["out"])  # (L+1, P, D)
            for c, p_ in EDGES:
                dd = (feats[c].float() - feats[p_].float()).abs().mean(-1)  # (L+1, P)
                m = chg[(c, p_)][t].flatten().cuda()
                k = f"{c}-{p_}"
                res[k + "/lc"].append(dd[:, m].mean(1).cpu() if m.any() else torch.full((L + 1,), float("nan")))
                res[k + "/lu"].append(dd[:, ~m].mean(1).cpu() if (~m).any() else torch.full((L + 1,), float("nan")))
                res[k + "/past"].append(dd[-1].view(G, G).cpu())
                res[k + "/pred"].append((preds[c] - preds[p_]).abs().mean(-1).view(G, G).cpu()
                                        if t > 0 and not a.past_only else torch.full((G, G), float("nan")))
            del feats, preds
        out = {}
        for c, p_ in EDGES:
            k = f"{c}-{p_}"
            out[k + "/past_layers_changed"] = torch.stack(res[k + "/lc"], 1).numpy()
            out[k + "/past_layers_unchanged"] = torch.stack(res[k + "/lu"], 1).numpy()
            out[k + "/past"] = torch.stack(res[k + "/past"]).numpy().astype(np.float16)
            out[k + "/pred"] = torch.stack(res[k + "/pred"]).numpy().astype(np.float16)
            out[k + "/changed"] = chg[(c, p_)].cpu().numpy()
            if is21 and not a.past_only:
                out[k + "/teacher"] = (tgt[c] - tgt[p_]).abs().mean(-1).view(Tt, G, G).cpu().numpy().astype(np.float16)
        for r in RUNGS:
            out[f"err/{r}"] = torch.stack(err[r]).numpy().astype(np.float16)
        np.savez_compressed(dst / f"{d.name}.npz", **out)
        del x, tgt, zprev
        torch.cuda.empty_cache()
        print(f"scene {n + 1}/{len(scenes)} {d.name} ({(time.time() - t0) / (n + 1):.0f}s/scene)", flush=True)
    # summary: final layer, mean over the clip, changed vs unchanged tokens
    print(f"\n{a.model}: per edge, final-layer past-only change (x1e3) at changed / unchanged-pixel tokens, mean over tubelets and scenes")
    for c, p_ in EDGES:
        k = f"{c}-{p_}"
        Z = [np.load(dst / f"{d.name}.npz") for d in scenes if (dst / f"{d.name}.npz").exists()]
        lc = np.nanmean([np.nanmean(z[k + "/past_layers_changed"][-1]) for z in Z]) * 1e3
        lu = np.nanmean([np.nanmean(z[k + "/past_layers_unchanged"][-1]) for z in Z]) * 1e3
        print(f"  {k:>18}: changed {lc:7.1f}   unchanged {lu:7.1f}")


if __name__ == "__main__":
    main()
