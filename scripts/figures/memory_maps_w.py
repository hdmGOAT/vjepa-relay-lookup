"""Per-token memory maps along the frozen memory directions (w: wall, g: far), both models. Figure-1 option.

    .venv/bin/python scripts/figures/memory_maps_w.py --n 20   # GPU pass -> out/figures/memory_maps_w.npz
    .venv/bin/python scripts/figures/memory_maps_w.py --plot   # -> out/figures/memory_maps_w.{png,pdf}

Same pairs, scene order (seed 0, --all_scenes) and hidden tubelets as circuit_sym.py; directions frozen from
gcd/circuit_sym_dirs_gcal.pt (calibrated on the last scenes of the order, disjoint from the first ones used here).
Past-only encoder (masks=[tubelets 0..t]), final layer, vanish - empty at the current tubelet's tokens, projected on
w and g per token, averaged over the 3 hidden tubelets. Per scene, each map is divided by its mean over the far
tokens (>= 2 patches from the ball's path), so 1 = the background level and the wall's excess reads directly.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "probe"), str(REPO / "scripts" / "kubric")]
OUT = REPO / "out" / "figures"
OUTNAME = "memory_maps_w.npz"
MODELS = {"V-JEPA 2": "vjepa2_vit_large_r256", "V-JEPA 2.1": "vjepa2_1_vit_large_384_r384"}


def compute(n):
    global OUTNAME
    from circuit_sym import scenes, tokens
    from extract import load_encoder
    from occlusion_dataset import OcclusionDataset
    res = {}
    for name, fdn in MODELS.items():
        fd = REPO / "out" / "features" / fdn
        cfg = json.loads((fd / "config.json").read_text())
        D = torch.load(fd / "gcd" / "circuit_sym_dirs_gcal.pt")
        g, w = D["g"].cuda().float(), D["w"].cuda().float()
        enc = load_encoder(cfg["model"]).cuda().eval()
        ds = OcclusionDataset(cfg["root"], res=cfg["res"])
        rows = ds.rows
        id2i = {r["id"]: i for i, r in enumerate(rows)}
        order = list(np.random.default_rng(0).permutation(len(rows)))
        mw, mg, mn, walls, paths, ids = [], [], [], [], [], []
        for sid, x, om, path, wall2, ts, lv, G in scenes(ds, rows, id2i, order, cfg, 3):
            acc_w, acc_g, acc_n = 0, 0, 0
            for t in ts:
                tk = tokens(t, G, om, path, wall2)
                ctx = torch.arange(tk["N"], device="cuda")[None]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    h = {v: enc(x[v], masks=[ctx])[0].float() for v in x}
                d = (h["vanish"] - h["empty"])[-G * G:]
                acc_w = acc_w + (d @ w).view(G, G).cpu().numpy() / len(ts)
                acc_g = acc_g + (d @ g).view(G, G).cpu().numpy() / len(ts)
                acc_n = acc_n + d.norm(dim=-1).view(G, G).cpu().numpy() / len(ts)
            mw.append(acc_w), mg.append(acc_g), mn.append(acc_n)
            walls.append(wall2.numpy()), paths.append(path.numpy()), ids.append(int(sid))
            print(f"{name}: scene {sid} ({len(ids)}/{n})", flush=True)
            if len(ids) >= n:
                break
        res[name] = dict(w=np.stack(mw), g=np.stack(mg), n=np.stack(mn), wall=np.stack(walls), path=np.stack(paths), ids=ids)
        del enc
        torch.cuda.empty_cache()
    np.savez(OUT / OUTNAME, **{f"{m}|{k}": v for m, d in res.items() for k, v in d.items()})
    print("->", OUT / OUTNAME)


def compute_ref(n):
    """Per scene: mean |vanish - empty| (and its projections on g and w) at the tokens the ball covers, over every tubelet where it is visible
    (past-only, final layer). Same scenes/order as compute(); the scale for 'share of the ball's own signal'."""
    from circuit_sym import scenes
    from extract import load_encoder
    from occlusion_dataset import OcclusionDataset
    res = {}
    for name, fdn in MODELS.items():
        fd = REPO / "out" / "features" / fdn
        cfg = json.loads((fd / "config.json").read_text())
        enc = load_encoder(cfg["model"]).cuda().eval()
        ds = OcclusionDataset(cfg["root"], res=cfg["res"])
        rows = ds.rows
        id2i = {r["id"]: i for i, r in enumerate(rows)}
        order = list(np.random.default_rng(0).permutation(len(rows)))
        D = torch.load(fd / "gcd" / "circuit_sym_dirs_gcal.pt")
        g, w = D["g"].cuda().float(), D["w"].cuda().float()
        refs, ids, rg, rw = [], [], [], []
        for sid, x, om, path, wall2, ts, lv, G in scenes(ds, rows, id2i, order, cfg, 3):
            vals, vg, vw = [], [], []
            for t in range(lv + 1):
                if not om[t].any():
                    continue
                ctx = torch.arange((t + 1) * G * G, device="cuda")[None]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    h = {v: enc(x[v], masks=[ctx])[0].float() for v in x}
                dd = (h["vanish"] - h["empty"])[-G * G:]
                m_ = om[t].numpy().reshape(-1)
                vals.append(dd.norm(dim=-1).cpu().numpy()[m_])
                vg.append((dd @ g).cpu().numpy()[m_]), vw.append((dd @ w).cpu().numpy()[m_])
            refs.append(float(np.concatenate(vals).mean())), ids.append(int(sid))
            rg.append(float(np.concatenate(vg).mean())), rw.append(float(np.concatenate(vw).mean()))
            print(f"{name}: ref scene {sid} ({len(ids)}/{n})", flush=True)
            if len(ids) >= n:
                break
        res[name] = dict(ref=np.array(refs), ref_g=np.array(rg), ref_w=np.array(rw), ids=np.array(ids))
        del enc
        torch.cuda.empty_cache()
    np.savez(OUT / OUTNAME, **{f"{m}|{k}": v for m, d in res.items() for k, v in d.items()})
    print("->", OUT / OUTNAME)


def summarise():
    z = np.load(OUT / "memory_maps_w.npz")
    out = {}
    rng = np.random.default_rng(0)
    for m in MODELS:
        far = ~z[f"{m}|path"]
        wall = z[f"{m}|wall"].astype(bool)
        out[m] = {}
        for k in ("w", "g"):
            M = z[f"{m}|{k}"]
            base = np.array([M[i][far[i] & ~wall[i]].mean() for i in range(len(M))])
            r = np.array([M[i][wall[i]].mean() for i in range(len(M))]) / base
            bs = np.percentile([rng.choice(r, len(r)).mean() for _ in range(2000)], [2.5, 97.5])
            out[m][k] = dict(wall_over_far=float(r.mean()), ci=[float(bs[0]), float(bs[1])],
                             share_gt1=float((r > 1).mean()), n=len(r))
    print(json.dumps(out, indent=1))
    return out


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(OUT / "memory_maps_w.npz")
    s = summarise()
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1, 0.06]))
    for j, m in enumerate(MODELS):
        far = ~z[f"{m}|path"]
        wall = z[f"{m}|wall"].astype(bool)
        M = z[f"{m}|w"]
        norm = np.stack([M[i] / M[i][far[i] & ~wall[i]].mean() for i in range(len(M))]).mean(0)
        ax = axs[j]
        im = ax.imshow(norm, cmap="magma", vmin=0, vmax=2)
        ax.contour(wall.mean(0) > 0.5, levels=[0.5], colors="#7fd3ff", linewidths=1.0)
        ax.set_xticks([]), ax.set_yticks([])
        r = s[m]["w"]
        ax.set_title(f"{m}\nwall {r['wall_over_far']:.2f}x background", fontsize=8)
    ax = axs[2]
    names = list(MODELS)
    vals = [s[m]["w"]["wall_over_far"] for m in names]
    err = np.array([[v - s[m]["w"]["ci"][0], s[m]["w"]["ci"][1] - v] for m, v in zip(names, vals)]).T
    ax.bar(range(2), vals, yerr=err, color=["#2b7de9", "#ef7d3c"], capsize=3)
    ax.axhline(1, color="#999999", ls="--", lw=0.8)
    ax.set_xticks(range(2)), ax.set_xticklabels(names, fontsize=7)
    ax.set_title("wall / background\n(along w)", fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.colorbar(im, cax=axs[3]).set_label("memory along w, x background", fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"memory_maps_w.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print("->", OUT / "memory_maps_w.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", default="memory_maps_w.npz")
    ap.add_argument("--models", default=None,
                    help="name=feature_dir pairs, comma-separated, replacing MODELS (e.g. 'V-JEPA 2.1 @256=vjepa2_1_vit_large_384_r256')")
    ap.add_argument("--ref", action="store_true", help="only the ball's visible-signal scale per scene")
    a = ap.parse_args()
    OUTNAME = a.out
    if a.models:
        MODELS = dict(kv.split("=", 1) for kv in a.models.split(","))
    if a.plot:
        plot()
    elif a.ref:
        compute_ref(a.n)
    else:
        compute(a.n)
