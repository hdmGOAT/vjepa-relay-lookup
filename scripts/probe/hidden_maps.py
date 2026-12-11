"""Where do the activations differ while the pixels are identical (ball fully hidden)?

Uses the full-frame difference norms cached by extract.py (dnorm: ||h_a - h_b|| per token, every layer).
  1. example maps for one long-hiding scene: reappear-empty and vanish-empty in hidden tubelets,
     with the hidden ball's (true) position marked and the empty frame underneath
  2. aggregate over scenes, hidden tubelets only, each scene normalised by its mean over the frame:
       - ball-locked profile: difference vs column offset from the hidden ball, in the ball's row band
       - occluder-locked profile: the same vs column offset from the image centre (the wall's centre)
     the hidden ball moves behind the wall, so ball-locked structure and wall-locked structure separate.

    .venv/bin/python scripts/probe/hidden_maps.py out/features/vjepa2_1_vit_large_384_r384
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--layers", default="4,12,24")
    ap.add_argument("--min_hidden", type=int, default=3, help="scenes with at least this many hidden tubelets")
    ap.add_argument("--scene", type=int, default=None, help="example scene id (default: first D=24)")
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    out = fd / "gcd"
    layers = [int(x) for x in a.layers.split(",")]
    files = sorted(p for p in fd.glob("[0-9]*.pt"))
    W = 12
    prof = {(k, l, al): [] for k in ("reappear-empty", "vanish-empty") for l in layers for al in ("ball", "wall")}
    row_prof = {(k, l): [] for k in ("reappear-empty", "vanish-empty") for l in layers}
    example = None
    for f in files:
        r = torch.load(f, weights_only=False)
        lab, m = r["labels"], r["meta"]
        hid = torch.nonzero(lab["hidden"])[:, 0].tolist()
        if len(hid) < a.min_hidden:
            continue
        G = lab["obj_mask"].shape[1]
        if example is None and (m["id"] == a.scene if a.scene is not None else m["duration"] == 24):
            example = (r, hid)
        for k in prof_keys():
            dn = r["dnorm"][k].float()
            for l in layers:
                for t in hid:
                    M = dn[l, t] / dn[l, t].mean()
                    br, bc = int(lab["obj_patch"][t, 0]), int(lab["obj_patch"][t, 1])
                    band = M[max(br - 1, 0): br + 2].mean(0)  # (G,) ball's row band
                    for al, c0 in (("ball", bc), ("wall", G // 2)):
                        v = np.full(2 * W + 1, np.nan)
                        for c in range(G):
                            if abs(c - c0) <= W:
                                v[c - c0 + W] = float(band[c])
                        prof[(k, l, al)].append(v)
                    rv = np.full(2 * W + 1, np.nan)  # row profile at the ball's column (+-1)
                    col = M[:, max(bc - 1, 0): bc + 2].mean(1)
                    for rr_ in range(G):
                        if abs(rr_ - br) <= W:
                            rv[rr_ - br + W] = float(col[rr_])
                    row_prof[(k, l)].append(rv)
    n = len(prof[("reappear-empty", layers[0], "ball")])
    print(f"{n} hidden tubelets")

    # ---- figure 1: example maps
    r, hid = example
    m, lab = r["meta"], r["labels"]
    G = lab["obj_mask"].shape[1]
    ts = [hid[0] - 2, hid[0], hid[len(hid) // 2], hid[-1]]
    fr = lambda t: np.asarray(Image.open(pathlib.Path(m["dir"]) / "empty" / f"rgba_{2 * t + 1:05d}.png").convert("L"))
    fig, ax = plt.subplots(2 * len(layers), len(ts), figsize=(3 * len(ts), 3 * 2 * len(layers)))
    for i, l in enumerate(layers):
        for j, k in enumerate(prof_keys()):
            dn = r["dnorm"][k].float()[l]
            vmax = float(dn[hid].max())
            for c, t in enumerate(ts):
                A = ax[2 * i + j, c]
                A.imshow(fr(t), cmap="gray", extent=(0, G, G, 0), alpha=0.5)
                A.imshow(dn[t].numpy(), cmap="magma", extent=(0, G, G, 0), alpha=0.75, vmin=0, vmax=vmax)
                br, bc = lab["obj_patch"][t].tolist()
                A.add_patch(plt.Circle((bc + 0.5, br + 0.5), 0.9, fill=False, ec="cyan", lw=1.5,
                                       ls="--" if t in hid else "-"))
                A.set_xticks([]); A.set_yticks([])
                A.set_title(f"L{l} {k.split('-')[0]}-empty  t{t}{' (hidden)' if t in hid else ' (visible)'}", fontsize=8)
    fig.suptitle(f"scene {m['id']} D={m['duration']}: ||h - h_empty|| per token (cyan = ball's true position; "
                 f"dashed = hidden, pixels identical). colour scale per row = max over hidden tubelets", fontsize=9)
    fig.tight_layout()
    p1 = out / f"hidden_maps_scene{m['id']}.png"
    fig.savefig(p1, dpi=110)

    # ---- figure 2: aggregate profiles
    fig, ax = plt.subplots(2, len(layers), figsize=(4.5 * len(layers), 7), sharey="row")
    xs = np.arange(-W, W + 1)
    print(f"\nnormalised difference (1 = frame mean), hidden tubelets; at the hidden ball vs. 6+ patches away")
    for i, l in enumerate(layers):
        for k, col in zip(prof_keys(), ("C0", "C3")):
            for al, ls in (("ball", "-"), ("wall", ":")):
                P = np.nanmean(np.stack(prof[(k, l, al)]), 0)
                ax[0, i].plot(xs, P, ls, color=col, label=f"{k.split('-')[0]}, aligned to {al}")
                if al == "ball":
                    far = np.nanmean(np.concatenate([P[:W - 5], P[W + 6:]]))
                    print(f"  L{l:2d} {k:15s} at ball {P[W]:.2f} (+-1: {np.nanmean(P[W - 1:W + 2]):.2f})  far {far:.2f}")
            R = np.nanmean(np.stack(row_prof[(k, l)]), 0)
            ax[1, i].plot(xs, R, color=col, label=k.split("-")[0])
        ax[0, i].axvline(0, color="k", lw=0.5)
        ax[1, i].axvline(0, color="k", lw=0.5)
        ax[0, i].set_title(f"layer {l}: along the ball's row band")
        ax[0, i].set_xlabel("column offset (patches)")
        ax[1, i].set_title(f"layer {l}: along the ball's column")
        ax[1, i].set_xlabel("row offset from the hidden ball (patches)")
    ax[0, 0].set_ylabel("||h - h_empty|| / frame mean")
    ax[1, 0].set_ylabel("||h - h_empty|| / frame mean")
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=7)
    fig.suptitle(f"hidden tubelets only (pixels identical across variants), {n} tubelets", fontsize=10)
    fig.tight_layout()
    p2 = out / "hidden_profiles.png"
    fig.savefig(p2, dpi=110)
    print(f"-> {p1}\n-> {p2}")


def prof_keys():
    return ("reappear-empty", "vanish-empty")


if __name__ == "__main__":
    main()
