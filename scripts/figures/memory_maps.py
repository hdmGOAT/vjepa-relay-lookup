"""Where the memory sits in the frame: per-token maps (one scene) and a distance profile (10 scenes), both models.

    .venv/bin/python scripts/figures/memory_maps.py      # -> out/figures/memory_maps.{png,pdf} + memory_maps.json

Data: the ladder probe's saved maps (out/ladder_v1/probe_<model>/<scene>.npz; scripts/probe ladder probe, vault
Experiments/Ladder.md). Edge fall-gone1: a ball rolls behind a wall and is gone (gone1) vs the same scene without a
ball (fall), so it is a vanish-vs-empty pair; the wall later falls in both and reveals nothing. Past-only encoder,
final layer, |change| per token.
  visible tubelets: the two clips differ in pixels (the ball is in view);
  hidden tubelets : no pixel differs, before the wall starts to fall (from the wall-fall edge's changed mask), so
                    any change there is memory carried from the visible frames.
Normalisation: each scene's maps are divided by its mean change at changed tokens over the visible tubelets, so the
value is "change here / change where the ball itself was" (the ladder ratio, per token). Distance: from each token's
centre to the nearest token that changed in the last visible tubelet (the ball's last visible position), in pixels
of the 256 px render (token = 16 px for V-JEPA 2, 256/24 = 10.7 px for V-JEPA 2.1, which sees the render at 384 px).
"""
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.ndimage import distance_transform_edt

from circuit_figs import GRID, MODELS, OUT, REPO, TEXT, TEXT2, TEXTWIDTH, save

LAD = REPO / "out" / "ladder_v1"
PROBE = {"V-JEPA 2": "probe_vjepa2_vit_large", "V-JEPA 2.1": "probe_vjepa2_1_vit_large_384"}
EXAMPLE = "0001_D6"
BINS = np.arange(0, 193, 16)
VMAX = 1.0


def wall_tokens(s, G):
    """Tokens at least half covered by the wall, from the rendered frames (wall minus background, frame 0)."""
    a, b = (np.asarray(Image.open(LAD / "scenes" / s / v / "rgba_00000.png").convert("RGB")).astype(int)
            for v in ("wall", "bg"))
    m = (np.abs(a - b).sum(-1) > 30).astype(float)
    e = np.linspace(0, 256, G + 1).round().astype(int)
    return np.array([[m[e[i]:e[i + 1], e[j]:e[j + 1]].mean() > 0.5 for j in range(G)] for i in range(G)])


def scene(model, s):
    z = np.load(LAD / PROBE[model] / f"{s}.npz")
    past = z["fall-gone1/past"].astype(float)          # (T, G, G)
    ch = z["fall-gone1/changed"]
    G = past.shape[-1]
    vis = np.where(ch.reshape(len(ch), -1).any(1))[0]
    fall = np.where(z["wall-fall/changed"].reshape(len(ch), -1).any(1))[0]
    hid = np.arange(vis.max() + 1, fall.min())          # no pixel differs, wall still up
    norm = past[vis][ch[vis]].mean()
    last = ch[vis.max()]
    px = 256 / G
    dist = distance_transform_edt(~last) * px           # token units -> render pixels
    wall = wall_tokens(s, G)
    return dict(maps=past[hid] / norm, hid=hid, dist=dist, last=last, wall=wall, G=G, vis=vis)


def main():
    scenes = sorted(p.stem for p in (LAD / PROBE["V-JEPA 2"]).glob("*.npz"))
    fig = plt.figure(figsize=(TEXTWIDTH, 2.6))
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1.55], wspace=0.08, hspace=0.18)
    out = {}
    for r, (name, _, col) in enumerate(MODELS):
        S = scene(name, EXAMPLE)
        k = [S["hid"][0], S["hid"][len(S["hid"]) // 2], S["hid"][-1]]
        # frame: last visible tubelet of the vanish clip (second frame of the tubelet)
        f = 2 * S["vis"].max() - 3  # two tubelets before the last visible one: ball fully in view
        img = np.asarray(Image.open(LAD / "scenes" / EXAMPLE / "gone1" / f"rgba_{f:05d}.png").convert("RGB"))
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(img, extent=(0, 256, 256, 0))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(name, color=col, fontsize=8, fontweight="bold")
        if r == 0:
            ax.set_title("ball in view", loc="left", fontsize=7)
        for j, t in enumerate(k):
            ax = fig.add_subplot(gs[r, 1 + j])
            im = ax.imshow(S["maps"][list(S["hid"]).index(t)], cmap="magma", vmin=0, vmax=VMAX,
                           extent=(0, 256, 256, 0), interpolation="nearest")
            g = (np.arange(S["G"]) + 0.5) * 256 / S["G"]
            ax.contour(g, g, S["wall"].astype(float), [0.5], colors="#7fd3ff", linewidths=1.0)
            yy, xx = np.nonzero(S["last"])
            ax.plot(g[xx].mean(), g[yy].mean(), "o", mfc="none", mec="white", ms=4.5, mew=1.0)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"hidden +{t - S['vis'].max()}", loc="left", fontsize=7)
        # profile over all scenes
        prof, wallv, farv = [], [], []
        for s in scenes:
            T = scene(name, s)
            d = np.broadcast_to(T["dist"], T["maps"].shape)
            idx = np.digitize(d, BINS) - 1
            prof.append([T["maps"][idx == b].mean() if (idx == b).any() else np.nan for b in range(len(BINS) - 1)])
            wallv.append(T["maps"][:, T["wall"]].mean())
            farv.append(T["maps"][(d > 64) & ~np.broadcast_to(T["wall"], d.shape)].mean())
        P = np.array(prof)
        out[name] = dict(bins=BINS.tolist(), profile_mean=np.nanmean(P, 0).tolist(),
                         profile_se=(np.nanstd(P, 0) / np.sqrt(np.sum(~np.isnan(P), 0))).tolist(),
                         wall_mean=float(np.mean(wallv)), far_gt64px_mean=float(np.mean(farv)),
                         far_gt64px_scene_range=[float(min(farv)), float(max(farv))], n_scenes=len(scenes))
    ax = fig.add_subplot(gs[:, 4])
    c = (BINS[:-1] + BINS[1:]) / 2
    for name, _, col in MODELS:
        o = out[name]
        m, se = np.array(o["profile_mean"]), np.array(o["profile_se"])
        ax.plot(c, m, color=col, lw=1.5, label=name)
        ax.fill_between(c, m - se, m + se, color=col, alpha=0.2, lw=0)
        ax.plot([c[-1] + 14], [o["wall_mean"]], "s", color=col, ms=4)
    ax.text(c[-1] + 14, 0.03, "occl.", ha="center", fontsize=6, color=TEXT2)
    ax.set_xlabel("distance from last-seen position (px)", fontsize=7)
    ax.set_ylabel("memory ÷ visible change", fontsize=7)
    ax.set_ylim(0, None)
    ax.yaxis.set_label_position("right"), ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True), ax.spines["left"].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    ax.set_title("10 scenes", loc="left", fontsize=7)
    cax = fig.add_axes([0.13, 0.03, 0.42, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("past-only memory ÷ change at the ball while visible (final layer)", color=TEXT2, fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    save(fig, "memory_maps")
    (OUT / "memory_maps.json").write_text(json.dumps(out, indent=1))
    for n, o in out.items():
        print(n, "far(>64px) %.2f [%.2f-%.2f]" % (o["far_gt64px_mean"], *o["far_gt64px_scene_range"]),
              "wall %.2f" % o["wall_mean"], "profile", np.round(o["profile_mean"], 2).tolist())


if __name__ == "__main__":
    main()
