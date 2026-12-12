"""Figure 1: where and how much each encoder remembers the hidden ball. 40 scenes, same scenes for both models.

    .venv/bin/python scripts/figures/fig1_memory.py   # -> out/figures/fig1_memory.{png,pdf}

a: wall-aligned average map of d.g (ball-specific direction), each scene relative to its own background tokens
   (scale 0 to VMAX). The norm |d| is not used: edits without a ball leave a large |d| too (null control, app:null).
   The ball's own signal along g (memory_maps_ref40g.npz) is not used as a scale: the visible ball projects weakly
   onto g, so ratios exceed 1 and depend on resolution (1.6 at 384 px, 2.8 at 256 px for V-JEPA 2.1).
b: across the wall, memory along w (solid) and g (dashed) / own background, 95% bootstrap band over scenes.
All past-only encoder, final layer; see fig_wall_aligned.py for definitions.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fig_wall_aligned as FW  # noqa: E402
from fig_wall_aligned import TEXTWIDTH, COL, OCC, OUT, REPO, TEXT, TEXT2, UB, VB, binned2d, per_scene, profile  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("mem", ["#ffffff", "#c9c2e6", "#6a51a3", "#2a1450"])
CMAP.set_bad("#eeeeee")


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


VMAX = 1.5


def main():
    z = np.load(OUT / "memory_maps_w40.npz")
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(REPO / "out/occlusion_v1/index.jsonl")}
    lv = json.loads((OUT / "memory_maps.json").read_text())
    rng = np.random.default_rng(0)
    FW.KEY = "g"  # ball-specific direction (the norm |d| also carries generic residue; app:null)
    sc = {m: per_scene(z, m, rows) for m in COL}
    FW.KEY = "w"
    sc_w = {m: per_scene(z, m, rows) for m in COL}

    lay = sys.argv[1] if len(sys.argv) > 1 else "row"
    if lay == "row":  # maps then profile, one row
        fig = plt.figure(figsize=(TEXTWIDTH, 2.3))
        gs = fig.add_gridspec(1, 2, width_ratios=[2, 1.15], wspace=0.2)
        left = gs[0].subgridspec(1, 2, wspace=0.08)
        slots = [left[0], left[1], gs[1]]
    else:  # "two": maps on top, profile below
        fig = plt.figure(figsize=(5.4, 5.6))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.6)
        top = gs[0].subgridspec(1, 2, wspace=0.08)
        slots = [top[0], top[1], gs[1]]
    for j, m in enumerate(COL):
        ax = fig.add_subplot(slots[j])
        A = binned2d(sc[m]) / VMAX  # d.g relative to each scene's background
        u0 = UB[1] if np.isnan(A[:, 0]).all() else UB[0]
        A = A[:, 1:] if u0 == UB[1] else A
        im = ax.imshow(A, cmap=CMAP, vmin=0, vmax=1, aspect="auto", extent=[u0, UB[-1], VB[-1], VB[0]])
        k = 0.3  # wall corners as short L marks
        for cx, cy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            ax.plot([cx, cx - k * cx], [cy, cy], [cx, cx], [cy, cy - k * cy], color=OCC, lw=1.3,
                    solid_capstyle="butt")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_box_aspect(1)
        ax.set_title(m, fontsize=9, fontweight="bold", color=COL[m])
        if j == 0:
            ax.annotate("a", (0, 1), xycoords="axes fraction", xytext=(-14, 16), textcoords="offset points", fontsize=9, fontweight="bold")
    fig.canvas.draw()
    p0, p1 = fig.axes[0].get_position(), fig.axes[1].get_position()
    cax = fig.add_axes([p0.x0, p0.y0 - (0.045 if lay == "two" else 0.08), p1.x1 - p0.x0, 0.022 if lay == "two" else 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 1 / VMAX, 1])
    cb.ax.set_xticklabels(["0", "1 (background)", f"{VMAX:g}"], fontsize=7)
    cb.set_label("memory along $g$ ÷ background", fontsize=7, color=TEXT2)
    cb.outline.set_visible(False)

    ax = fig.add_subplot(slots[2])
    uc = (UB[:-1] + UB[1:]) / 2
    ax.axvspan(-1, 1, color="#ececec", zorder=0)
    ax.text(0, 1.55, "occluder", ha="center", fontsize=7, color=TEXT2)
    ax.axhline(1, color="#999999", ls="--", lw=0.8)
    for m in COL:
        for S_, ls in ((sc_w, "-"), (sc, (0, (2, 1.5)))):
            mu, lo, hi = profile(S_[m], rng)
            ax.fill_between(uc, lo, hi, color=COL[m], alpha=0.2, lw=0)
            ax.plot(uc, mu, color=COL[m], lw=1.4, ls=ls)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=TEXT2, lw=1.2), Line2D([], [], color=TEXT2, lw=1.2, ls=(0, (2, 1.5)))],
              ["along $w$", "along $g$"], frameon=False, fontsize=6, loc="lower left", handlelength=2)
    ax.set_xlim(-3, 3), ax.set_ylim(0.3, 1.65)
    ax.set_xticks([-1, 1]), ax.set_xticklabels(["edge", "edge"], fontsize=6.5)
    ax.tick_params(labelsize=6.5)
    ax.set_ylabel("memory ÷ background", fontsize=7, color=TEXT2, labelpad=2)
    ax.annotate("b", (0, 1), xycoords="axes fraction", xytext=(-30, 4), textcoords="offset points", fontsize=9, fontweight="bold")
    tidy(ax)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_memory{'' if lay == 'row' else '_' + lay}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print("->", OUT / "fig1_memory.png")


if __name__ == "__main__":
    main()
