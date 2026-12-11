"""Route schematic for a revised Figure 1: relay (V-JEPA 2) vs lookup (V-JEPA 2.1), drawn from the data.

Each model: three strips of tokens across the occluder's rows (frames run downward: ball visible, hidden, hidden
and read). Strip shading in the hidden frames = measured memory, as a share of the ball's own signal, averaged over
the 40 Figure 1 scenes along the occluder's rows, binned so that three tokens span the occluder (same data as
Figure 1). The memory does not decay over the occlusion (within 14% / 5%), so both hidden strips use the same values.
Arrow widths = measured routes from the ball-past knockout: relay = share that remains when the read frame cannot
attend to the ball's past tokens (100% / 2%); direct = the share removed (0% / 98%).

    .venv/bin/python scripts/figures/fig_routes_schematic.py
"""
import json
import sys
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fig_wall_aligned import TEXTWIDTH, COL, OCC, OUT, REPO, TEXT2, per_scene  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("mem", ["#ffffff", "#c9c2e6", "#6a51a3", "#2a1450"])
EDGES = np.array([-3, -7 / 3, -5 / 3, -1, -1 / 3, 1 / 3, 1, 5 / 3, 7 / 3, 3])  # 9 tokens, 3 on the occluder
OCC_IDX = (3, 4, 5)
BALL_IDX = 2  # last token before the occluder on the entry side
RELAY = {"V-JEPA 2": 100, "V-JEPA 2.1": 2}  # % of far memory left when the ball's past tokens are blocked (Sec. 4)
H, GAP = 0.8, 1.7  # strip height, vertical distance between strips
def strips():
    z = np.load(OUT / "memory_maps_w40.npz")
    import fig_wall_aligned as FW
    FW.KEY = "g"
    rp = OUT / "memory_maps_ref40g.npz"  # ball's own signal along g (memory_maps_w.py --ref)
    R = np.load(rp) if rp.exists() else None  # else: d.g relative to background, / 1.5 (as Fig. 1a)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(REPO / "out/occlusion_v1/index.jsonl")}
    out = {}
    for m in COL:
        sc = per_scene(z, m, rows)
        ref = dict(zip(R[f"{m}|ids"].tolist(), R[f"{m}|ref_g"])) if R is not None else None
        M = z[f"{m}|g"]  # along g, as Fig. 1a (the norm also carries generic residue)
        A = []
        for i, (s, sid) in enumerate(zip(sc, z[f"{m}|ids"])):
            a, b = s["rows"]
            row = (M[i] / ref[int(sid)])[a:b].mean(0) if ref is not None else s["rel"][a:b].mean(0) / 1.5
            u = s["U"][0]
            A.append([row[(u >= lo) & (u < hi)].mean() if ((u >= lo) & (u < hi)).any() else np.nan
                      for lo, hi in zip(EDGES[:-1], EDGES[1:])])
        out[m] = np.nanmean(A, 0)
    return out


def arrow(ax, p, q, color, lw, rad=0.0, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=4 + 2.0 * lw, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=1, shrinkB=1))


def panel(ax, m, mem, labels=True):
    c = COL[m]
    n = len(mem)
    ys = [2 * GAP, GAP, 0]  # visible, hidden, hidden-read (top to bottom)
    for k, y in enumerate(ys):
        for i in range(n):
            face = "white" if k == 0 else CMAP(float(np.clip(mem[i], 0, 1)))
            ax.add_patch(Rectangle((i, y), 1, H, facecolor=face, edgecolor="#dddddd" if k == 0 else "white",
                                   lw=0.8, zorder=2))
        ax.add_patch(Rectangle((OCC_IDX[0], y), len(OCC_IDX), H, facecolor="none", edgecolor=OCC, lw=1.4, zorder=3))
    yb = ys[0] + H / 2
    ax.add_patch(Circle((BALL_IDX + 0.5, yb), 0.27, color="#333333", zorder=6))
    # relay: frame to frame through the scene's tokens; width = share that survives the knockout
    w_relay = 1.8 * RELAY[m] / 100
    for i in (0.5, 7.5, 8.5) if w_relay > 0.15 else ():
        for y0, y1 in ((ys[0] - 0.05, ys[1] + H + 0.05), (ys[1] - 0.05, ys[2] + H + 0.05)):
            arrow(ax, (i, y0), (i, y1), c, w_relay)
    # direct: from the ball's last-seen token to the read frame, skipping the frame in between
    w_dir = 1.8 * (100 - RELAY[m]) / 100
    p, q = (BALL_IDX + 0.15, yb - 0.1), (BALL_IDX + 1.5, ys[2] + H)
    if w_dir > 0.15:
        arrow(ax, p, q, c, w_dir, rad=0.45, z=7)
    else:
        arrow(ax, p, q, "#aaaaaa", 0.8, rad=0.45, ls=(0, (2, 1.5)), z=7)
    big = RELAY[m] > 50
    ax.text(n + 0.25, ys[1] + H + (GAP - H) / 2, f"{RELAY[m]}%", fontsize=7, color=c if big else "#aaaaaa",
            va="center", ha="left", fontweight="bold" if big else "normal")
    ax.text(BALL_IDX - 0.1, ys[1] + H + (GAP - H) / 2, f"{100 - RELAY[m]}%", fontsize=7, color="#aaaaaa" if big else c,
            va="center", ha="right", fontweight="normal" if big else "bold", zorder=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    if labels:  # time runs downward
        arrow(ax, (-0.9, 2 * GAP + H), (-0.9, 0), "#999999", 0.8)
        ax.text(-1.2, GAP + H / 2, "time", rotation=90, ha="right", va="center", fontsize=6.5, color=TEXT2)
    ax.set_xlim(-2.0 if labels else -0.5, n + 1.6), ax.set_ylim(-0.1, 2 * GAP + H + 0.1)
    ax.set_aspect("equal"), ax.axis("off")
    ax.set_title(f"{'Relay' if big else 'Lookup'}: {m}", fontsize=8.5, fontweight="bold", color=c, pad=2)


def main():
    mem = strips()
    n = len(EDGES) - 1
    for m, v in mem.items():
        print(m, np.round(v, 2))
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH * 0.8, 1.0), gridspec_kw=dict(width_ratios=[n + 3.6, n + 2.1]))
    
    for ax, m in zip(axs, COL):
        panel(ax, m, mem[m], labels=ax is axs[0])
    fig.subplots_adjust(wspace=0.08, bottom=0.05)
    # no colourbar: the strips use Figure 1a's scale
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_routes_schematic.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print(OUT / "fig_routes_schematic.png")


if __name__ == "__main__":
    main()
