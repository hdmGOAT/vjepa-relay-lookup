"""Where the memory sits, all scenes aligned to their wall. Both models, 40 scenes each (same scenes).

    .venv/bin/python scripts/figures/fig_wall_aligned.py   # -> out/figures/fig_wall_aligned.{png,pdf}

Data: out/figures/memory_maps_w40.npz (memory_maps_w.py --n 40): past-only encoder, final layer, vanish - empty at
the hidden tubelets' tokens, mean over 3 hidden tubelets. Readout: |d| per token (memory size; no direction).
Per scene each token is divided by the mean over background tokens (not wall, >= 2 patches from the ball's path).
Wall-aligned coordinates: u = (x - wall centre) / wall half-width, signed so the ball enters at u = -1; v likewise
in y. a: mean over scenes in (u, v) bins. b: mean over the rows the wall covers, by u, 95% bootstrap band over
scenes. c: wall mean / background mean per scene.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "out" / "figures"
from paper_style import C_V2, C_V21, OCC, TEXT, TEXT2, TEXTWIDTH, apply as _apply_style  # noqa: E402,F401
COL = {"V-JEPA 2": C_V2, "V-JEPA 2.1": C_V21}
_apply_style()
KEY = "n"
UB = np.arange(-3, 3.001, 0.25)
VB = np.arange(-4, 4.001, 0.5)


def per_scene(z, name, rows):
    W = z[f"{name}|wall"].astype(bool)
    P = z[f"{name}|path"]
    M_ = z[f"{name}|{KEY}"]
    G = W.shape[1]
    out = []
    for i, sid in enumerate(z[f"{name}|ids"]):
        d = int(rows[int(sid)]["direction"])
        r_, c_ = np.nonzero(W[i])
        xc, hw = (c_.min() + c_.max() + 1) / 2, (c_.max() - c_.min() + 1) / 2
        yc, hh = (r_.min() + r_.max() + 1) / 2, (r_.max() - r_.min() + 1) / 2
        rel = M_[i] / M_[i][~W[i] & ~P[i]].mean()
        u = (np.arange(G) + 0.5 - xc) / hw * d
        v = (np.arange(G) + 0.5 - yc) / hh
        U, V = np.meshgrid(u, v)
        out.append(dict(rel=rel, U=U, V=V, wall=W[i], rows=(r_.min(), r_.max() + 1),
                        ratio=rel[W[i]].mean() / rel[~W[i] & ~P[i]].mean()))
    return out


def binned2d(sc):
    S = np.zeros((len(VB) - 1, len(UB) - 1))
    N = np.zeros_like(S)
    for s in sc:
        iu = np.digitize(s["U"], UB) - 1
        iv = np.digitize(s["V"], VB) - 1
        ok = (iu >= 0) & (iu < S.shape[1]) & (iv >= 0) & (iv < S.shape[0])
        np.add.at(S, (iv[ok], iu[ok]), s["rel"][ok])
        np.add.at(N, (iv[ok], iu[ok]), 1)
    return np.where(N > 0, S / np.maximum(N, 1), np.nan)


def profile(sc, rng):
    A = []
    for s in sc:
        a, b = s["rows"]
        row, u = s["rel"][a:b].mean(0), s["U"][0]
        A.append([row[(u >= lo) & (u < hi)].mean() if ((u >= lo) & (u < hi)).any() else np.nan
                  for lo, hi in zip(UB[:-1], UB[1:])])
    A = np.array(A)
    mu = np.nanmean(A, 0)
    bs = np.array([np.nanmean(A[rng.integers(0, len(A), len(A))], 0) for _ in range(1000)])
    return mu, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def main():
    z = np.load(OUT / "memory_maps_w40.npz")
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(REPO / "out/occlusion_v1/index.jsonl")}
    rng = np.random.default_rng(0)
    sc = {m: per_scene(z, m, rows) for m in COL}
    fig = plt.figure(figsize=(7.4, 3.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.6, 0.75], hspace=0.55, wspace=0.35)
    vmin, vmax = 0.6, 1.4
    for r, m in enumerate(COL):
        ax = fig.add_subplot(gs[r, 0])
        im = ax.imshow(binned2d(sc[m]), cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="upper",
                       extent=[UB[0], UB[-1], VB[-1], VB[0]], aspect="auto")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_ylabel(m, fontsize=9, fontweight="bold", color=COL[m])
        if r == 0:
            ax.set_title("a  average of 40 scenes,\n    aligned to the wall", fontsize=8, loc="left", color=TEXT)
    cax = fig.add_axes([0.075, 0.035, 0.2, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.6, 1.0, 1.4])
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("memory ÷ background", fontsize=7, color=TEXT2)

    ax = fig.add_subplot(gs[:, 1])
    uc = (UB[:-1] + UB[1:]) / 2
    ax.axvspan(-1, 1, color="#e9e9e9", zorder=0)
    ax.text(0, 1.62, "wall", ha="center", fontsize=7.5, color=TEXT2)
    ax.axhline(1, color="#999999", ls="--", lw=0.8)
    for m in COL:
        mu, lo, hi = profile(sc[m], rng)
        ax.fill_between(uc, lo, hi, color=COL[m], alpha=0.25, lw=0)
        ax.plot(uc, mu, color=COL[m], lw=1.8, label=m)
    ax.set_xlim(-3, 3), ax.set_ylim(0.5, 1.7)
    ax.set_xticks([-3, -1, 0, 1, 3])
    ax.set_xticklabels(["", "entry\nedge", "middle", "exit\nedge", ""], fontsize=7)
    ax.set_ylabel("memory ÷ background", fontsize=7.5, color=TEXT2)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("b  across the wall (rows the wall covers)", fontsize=8, loc="left", color=TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = fig.add_subplot(gs[:, 2])
    for i, m in enumerate(COL):
        rt = np.array([s["ratio"] for s in sc[m]])
        x = i + (rng.random(len(rt)) - 0.5) * 0.35
        ax.scatter(x, rt, s=9, color=COL[m], alpha=0.75, lw=0)
        ax.plot([i - 0.25, i + 0.25], [rt.mean()] * 2, color=TEXT, lw=1.5)
        ax.text(i, 1.62, f"{(rt > 1).sum()}/{len(rt)}\nabove", ha="center", fontsize=7, color=TEXT)
    ax.axhline(1, color="#999999", ls="--", lw=0.8)
    ax.set_xticks([0, 1]), ax.set_xticklabels(["V-JEPA 2", "2.1"], fontsize=7.5)
    ax.set_xlim(-0.6, 1.6), ax.set_ylim(0.5, 1.75)
    ax.set_ylabel("wall ÷ background, per scene", fontsize=7.5, color=TEXT2)
    ax.set_title("c  each scene", fontsize=8, loc="left", color=TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_wall_aligned.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print({m: round(float(np.mean([s["ratio"] for s in sc[m]])), 3) for m in COL}, "->", OUT / "fig_wall_aligned.png")


if __name__ == "__main__":
    main()
