"""Section 6 figure: the predictor uses the encoder memory, and clip-level scoring loses it.

    .venv/bin/python scripts/figures/predictor_figs.py      # -> out/figures/predictor.{png,pdf}

a  share of the permanence interaction Delta (ball region, open loop, shared targets, past-only encoder) left when the
   memory is deleted (occluded-tubelet encoder outputs replaced by the no-ball clip's) or memory heads are zeroed;
   bars Delta, ticks the content effect (a ball visible at the reveal) as a check that the predictor still works.
   Source: out/reveal_v1/reveal_quad_intervene_<model>.json (scripts/probe/reveal_quad_intervene.py); appendix
   tab:consequence.
b  share of scenes with Delta > 0 as each control is removed on its own (rows of tab:surprise), and relative
   accuracy of IntPhys-2-style clip scores over possible-impossible pairs; occluded vs plain sight. Values are the
   ones in tab:surprise (scripts/probe/reveal_bridge.py outputs).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from circuit_figs import GRID, MODELS, REPO, TEXT, TEXT2, TEXTWIDTH, save

FILES = {"V-JEPA 2": "vjepa2_vit_large", "V-JEPA 2.1": "vjepa2_1_vit_large_384"}
GROUPS = (("patch_hidden", "memory\ndeleted"), ("top4", "top 4\nheads"), ("rand4", "rand.\n4"),
          ("top12", "top 12\nheads"), ("rand12", "rand.\n12"))
# tab:surprise: % of 30 scenes with Delta > 0 (controls removed one at a time), then clip relative accuracy
STEPS = ("all\ncontrols", "own\ntargets", "whole\nframe", "rolling\ncontext", "pairs", "matched\nset")
# last column: the same clip scores (clip maximum) summed over the four clips of a scene, tab:quadclip; plain sight
# not computed for the matched set (nan)
BRIDGE = {"V-JEPA 2": {"occluded": [100, 100, 100, 100, 51.7, 100], "plain": [100, 100, 100, 100, 100.0, np.nan]},
          "V-JEPA 2.1": {"occluded": [100, 100, 80, 100, 66.7, 96.7], "plain": [100, 100, 100, 100, 91.7, np.nan]}}


def retained(rows, cond, key):
    base = np.mean([r["open"]["none"][key] for r in rows])
    return 100 * np.mean([r["open"][cond][key] for r in rows]) / base


def main():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.35), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax, w = axs[0], 0.38
    x = np.arange(len(GROUPS))
    for i, (name, _, col) in enumerate(MODELS):
        rows = json.loads((REPO / "out/reveal_v1" / f"reveal_quad_intervene_{FILES[name]}.json").read_text())
        for xi, (cond, _) in zip(x + (i - .5) * w, GROUPS):
            if cond.startswith("rand"):
                vs = [retained(rows, f"{cond}_{j}", "quad_ball") for j in range(3)]
                cs = [retained(rows, f"{cond}_{j}", "content_ball") for j in range(3)]
                v, c = np.mean(vs), np.mean(cs)
                ax.bar(xi, v, w, color="white", ec=col, lw=1.2, hatch="////")
                ax.vlines(xi, min(vs), max(vs), color=TEXT2, lw=1)
            else:
                v, c = retained(rows, cond, "quad_ball"), retained(rows, cond, "content_ball")
                ax.bar(xi, v, w, color=col)
            ax.scatter(xi, c, marker="_", s=90, color=TEXT, lw=1.5, zorder=3)
            ax.text(xi, v + 3, f"{v:.0f}", ha="center", fontsize=5.5, color=TEXT)
    ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks(x, [g[1] for g in GROUPS], fontsize=7)
    ax.set_ylim(0, 125)
    ax.set_ylabel(r"$\Delta$ left (% of intact)")
    ax.set_title("a  The predictor uses the memory", loc="left")

    ax = axs[1]
    xs = np.arange(len(STEPS)).astype(float)
    xs[-2:] += 0.4  # clip scores set apart: they remove all controls at once
    for i, (name, _, col) in enumerate(MODELS):
        o_occ, o_pl = -0.27 + 0.36 * i, -0.09 + 0.36 * i  # per step: V2 occluded, V2 plain, V2.1 occluded, V2.1 plain
        ax.plot(xs + o_occ, BRIDGE[name]["occluded"], "o", color=col, ms=4.5)
        ax.plot(xs + o_pl, BRIDGE[name]["plain"], "o", mfc="white", mec=col, ms=4.5, mew=1.2)
    ax.axhline(50, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.text(xs[-3] + 0.25, 51.5, "chance", fontsize=7, color=TEXT2, ha="right")
    ax.axvline((xs[-3] + xs[-2]) / 2, color=GRID, lw=1)
    ax.text(xs[-2:].mean(), 105, "clip score", ha="center", fontsize=7, color=TEXT2)
    ax.set_xticks(xs, STEPS, fontsize=7)
    ax.set_ylim(40, 110)
    ax.set_xlim(xs[0] - 0.4, xs[-1] + 0.4)
    ax.set_ylabel("scenes with $\\Delta>0$ /\npairs correct (%)")
    ax.set_title("b  Where the signal is lost", loc="left")
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODELS] + [
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=TEXT2, hatch="////"),
        Line2D([], [], marker="_", ls="", color=TEXT, ms=9, mew=1.5),
        Line2D([], [], marker="o", ls="", color=TEXT2, ms=4.5),
        Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT2, ms=4.5, mew=1.2)]
    l = [m[0] for m in MODELS] + ["random heads, same layers", "ball visible at reveal (a)",
                                  "occluded (b)", "plain sight (b)"]
    fig.tight_layout(w_pad=0.8, rect=(0, 0.14, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=4, handlelength=1.4, columnspacing=1.0)
    save(fig, "predictor")


if __name__ == "__main__":
    main()
