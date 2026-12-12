"""Section 3 figure: the memory is spread (V-JEPA 2) or local (2.1), and it is a direction, not a generic residue.

    .venv/bin/python scripts/figures/memory_figs.py      # -> out/figures/memory_null.{png,pdf}

a  spread: past-only change at tokens whose pixels did not change, / change at tokens whose pixels did, after the
   first pixel difference, final layer, ladder set (scripts/probe/ladder probe; vault Experiments/Ladder.md)
b  null control: far readout d.g at the hidden moments for edits of `empty` made only while the ball is visible,
   as % of the ball's (gcd/null_control.json, scripts/probe/null_control.py)
c  cos(mean far d, g) for the same edits
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from circuit_figs import GRID, MODELS, REPO, TEXT, TEXT2, TEXTWIDTH, save

# Experiments/Ladder.md, "Comparison: after the first pixel change" (10 scenes, mean over tubelets)
LADDER = [("add a ball", 0.65, 0.23), ("ball moves", 0.93, 0.33), ("ball goes\nbehind wall", 0.90, 0.30),
          ("hidden ball\nremoved", 0.62, 0.14)]
EDITS = [("vanish", "ball"), ("dim", "dim\nscene"), ("spot", "static\nspot"), ("spot_wall", "static spot\nat occluder")]


def main(null_only=False):
    if null_only:
        fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH * 0.8, 2.0))
        axs = [None, *axs]
    else:
        fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1]))
    w = 0.38
    ax = axs[0]
    if ax is None:
        pass
    else:
      _ladder(ax, w)
    _null(fig, axs, w, null_only)


def _ladder(ax, w):
    x = np.arange(len(LADDER))
    for i, (name, _, col) in enumerate(MODELS):
        v = [r[1 + i] for r in LADDER]
        ax.bar(x + (i - .5) * w, v, w, color=col, label=name)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - .5) * w, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(x, [r[0] for r in LADDER], fontsize=7.5)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("change away from the edit\n÷ change at the edit")
    ax.set_title("a  How far a change spreads", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)


def _null(fig, axs, w, null_only):
    rows = {name: json.loads((REPO / "out/features" / d / "gcd/null_control.json").read_text()) for name, d, _ in MODELS}
    x = np.arange(len(EDITS))
    for k, (key, title, ylab) in enumerate((("far", "b  Readout along g", "far readout, % of the ball's"),
                                            ("cos", "c  Direction", "cos(memory, g)"))):
        if null_only:
            title = title.replace("b  ", "a  ").replace("c  ", "b  ")
        ax = axs[1 + k]
        for i, (name, _, col) in enumerate(MODELS):
            R = rows[name]
            base = np.mean([r["far"] for r in R if r["kind"] == "vanish"])
            v = [np.mean([r[key] for r in R if r["kind"] == e]) * (100 / base if key == "far" else 1) for e, _ in EDITS]
            ax.bar(x + (i - .5) * w, v, w, color=col, label=name)
            for xi, vi in zip(x, v):
                ax.text(xi + (i - .5) * w, max(vi, 0) + (2 if key == "far" else 0.02),
                        f"{vi:.0f}" if key == "far" else f"{vi:.2f}", ha="center", fontsize=5, color=TEXT)
        ax.set_xticks(x, [e[1] for e in EDITS], fontsize=6.2)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 115 if key == "far" else 1.0)
        ax.set_title(title, loc="left")
        if k == 0 and null_only:
            ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    for ax in axs:
        if ax is None:
            continue
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    save(fig, "null_control" if null_only else "memory_null")



from paper_style import C_G  # noqa: E402
G_MODEL = ("V-JEPA 2.1 ViT-G", "vjepa2_1_vitG_384_r384", C_G)
KOS = (("cur_ball@all", "ball"), ("cur_wall@all", "occluder"), ("cur_far@all", "background"))


def mechanisms():
    """Section 4 figure: a routes (knockouts, far bars, wall ticks), b cumulative write over relative depth,
    c held-out head ablation (far readout). Recalibrated g (circuit_sym_gcal.json) for a and b; head_ablation_null20.json for c (bar = mean of 20 random sets, whisker = range)."""
    ms = list(MODELS) + [G_MODEL]
    J = {n: json.loads((REPO / "out/features" / d / "gcd/circuit_sym_gcal.json").read_text()) for n, d, _ in ms}
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1.1]))
    ax, w = axs[0], 0.27
    x = np.arange(len(KOS))
    for i, (n, _, col) in enumerate(ms):
        ko = J[n]["knockout"]
        pct = {k: [100 * np.mean([q[k] for q in ko[c]]) / np.mean([q[k] for q in ko["none"]]) for c, _ in KOS]
               for k in ("far_dir", "wall_dir")}
        xs = x + (i - 1) * w
        ax.bar(xs, pct["far_dir"], w, color=col, label=n)
        ax.scatter(xs, pct["wall_dir"], marker="_", s=90, color=TEXT, lw=1.5, zorder=3,
                   label="occluder readout" if i == 0 else None)
        for xi, vi in zip(xs, pct["far_dir"]):
            ax.text(xi, max(vi, 0) + 3, f"{vi:.0f}", ha="center", fontsize=5.5, color=TEXT)
    ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks(x, [k[1] for k in KOS], fontsize=6.2)
    ax.set_xlabel("past tokens blocked")
    ax.set_ylim(0, 120)
    ax.set_ylabel("memory left (% of intact)")
    ax.set_title("a  Routes", loc="left")

    ax = axs[1]
    for n, _, col in ms:
        r = np.asarray(J[n]["attr"]["far"]["res"])
        ax.plot((np.arange(len(r)) + 1) / len(r), r / r[-1], color=col, lw=2, ls="--" if "G" in n else "-", label=n)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("relative depth")
    ax.set_ylabel("memory written so far\n(fraction of final)")
    ax.set_title("b  Where it is written", loc="left")

    ax = axs[2]
    groups = (("top", 4), ("rand", 4), ("top", 12), ("rand", 12))
    x = np.arange(len(groups))
    for i, (n, d, col) in enumerate(MODELS):
        ko = json.loads((REPO / "out/features" / d / "gcd/head_ablation_null20.json").read_text())["knockout"]
        base = np.mean([q["far_dir"] for q in ko["none"]])
        pct = lambda c: 100 * np.mean([q["far_dir"] for q in ko[c]]) / base  # noqa: E731
        for xi, (kind, k) in zip(x + (i - .5) * 0.38, groups):
            if kind == "top":
                v = pct(f"top{k}_far")
                ax.bar(xi, v, 0.38, color=col)
            else:
                vs = [pct(f"rand{k}_far_{j}") for j in range(20)]
                v = np.mean(vs)
                ax.bar(xi, v, 0.38, color="white", ec=col, lw=1.2, hatch="////")
                ax.errorbar(xi, v, yerr=[[v - min(vs)], [max(vs) - v]], color=TEXT2, lw=0.6, capsize=1.5)
                print(n, f"rand{k}", round(min(vs)), round(v), round(max(vs)))
            ax.text(xi, (v if kind == "top" else max(vs)) + 3, f"{v:.0f}", ha="center", fontsize=5.5, color=TEXT)
    ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks(x, ["top\n4", "rand.\n4", "top\n12", "rand.\n12"], fontsize=7)
    ax.set_ylim(0, 125)
    ax.set_ylabel("memory left (% of intact)")
    ax.set_title("c  Heads zeroed", loc="left")
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec=TEXT2, hatch="////"))
    l.append("random heads, same layers")
    fig.tight_layout(w_pad=0.8, rect=(0, 0.13, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=3, columnspacing=1.2, handlelength=1.4)
    save(fig, "mechanisms")


if __name__ == "__main__":
    import sys
    {"mechanisms": mechanisms, "null": lambda: main(True)}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
