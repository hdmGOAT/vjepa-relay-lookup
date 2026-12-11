"""Circuit figures for both models from circuit_sym.json (scripts/probe/circuit_sym.py).

    .venv/bin/python scripts/figures/circuit_figs.py          # -> out/figures/circuit_{layers,heads,routes}.{png,pdf}

1. layers  cumulative memory write (d.dir at the readout) over depth, normalised to the final layer,
           far (g) and wall (w) readouts, both models
2. heads   per-head attention write (far readout), 24 layers x 16 heads, each model normalised to its max |write|
3. routes  % of the memory left at the final layer when the current frame may not read a given set of past tokens
4. schematic  relay vs direct lookup (illustration; only the % numbers are measured)
5. ablation  % of the memory left when the top 4 / 12 heads are zeroed, vs random same-layer heads, on held-out
             scenes (gcd/head_ablation.json, circuit_sym.py --ablate --all_scenes)
6. intphys2  IntPhys 2 RotatingCup (scenes that pass the region checks for both models): memory at the occluder /
             last-seen place / elsewhere along g and w, and the ball-set top heads' t at the occluder
             (out/intphys2/occluder_*, scripts/probe/intphys2_occluder.py); also writes circuit_intphys2.json

    .venv/bin/python scripts/figures/circuit_figs.py intphys2   # this panel only
    .venv/bin/python scripts/figures/circuit_figs.py schematic_paper   # Fig. 1 of the paper (recalibrated g)
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "out" / "figures"
from paper_style import C_V2, C_V21, GRID, TEXT, TEXT2, TEXTWIDTH, apply as _apply_style  # noqa: E402,F401
MODELS = (("V-JEPA 2", "vjepa2_vit_large_r256", C_V2), ("V-JEPA 2.1", "vjepa2_1_vit_large_384_r384", C_V21))
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b8282a"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})
_apply_style()


def load(stem="circuit_sym"):
    return {name: json.loads((REPO / "out" / "features" / d / "gcd" / f"{stem}.json").read_text())
            for name, d, _ in MODELS}


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def layers(J):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for name, _, col in MODELS:
        for r, ls, lab in (("far", "-", "far from the ball"), ("wall", "--", "on the wall")):
            res = np.asarray(J[name]["attr"][r]["res"])
            ax.plot(np.arange(len(res)), res / res[-1], ls, color=col, lw=2, label=f"{name}, {lab}")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("memory written so far\n(fraction of final)")
    ax.set_xticks(range(0, 24, 4))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Where the memory is written")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "circuit_layers")


def heads(J):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)
    for ax, (name, _, col) in zip(axs, MODELS):
        h = np.asarray(J[name]["attr"]["far"]["head"])  # (L, H)
        m = np.abs(h).max()
        im = ax.imshow(h / m, cmap=DIV, vmin=-1, vmax=1, origin="lower", aspect="auto")
        top = np.dstack(np.unravel_index(np.argsort(-np.abs(h).ravel()), h.shape))[0][:4]
        ys, prev = {}, None
        for l, k in sorted(map(tuple, top), key=lambda q: (-q[0], q[1])):  # stagger labels top-down
            y = l if prev is None else min(l, prev - 1.3)
            ys[(l, k)], prev = y, y
        for l, k in top:
            ax.add_patch(plt.Rectangle((k - .5, l - .5), 1, 1, fill=False, ec=TEXT, lw=1.2))
            ax.annotate(f"L{l}h{k}", (k, l), xytext=(17.2, ys[(l, k)]), textcoords="data", fontsize=7, color=TEXT,
                        va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
        ax.set_title(name)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(0, 16, 4))
        ax.set_yticks(range(0, 24, 4))
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.12)
    cb.set_label("head's write to the memory\n(÷ model's largest)", color=TEXT2)
    cb.outline.set_visible(False)
    fig.suptitle("Which heads write the memory (readout far from the ball)", fontsize=10, fontweight="bold", color=TEXT)
    save(fig, "circuit_heads")


ROUTES = (("cur_ball@all", "ball's\npast\ntokens"), ("cur_wall@all", "wall's\npast\ntokens"),
          ("cur_far@all", "background's\npast\ntokens"), ("cur_past@16-23", "all the past\n(layers\n16–23 only)"))


def routes(J):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, constrained_layout=True)
    x = np.arange(len(ROUTES))
    w = 0.38
    for ax, (r, key, lab) in zip(axs, (("far", "far_dir", "far from the ball"), ("wall", "wall_dir", "on the wall"))):
        for i, (name, _, col) in enumerate(MODELS):
            ko = J[name]["knockout"]
            base = np.mean([q[key] for q in ko["none"]])
            v = [100 * np.mean([q[key] for q in ko[c]]) / base for c, _ in ROUTES]
            b = ax.bar(x + (i - .5) * (w + .02), v, w, color=col, label=name)
            for xi, vi in zip(x + (i - .5) * (w + .02), v):
                ax.text(xi, max(vi, 0) + 2, f"{abs(vi):.0f}" if abs(vi) < 0.5 else f"{vi:.0f}", ha="center", fontsize=7, color=TEXT)
        ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
        ax.set_xticks(x, [t for _, t in ROUTES], fontsize=7.5)
        ax.set_title(f"memory read {lab}")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 120)
    axs[0].set_ylabel("memory left when the current frame\ncannot read … (% of intact)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    fig.suptitle("How the memory reaches the hidden frame", fontsize=10, fontweight="bold", color=TEXT)
    save(fig, "circuit_routes")


def ablation():
    """Held-out head ablation (circuit_sym.py --ablate --all_scenes; heads ranked on other scenes): memory left when
    the top-k heads (ranked for that readout) are zeroed, vs random heads from the same layers (bar = mean of 3 sets,
    whisker = range)."""
    A = {name: json.loads((REPO / "out" / "features" / d / "gcd" / "head_ablation.json").read_text())["knockout"]
         for name, d, _ in MODELS}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, constrained_layout=True)
    groups = (("top", 4), ("rand", 4), ("top", 12), ("rand", 12))
    x = np.arange(len(groups))
    w = 0.38
    for ax, (r, key, lab) in zip(axs, (("far", "far_dir", "far from the ball"), ("wall", "wall_dir", "on the wall"))):
        for i, (name, _, col) in enumerate(MODELS):
            ko = A[name]
            base = np.mean([q[key] for q in ko["none"]])

            def pct(c):
                return 100 * np.mean([q[key] for q in ko[c]]) / base
            for xi, (kind, k) in zip(x + (i - .5) * (w + .02), groups):
                if kind == "top":
                    v, err = pct(f"top{k}_{r}"), None
                    ax.bar(xi, v, w, color=col, label=name if k == 4 else None)
                else:
                    vs = [pct(f"rand{k}_{r}_{j}") for j in range(3)]
                    v = np.mean(vs)
                    err = [[v - min(vs)], [max(vs) - v]]
                    ax.bar(xi, v, w, color="white", ec=col, lw=1.2, hatch="////")
                    ax.errorbar(xi, v, yerr=err, color=TEXT2, lw=0.8, capsize=2)
                top = v if err is None else v + err[1][0]
                ax.text(xi, top + 2, f"{v:.0f}", ha="center", fontsize=7, color=TEXT)
        ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
        ax.set_xticks(x, ["top 4\nheads", "4 random\nheads", "top 12\nheads", "12 random\nheads"], fontsize=7.5)
        ax.set_title(f"memory read {lab}")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 120)
    axs[0].set_ylabel("memory left when the heads\nare switched off (% of intact)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec=TEXT2, hatch="////"))
    l.append("random heads, same layers")
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="outside lower center", ncols=3)
    fig.suptitle("Switching off the top heads (held-out scenes)", fontsize=10, fontweight="bold", color=TEXT)
    save(fig, "circuit_ablation")


IP2 = REPO / "out" / "intphys2"
IP2_MODELS = {"V-JEPA 2": ("occluder_vjepa2_vit_large_r256", ((23, 4), (22, 13), (23, 3), (21, 13))),
              "V-JEPA 2.1": ("occluder_vjepa2_1_vit_large_384_r384", ((19, 3), (13, 8), (22, 9), (10, 14)))}
IP2_REG = (("hide", "occluder\n(over the\nhidden object)"), ("seen", "last-seen\nplace"), ("rest", "elsewhere"))


def ip2_scenes():
    """Per model and scene: 1_Impossible - 2_Possible (pixel-matched tubelets after the object is last visible,
    past-only), final residual . dir per region and per-head write . dir, from intphys2_occluder.py's cache.
    Only scenes that passed the region checks for *both* models are used, so the two models see the same scenes."""
    import csv
    meta = {n: json.loads((IP2 / d / "regions.json").read_text()) for n, (d, _) in IP2_MODELS.items()}
    keep = sorted(set.intersection(*({k for k, m in M.items() if m} for M in meta.values())), key=int)
    names = {}
    for r in csv.DictReader(open(pathlib.Path("~/data/intphys2/Main/metadata.csv").expanduser())):
        if r["condition"] == "permanence":
            names.setdefault(r["SceneIndex"], {})[r["type"]] = r["name"]
    S = {}
    for n, (d, _) in IP2_MODELS.items():
        S[n] = []
        for k in keep:
            m = meta[n][k]
            za, zb = (np.load(IP2 / d / f"{names[k][t]}.npz") for t in ("1_Impossible", "2_Possible"))
            q = {"scene": k}
            for R, _ in IP2_REG:
                for di in ("g", "w"):
                    T = min(len(za[f"res_{R}_{di}"]), len(zb[f"res_{R}_{di}"]))
                    after = np.arange(m["last"] + 1, T)
                    q[f"res_{R}_{di}"] = float((za[f"res_{R}_{di}"] - zb[f"res_{R}_{di}"])[after].mean())
                    q[f"head_{R}_{di}"] = (za[f"head_{R}_{di}"] - zb[f"head_{R}_{di}"])[after].mean(0)
            S[n].append(q)
    return keep, S


def tval(x):
    x = np.asarray(x)
    return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))


def intphys2():
    """IntPhys 2 panel (both models): (a, b) where the memory sits on IntPhys 2 RotatingCup scenes, read along the
    global flag g and the ball-set wall direction w, each model's region means normalised to its own 'elsewhere'
    mean (dots = scenes); (c) t over scenes of each model's four ball-set top heads at the occluder tokens."""
    keep, S = ip2_scenes()
    n = len(keep)
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    x = np.arange(len(IP2_REG))
    w = 0.38
    rng = np.random.default_rng(0)
    for ax, (di, lab) in zip(axs[:2], (("g", "along the global flag g"), ("w", "along the wall direction w"))):
        for i, (name, _, col) in enumerate(MODELS):
            Q = S[name]
            base = np.mean([q[f"res_rest_{di}"] for q in Q])
            for xi, (R, _) in zip(x + (i - .5) * (w + .02), IP2_REG):
                v = np.array([q[f"res_{R}_{di}"] for q in Q]) / base
                ax.bar(xi, v.mean(), w, color=col, alpha=.85, label=name if R == "hide" else None)
                ax.scatter(xi + rng.uniform(-.08, .08, len(v)), v, s=9, color="white", ec=TEXT, lw=0.6, zorder=3)
                ax.text(xi, max(v.max(), v.mean()) + .1, f"{v.mean():.1f}×\nt {tval(v * base):.1f}", ha="center",
                        fontsize=6.5, color=TEXT, linespacing=1.0)
        ax.axhline(1, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
        ax.axhline(0, color=GRID, lw=1)
        ax.set_xticks(x, [t for _, t in IP2_REG], fontsize=7.5)
        ax.set_title(f"memory {lab}")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    lo = min(a.get_ylim()[0] for a in axs[:2])
    hi = max(a.get_ylim()[1] for a in axs[:2])
    for a in axs[:2]:
        a.set_ylim(lo, hi + .3)
    axs[1].tick_params(labelleft=False)
    axs[0].set_ylabel("vanish − empty, hidden moments\n(÷ model's mean elsewhere)")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left", ncols=2)
    ax = axs[2]
    xs, labs = [], []
    for i, (name, _, col) in enumerate(MODELS):
        t = tval([q["head_hide_g"] for q in S[name]])
        ta = np.abs(t)
        for j, (l, h) in enumerate(IP2_MODELS[name][1]):
            xi = i * 5 + j
            ax.bar(xi, t[l, h], 0.75, color=col, alpha=.85)
            rank = int((ta > ta[l, h]).sum()) + 1
            ax.text(xi, max(t[l, h], 0) + .6, f"#{rank}", ha="center", fontsize=6.5, color=TEXT)
            xs.append(xi)
            labs.append(f"L{l}h{h}")
    from scipy import stats
    crit = stats.t.ppf(0.975, n - 1)
    for s in (1, -1):
        ax.axhline(s * crit, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.text(9.0, crit + .3, "p < .05", fontsize=6.5, color=TEXT2, ha="right")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xticks(xs, labs, fontsize=7, rotation=45)
    ax.set_ylabel(f"t over {n} scenes (rank of 384)")
    ax.set_title("ball-set top heads at the occluder (g)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle(f"IntPhys 2: where the hidden object's memory sits (RotatingCup, n = {n} scenes, past-only)",
                 fontsize=10, fontweight="bold", color=TEXT)
    save(fig, "circuit_intphys2")
    summ = {name: dict(scenes=keep, **{f"{R}_{di}": dict(mean=float(np.mean([q[f"res_{R}_{di}"] for q in S[name]])),
                                                       t=float(tval([q[f"res_{R}_{di}"] for q in S[name]])))
                                       for R, _ in IP2_REG for di in ("g", "w")},
                       heads={f"L{l}h{h}": float(tval([q["head_hide_g"] for q in S[name]])[l, h])
                              for l, h in IP2_MODELS[name][1]})
            for name, _, _ in MODELS}
    (OUT / "circuit_intphys2.json").write_text(json.dumps(summ, indent=1))
    for name, s in summ.items():
        print(name, {k: (round(v["mean"], 3), round(v["t"], 1)) for k, v in s.items() if isinstance(v, dict) and "t" in v},
              {k: round(v, 1) for k, v in s["heads"].items()})


def schematic(J, stem="circuit_schematic", title=True):
    """Relay (V-JEPA 2) vs direct lookup (2.1): frames as columns of tokens; the ball visible in the first frames,
    then hidden behind the wall; arrows = the route that carries the memory to the current (hidden) frame,
    with the knockout number that shows it."""
    from matplotlib.patches import FancyArrowPatch, Rectangle
    k = {n: J[n]["knockout"] for n, _, _ in MODELS}

    def pct(n, c, key="far_dir"):
        return 100 * np.mean([q[key] for q in k[n][c]]) / np.mean([q[key] for q in k[n]["none"]])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    nT, nR, wall_c = 6, 5, (2,)  # frames, token rows per frame, wall row index
    for ax, (name, _, col) in zip(axs, MODELS):
        ax.set_xlim(-0.8, nT + 0.2)
        ax.set_ylim(-1.6, nR + 0.6)
        ax.axis("off")
        for t in range(nT):
            for r in range(nR):
                fc = "#f4f4f4"
                if r in wall_c:
                    fc = "#d9d4cc"
                ax.add_patch(Rectangle((t + .08, r + .08), .84, .84, fc=fc, ec="white", lw=1))
            ax.text(t + .5, -0.35, "now" if t == nT - 1 else f"t{t}", ha="center", fontsize=7, color=TEXT2)
        ax.text(-0.15, 2.5, "wall", ha="right", va="center", fontsize=7, color=TEXT2)
        for t in (0, 1):  # ball visible
            ax.add_patch(plt.Circle((t + .5, 2.5 if t == 1 else 3.5), .22, color="#191919"))
        ax.text(1.0, nR + .25, "visible", ha="center", fontsize=7, color=TEXT2)
        ax.text(3.5, nR + .25, "hidden behind the wall", ha="center", fontsize=7, color=TEXT2)
        cur = nT - 1
        arr = dict(arrowstyle="-|>", mutation_scale=9, lw=1.4, color=col)
        if name == "V-JEPA 2":
            for r in (0, 4):  # ball -> background while visible, then relayed frame to frame
                ax.add_patch(FancyArrowPatch((1.5, 2.5), (1.5, r + .5), connectionstyle="arc3,rad=0.25", **arr))
                for t in range(1, cur):
                    ax.add_patch(FancyArrowPatch((t + .75, r + .5), (t + 1.25, r + .5), **arr))
            for r in range(nR):
                ax.add_patch(Rectangle((cur + .08, r + .08), .84, .84, fc=col, alpha=.55, ec="white", lw=1))
            msg = (f"Relay: spreads into the background while the\n"
                   f"ball is visible, then passes frame to frame.\n"
                   f"Barred from the ball's tokens: {pct(name, 'cur_ball@all'):.0f}% left "
                   f"(wall {pct(name, 'cur_ball@all', 'wall_dir'):.0f}%)")
        else:
            for r in (2, 3):
                ax.add_patch(FancyArrowPatch((cur + .5, r + .5), (1.5, 2.5), connectionstyle="arc3,rad=-0.35", **arr))
            for r in (2,):
                ax.add_patch(Rectangle((cur + .08, r + .08), .84, .84, fc=col, alpha=.8, ec="white", lw=1))
            for r in (0, 1, 3, 4):
                ax.add_patch(Rectangle((cur + .08, r + .08), .84, .84, fc=col, alpha=.25, ec="white", lw=1))
            msg = (f"Direct lookup: current tokens attend back to\n"
                   f"where the ball was last seen; strongest on the wall.\n"
                   f"Barred from the ball's tokens: {pct(name, 'cur_ball@all'):.0f}% left "
                   f"(wall {pct(name, 'cur_ball@all', 'wall_dir'):.0f}%)")
        ax.set_title(name)
        ax.text(-0.6, -1.5, msg, fontsize=7, color=TEXT, va="bottom")
    if title:
        fig.suptitle("How each model gets the hidden ball's memory to the current frame", fontsize=10,
                     fontweight="bold", color=TEXT, y=1.03)
    fig.subplots_adjust(wspace=0.15)
    save(fig, stem)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["schematic_paper"]:  # recalibrated base set (gcal), no title: the LaTeX caption has it
        schematic(load("circuit_sym_gcal"), "schematic_paper", title=False)
        sys.exit(print("->", OUT / "schematic_paper.pdf"))
    if sys.argv[1:] == ["intphys2"]:
        intphys2()
        sys.exit(print("->", OUT))
    J = load()
    layers(J)
    heads(J)
    routes(J)
    schematic(J)
    ablation()
    intphys2()
    print("->", OUT)
