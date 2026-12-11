"""Section 6 figure: where each predictor expects the hidden ball, and whether that needs the encoder memory.

    .venv/bin/python scripts/figures/expectation_figs.py      # -> out/figures/expectation.{png,pdf}

Data: out/features/<model>/surprise/extrap_ablate/base/<id>.json (scripts/probe/extrapolate_ablate.py); contexts
reappear vs empty (pixel-identical while the ball is hidden), past-only encoder. Per-scene quantities as in
extrapolate_ablate_summary.py (hidden tubelets with |true - last| >= 3 columns; per-scene normalisation):
E_last / E_true = lane profile (row +-1 minus the off-lane median) at the last-seen / true column, clip-wide = the
off-lane median.
a  open context (ends as the ball is hidden): expectation at the last-seen position relative to the rest of the scene,
   (clip-wide + E_last) / clip-wide, ratio of scene means; 1 = no different from elsewhere. (The true hidden position is
   deliberately not shown: the paper makes no claim about tracking.)
b  rolling context: share remaining when the memory is deleted (encoder outputs at fully hidden tubelets replaced by
   the empty clip's) for the scene-wide part (clip-wide) and the last-seen part (E_last; shown only where it exists).
Whiskers: 95% bootstrap intervals over scenes (2,000 resamples).
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from circuit_figs import GRID, MODELS, REPO, TEXT, TEXT2, TEXTWIDTH, save

sys.path.insert(0, str(REPO / "scripts" / "probe"))
from extrapolate_ablate_summary import per_scene  # noqa: E402

B = 2000


def load(d):
    out = {k: [] for k in ("open", "rolling_intact", "rolling_patch_hidden")}
    for f in sorted((REPO / "out/features" / d / "surprise/extrap_ablate/base").glob("*.json")):
        r = json.loads(f.read_text())
        norm = max(r["open"]["prof"][0]) or np.nan
        vals = {k: per_scene(r, k, norm) for k in out}
        if all(v is not None for v in vals.values()):
            for k, v in vals.items():
                out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}  # columns: E_last, E_true, clip-wide


def boot(f, n, rng):
    s = [f(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(s, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.0), gridspec_kw=dict(width_ratios=[0.75, 1]))
    w = 0.36
    for i, (name, d, col) in enumerate(MODELS):
        D = load(d)
        n = len(D["open"])
        ax = axs[0]  # a: relative expectation at last-seen / true position, open context
        O = D["open"]
        for c in (0,):
            f = lambda s, c=c: (O[s, 2].mean() + O[s, c].mean()) / O[s, 2].mean()  # noqa: E731
            v, (lo, hi) = f(np.arange(n)), boot(f, n, rng)
            x = i * 0.6
            ax.bar(x, v, 0.45, color=col, label=name)
            ax.vlines(x, lo, hi, color=TEXT, lw=0.9)
            ax.text(x, hi + 0.03, f"{v:.2f}", ha="center", fontsize=6, color=TEXT)
        ax = axs[1]  # b: share remaining after memory deletion, rolling context
        I, P = D["rolling_intact"], D["rolling_patch_hidden"]
        peak = I[:, 0].mean() > 0
        for j, c in [(0, 2)] + ([(1, 0)] if peak else []):
            f = lambda s, c=c: 100 * P[s, c].mean() / I[s, c].mean()  # noqa: E731
            v, (lo, hi) = f(np.arange(n)), boot(f, n, rng)
            x = j + (i - .5) * w
            ax.bar(x, v, w, color=col)
            ax.vlines(x, lo, hi, color=TEXT, lw=0.9)
            ax.text(x, hi + 3, f"{v:.0f}", ha="center", fontsize=6, color=TEXT)
        if not peak:
            ax.text(1 + (i - .5) * w, 4, "no peak", ha="center", va="bottom", fontsize=6, color=TEXT2, rotation=90)
        print(name, n, "scenes")
    ax = axs[0]
    ax.axhline(1, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks([0, 0.6], [m[0] for m in MODELS], fontsize=7)
    ax.set_xlim(-0.5, 1.1)
    ax.set_ylim(0, 1.85)
    ax.set_ylabel("expectation at last-seen spot\n÷ rest of scene", fontsize=7)
    ax.set_title("a  Peak where the ball vanished", loc="left")
    ax = axs[1]
    ax.axhline(100, color=TEXT2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks([0, 1], ["scene-wide part", "peak at last-seen spot"], fontsize=7)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=m[2]) for m in MODELS], [m[0] for m in MODELS], frameon=False, fontsize=7, loc="upper left", ncol=2)
    ax.set_ylim(0, 135)
    ax.set_ylabel("% left after memory deletion", fontsize=7)
    ax.set_title("b  Does it need the memory?", loc="left")
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.5)
    save(fig, "expectation")


if __name__ == "__main__":
    main()
