"""Example matched clip for the paper (Method section): vanish / empty filmstrips and their pixel difference.

    .venv/bin/python scripts/figures/scene_examples.py [scene_dir]   # -> out/figures/scene_examples.{png,pdf}

Frames are chosen around the hidden period read from meta.json (params.predicted.hidden).
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "out" / "figures"
TEXT, TEXT2 = "#191919", "#666666"
from paper_style import apply as _apply_style  # noqa: E402
_apply_style()


def frame(d, v, i):
    return np.asarray(Image.open(d / v / f"rgba_{i:05d}.png").convert("RGB"))


def main():
    d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "out/occlusion_v1/scenes/0004_D16"
    m = json.loads((d / "vanish" / "meta.json").read_text())
    h0, h1 = m["params"]["predicted"]["hidden"]
    n = m["n_frames"]
    # last frames the ball is visible, entering, fully hidden (early / late), and after it should have come out
    fr = [max(0, h0 - 14), h0 - 6, h0 - 2, h0 + 1, (h0 + h1) // 2, min(n - 1, h1 + 8)]
    rows = [("vanish", "vanish"), ("empty", "empty")]
    fig, axs = plt.subplots(3, len(fr), figsize=(5.5, 2.85), gridspec_kw=dict(hspace=0.08, wspace=0.04))
    for j, i in enumerate(fr):
        a, b = frame(d, "vanish", i), frame(d, "empty", i)
        for r, (v, lab) in enumerate(rows):
            ax = axs[r, j]
            ax.imshow(a if v == "vanish" else b)
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(lab, color=TEXT, fontsize=8.5)
        diff = np.abs(a.astype(int) - b.astype(int)).max(-1)
        ax = axs[2, j]
        ax.imshow(diff > 0, cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("pixels that\ndiffer", color=TEXT, fontsize=8.5)
        same = int((diff > 0).sum()) == 0
        axs[0, j].set_title(f"frame {i + 1}", fontsize=7.5, color=TEXT2)
        ax.set_xlabel("identical" if same else f"{int((diff > 0).sum())} px", fontsize=7.5,
                      color="#1a7f37" if same else TEXT2)
        for s in ax.spines.values():
            s.set_edgecolor("#cccccc")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"scene_examples.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    print("frames", [i + 1 for i in fr], "hidden", h0, h1, "->", OUT / "scene_examples.pdf")


if __name__ == "__main__":
    main()
