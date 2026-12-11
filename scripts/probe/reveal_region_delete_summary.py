"""Summary of reveal_region_delete.py: retained share (ratio of means over scenes, 95% scene bootstrap) of quad and
content, at the ball's position and over all tokens, per region condition.

    .venv/bin/python scripts/probe/reveal_region_delete_summary.py out/reveal_v1
"""
import json
import pathlib
import sys

import numpy as np

CONDS = ["all", "wall", "lane", "far", "offwall", "rand_far_0", "rand_far_1", "rand_far_2", "far_25", "far_50", "far_75"]


def main():
    root = pathlib.Path(sys.argv[1]) / "region_delete"
    rng = np.random.default_rng(0)
    for md in sorted(root.iterdir()):
        recs = [json.loads(f.read_text()) for f in sorted(md.glob("*.json"))]
        if not recs:
            continue
        tok = {c: np.mean([r["n_tokens"][c] for r in recs]) for c in CONDS}
        print(f"\n=== {md.name}: {len(recs)} scenes (tokens per tubelet: wall {tok['wall']:.0f}, lane {tok['lane']:.0f}, "
              f"far {tok['far']:.0f}, all {tok['all']:.0f})")
        for key in ("quad_ball", "quad_all", "content_ball"):
            base = np.array([r["open"]["none"].get(key, np.nan) for r in recs])
            print(f"  {key}: baseline {np.nanmean(base) * 1e3:+.2f} x1e-3 ({np.mean(base > 0):.0%} > 0)")
            for c in CONDS:
                v = np.array([r["open"].get(c, {}).get(key, np.nan) for r in recs])
                ok = ~np.isnan(v) & ~np.isnan(base)
                v, b = v[ok], base[ok]
                bs = []
                for _ in range(10000):
                    s = rng.integers(0, len(v), len(v))
                    bs.append(v[s].mean() / b[s].mean())
                lo, hi = np.percentile(bs, [2.5, 97.5])
                print(f"    {c:>11}: {100 * v.mean() / b.mean():5.0f}% [{100 * lo:4.0f}, {100 * hi:4.0f}]  "
                      f"({np.mean(v > 0):.0%} of scenes > 0)")


if __name__ == "__main__":
    main()
