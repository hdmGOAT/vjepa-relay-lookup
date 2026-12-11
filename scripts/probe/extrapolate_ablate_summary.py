"""Summary of extrapolate_ablate.py, with the metric fixed before the run (vault Experiments/Extrapolation ablation.md).

Per scene: lane profile (ball's row +-1 minus the off-lane median) per predicted tubelet. E_last / E_true = profile
averaged over the 3 columns centred on the last-seen column / on the ball's true column. Only hidden tubelets
(<= h1) with |true - last| >= 3 columns. Normalised per scene by the intact open-mode profile's maximum at the first
predicted tubelet. Tracking: mean (E_true - E_last), 95% scene bootstrap. Interventions: share remaining (ratio of
means over scenes) of E_last, E_true and the clip-wide part (off-lane median), bootstrap.

    .venv/bin/python scripts/probe/extrapolate_ablate_summary.py
"""
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
MODELS = {"V-JEPA 2": ("vjepa2_vit_large_r256", "top12_far", "rand12_far_"),
          "V-JEPA 2.1": ("vjepa2_1_vit_large_384_r384", "top4_far", "rand4_far_")}
B = 10_000


def window(prof, col):
    G = len(prof)
    c = int(round(col))
    idx = [i for i in (c - 1, c, c + 1) if 0 <= i < G]
    return float(np.mean([prof[i] for i in idx])) if idx else np.nan


def per_scene(rec, key, norm):
    """mean E_last, E_true, clip-wide over qualifying hidden tubelets (predicted tubelet index k from h0)."""
    m = rec.get(key)
    if m is None:
        return None
    h0, h1 = rec["h0"], rec["h1"]
    el, et, cw = [], [], []
    for k, (prof, base) in enumerate(zip(m["prof"], m["base"])):
        t = h0 + k
        if t > h1:
            break
        tc = rec["true_col"][k]
        if abs(tc - rec["last_col"]) < 3:
            continue
        el.append(window(prof, rec["last_col"]) / norm)
        et.append(window(prof, tc) / norm)
        cw.append(base / norm)
    if not el:
        return None
    return np.mean(el), np.mean(et), np.mean(cw)


def boot(f, n, rng):
    return np.percentile([f(rng.integers(0, n, n)) for _ in range(B)], [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    for name, (fd, top, rand) in MODELS.items():
        root = REPO / "out" / "features" / fd / "surprise" / "extrap_ablate"
        recs = {}
        for cdir in sorted(root.glob("*")):
            for f in cdir.glob("*.json"):
                r = json.loads(f.read_text())
                if "skipped" not in r:
                    recs.setdefault(r["id"], {})[cdir.name] = r
        base = {i: c["base"] for i, c in recs.items() if "base" in c}
        print(f"\n=== {name}: {len(base)} scenes with base")
        norm = {i: max(r["open"]["prof"][0]) or np.nan for i, r in base.items()}
        rows = {}
        for key in ("open", "rolling_intact", "rolling_patch_hidden"):
            rows[key] = {i: per_scene(r, key, norm[i]) for i, r in base.items()}
        for cond in [top] + [f"{rand}{j}" for j in range(3)]:
            rows[cond] = {i: per_scene(c[cond], f"rolling_{cond}", norm[i]) for i, c in recs.items()
                          if cond in c and i in norm}
        for key in ("open", "rolling_intact"):
            v = np.array([x for x in rows[key].values() if x is not None])
            if not len(v):
                continue
            diff = v[:, 1] - v[:, 0]
            ci = boot(lambda s: diff[s].mean(), len(diff), rng)
            print(f"{key:15s} n={len(v):3d}  E_last {v[:, 0].mean():+.3f}  E_true {v[:, 1].mean():+.3f}  "
                  f"E_true-E_last {diff.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  "
                  f"({(diff > 0).mean():.0%} of scenes > 0)  clip-wide {v[:, 2].mean():.3f}")
        ref = rows["rolling_intact"]
        for cond in ["rolling_patch_hidden", top] + [f"{rand}{j}" for j in range(3)]:
            ids = [i for i, x in rows[cond].items() if x is not None and ref.get(i) is not None]
            if not ids:
                continue
            a = np.array([ref[i] for i in ids])
            b = np.array([rows[cond][i] for i in ids])
            out = []
            for j, lab in enumerate(("E_last", "E_true", "clip-wide")):
                r = b[:, j].mean() / a[:, j].mean()
                ci = boot(lambda s: b[s, j].mean() / a[s, j].mean(), len(ids), rng)
                out.append(f"{lab} {100 * r:5.0f}% [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]")
            print(f"{cond:22s} n={len(ids):3d}  remaining: " + "  ".join(out))
            d = b[:, 1] - b[:, 0]
            ci = boot(lambda s: d[s].mean(), len(d), rng)
            print(f"{'':22s} raw: E_last {b[:, 0].mean():+.3f} (intact {a[:, 0].mean():+.3f})  "
                  f"E_true {b[:, 1].mean():+.3f} (intact {a[:, 1].mean():+.3f})  "
                  f"E_true-E_last {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")


if __name__ == "__main__":
    main()
