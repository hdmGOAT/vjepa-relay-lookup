"""Scene-level bootstrap CIs for the paper's circuit numbers (reanalysis of saved gcd/*.json; no GPU).

Every knockout list in circuit_sym*.json / head_ablation.json holds 3 records per scene, in scene order. Scenes are
resampled with replacement (B draws); each quantity is recomputed per draw; 95% percentile intervals.
    retained(c) = mean over records of readout under c / mean under 'none'     (far_dir, wall_dir)
    top - random = retained(top k) - mean retained(three random k-sets)          (heads)
    mem% of original = mean none readout of a set / that of the original set (sets bootstrapped independently)

    .venv/bin/python scripts/probe/paper_ci.py > out/paper_ci.md
"""
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
MODELS = {"V-JEPA 2": "vjepa2_vit_large_r256", "V-JEPA 2.1": "vjepa2_1_vit_large_384_r384"}
SETS = [("Original, routes (gcal)", "circuit_sym_gcal"), ("Original, heads (held out)", "head_ablation"),
        ("Two walls", "circuit_sym_two_wall"), ("Falling wall", "circuit_sym_reveal"),
        ("Bar-shaped object", "circuit_sym_f_bar"), ("Off-centre wall", "circuit_sym_f_occx"),
        ("Cluttered background", "circuit_sym_f_clutter"), ("Second visible ball", "circuit_sym_multi")]
B = 10000
rng = np.random.default_rng(0)


def per_scene(ko, cond, key):
    v = np.array([r[key] for r in ko[cond]], float)
    return v.reshape(-1, 3).mean(1)  # (n_scenes,)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return lo, hi


def fmt(m, lo, hi, pct=True):
    s = 100 if pct else 1
    return f"{s * m:.0f} [{s * lo:.0f}, {s * hi:.0f}]" if pct else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    for mname, mdir in MODELS.items():
        fd = REPO / "out" / "features" / mdir / "gcd"
        print(f"\n## {mname}\n")
        print("| set | n scenes | far readout | cos(d,g) | ball blocked: far / wall | top 4 far | top 12 far | random 12 (mean of 3) | top 12 − random |")
        print("|---|---|---|---|---|---|---|---|---|")
        base = {}
        for label, fn in SETS:
            f = fd / f"{fn}.json"
            if not f.exists():
                continue
            ko = json.loads(f.read_text())["knockout"]
            n = len(ko["none"]) // 3
            idx = rng.integers(0, n, (B, n))
            none_f = per_scene(ko, "none", "far_dir")
            none_w = per_scene(ko, "none", "wall_dir")
            bf = none_f[idx].mean(1)
            if fn == "head_ablation":
                base = dict(boot=bf, mean=none_f.mean())
            row = [label, str(n), f"{none_f.mean():.1f} [{ci(bf)[0]:.1f}, {ci(bf)[1]:.1f}]"]
            if "cos_far" in ko["none"][0]:
                c = per_scene(ko, "none", "cos_far")
                row.append(fmt(c.mean(), *ci(c[idx].mean(1)), pct=False))
            else:
                row.append("—")

            def ret(cond, key="far_dir", den=None):
                v = per_scene(ko, cond, key)
                d = per_scene(ko, "none", key)
                r = v[idx].mean(1) / d[idx].mean(1)
                return v.mean() / d.mean(), r

            if "ball_out@all" in ko:
                rf, bfr = ret("cur_ball@all")
                rw, bwr = ret("cur_ball@all", "wall_dir")
                row.append(f"{fmt(rf, *ci(bfr))} / {fmt(rw, *ci(bwr))}")
            else:
                row.append("—")
            for k in ("top4_far", "top12_far"):
                if k in ko:
                    r, br = ret(k)
                    row.append(fmt(r, *ci(br)))
                else:
                    row.append("—")
            rnd = [c for c in ko if c.startswith("rand12_far")]
            if rnd and "top12_far" in ko:
                rr = [ret(c) for c in rnd]
                rm = np.mean([r for r, _ in rr])
                brm = np.mean([b for _, b in rr], 0)
                row.append(fmt(rm, *ci(brm)))
                t12, bt = ret("top12_far")
                row.append(fmt(t12 - rm, *ci(bt - brm)))
            else:
                row += ["—", "—"]
            print("| " + " | ".join(row) + " |")
        # memory of each set as % of the original (independent bootstraps)
        if base:
            print("\nMemory as % of the original held-out set (far readout, independent scene bootstraps):\n")
            for label, fn in SETS[2:]:
                f = fd / f"{fn}.json"
                if not f.exists():
                    continue
                ko = json.loads(f.read_text())["knockout"]
                v = per_scene(ko, "none", "far_dir")
                n = len(v)
                b = v[rng.integers(0, n, (B, n))].mean(1)
                print(f"- {label}: {fmt(v.mean() / base['mean'], *ci(b / base['boot']))}")
        # tubelet-level sign consistency on the held-out heads set
        ko = json.loads((fd / "head_ablation.json").read_text())["knockout"]
        nf = np.array([r["far_dir"] for r in ko["none"]])
        nw = np.array([r["wall_dir"] for r in ko["none"]])
        print(f"\nHeld-out set: far > 0 at {np.sum(nf > 0)}/{len(nf)} tubelets, wall > 0 at {np.sum(nw > 0)}/{len(nw)}; "
              f"scenes with all 3 tubelets > 0: {np.sum((nf.reshape(-1, 3) > 0).all(1))}/{len(nf) // 3}")


if __name__ == "__main__":
    main()
