"""How stable is the per-head memory-write ranking? Reads gcd/circuit_heads.npz (circuit_sym.py --attr_only).

Unit = scene (the 3 hidden moments of a scene are averaged first, so resampling respects scene dependence).
Score of a head = |mean over scenes of its write d.dir| (vanish - empty, past-only), per readout (far: g, wall: w).
  1. bootstrap over scenes (B resamples): each head's rank distribution, P(top 4), P(top 12)
  2. split-half: random halves of the scenes, Spearman correlation of all 384 head writes between halves,
     and overlap of the top-4 / top-12 sets between halves
  3. head sets for the held-out ablation (circuit_sym.py --ablate --skip SELECT): top 4 / top 12 per readout, ranked
     on the first --select scenes only (the rest are left for the ablation), plus R random sets with the same number of heads per layer, drawn from heads outside the
     readout's top 24
    .venv/bin/python scripts/probe/head_stability.py out/features/vjepa2_1_vit_large_384_r384
"""
import argparse
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

READS = ("far", "wall")


def per_scene(z, r):
    sc = z["scene"]
    ids = list(dict.fromkeys(sc.tolist()))  # analysis order (circuit_sym.py --skip counts in this order)
    return ids, np.stack([z[f"head_{r}"][sc == s].mean(0) for s in ids])  # (S, L, H)


def ranks(score):
    """rank 1 = largest score, over the flattened heads."""
    return np.argsort(np.argsort(-score, axis=-1), axis=-1) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--R", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", type=int, default=40, help="rank the ablation sets on the first SELECT scenes")
    ap.add_argument("--sets_out", default=None,
                    help="write only the head sets to gcd/SETS_OUT (random sets drawn with their own rng, --set_seed); "
                         "head_sets.json and head_stability.json are left untouched")
    ap.add_argument("--set_seed", type=int, default=1)
    a = ap.parse_args()
    fd = pathlib.Path(a.feat_dir)
    z = np.load(fd / "gcd" / "circuit_heads.npz")
    rng = np.random.default_rng(a.seed)
    out, sets = {}, {}
    rng_sets = np.random.default_rng(a.set_seed) if a.sets_out else rng
    for r in READS:
        ids, X = per_scene(z, r)
        S, L, H = X.shape
        Xf = X.reshape(S, -1)
        m = Xf.mean(0)
        pt = ranks(np.abs(m)[None])[0]
        # 1. bootstrap
        bi = rng.integers(0, S, (a.B, S))
        Mb = np.stack([Xf[i].mean(0) for i in bi])
        Rb = ranks(np.abs(Mb))
        lo, med, hi = (np.percentile(Rb, q, axis=0) for q in (2.5, 50, 97.5))
        p4, p12 = (Rb <= 4).mean(0), (Rb <= 12).mean(0)
        # 2. split-half
        rho, ov4, ov12 = [], [], []
        for _ in range(a.splits):
            p = rng.permutation(S)
            A, Bh = Xf[p[: S // 2]].mean(0), Xf[p[S // 2:]].mean(0)
            rho.append(spearmanr(A, Bh).statistic)
            ra, rb = ranks(np.abs(A)[None])[0], ranks(np.abs(Bh)[None])[0]
            ov4.append(((ra <= 4) & (rb <= 4)).sum() / 4)
            ov12.append(((ra <= 12) & (rb <= 12)).sum() / 12)
        # t-stat per head over scenes
        t = m / (Xf.std(0, ddof=1) / np.sqrt(S) + 1e-12)
        top = np.argsort(pt)[:20]
        rows = [dict(head=f"L{i // H}h{i % H}", layer=int(i // H), h=int(i % H), write=float(m[i]), t=float(t[i]),
                     rank=int(pt[i]), rank_ci=[float(lo[i]), float(hi[i])], rank_median=float(med[i]),
                     p_top4=float(p4[i]), p_top12=float(p12[i])) for i in top]
        out[r] = dict(scenes=int(S), split_half_spearman=[float(np.mean(rho)), float(np.percentile(rho, 2.5)),
                                                          float(np.percentile(rho, 97.5))],
                      split_half_top4_overlap=float(np.mean(ov4)), split_half_top12_overlap=float(np.mean(ov12)),
                      stable_top12=[q["head"] for q in rows if q["p_top12"] >= 0.9],
                      top=rows, rank_ci_all=dict(lo=lo.tolist(), hi=hi.tolist()), write_all=m.tolist())
        print(f"\n[{fd.name}] readout {r}: {S} scenes; split-half Spearman {np.mean(rho):.2f} "
              f"[{np.percentile(rho, 2.5):.2f}, {np.percentile(rho, 97.5):.2f}]; "
              f"top-4 overlap {np.mean(ov4):.0%}, top-12 overlap {np.mean(ov12):.0%}")
        print(f"{'head':>7} {'write':>7} {'t':>6} {'rank':>4} {'95% CI':>11} {'P(top4)':>8} {'P(top12)':>8}")
        for q in rows:
            print(f"{q['head']:>7} {q['write']:+7.3f} {q['t']:+6.1f} {q['rank']:4d} "
                  f"{q['rank_ci'][0]:4.0f}–{q['rank_ci'][1]:<4.0f}  {q['p_top4']:7.0%} {q['p_top12']:8.0%}")
        print("stable top-12 (P >= 90%): " + ", ".join(out[r]["stable_top12"]))
        # 3. head sets
        order = np.argsort(ranks(np.abs(Xf[: a.select].mean(0))[None])[0])
        pool = set(order[24:].tolist())
        for k in (4, 12):
            sel = order[:k]
            sets[f"top{k}_{r}"] = [[int(i // H), int(i % H)] for i in sel]
            for j in range(a.R):
                rs = []
                for i in sel:
                    cand = [c for c in range(L * H) if c // H == i // H and c in pool and [c // H, c % H] not in rs]
                    c = int(rng_sets.choice(cand))
                    rs.append([c // H, c % H])
                sets[f"rand{k}_{r}_{j}"] = rs
    if a.sets_out:
        (fd / "gcd" / a.sets_out).write_text(json.dumps(dict(source="circuit_heads.npz", selected_on_first=a.select,
                                                             set_seed=a.set_seed, R=a.R, sets=sets), indent=1))
        print(f"-> {fd / 'gcd' / a.sets_out}")
        return
    (fd / "gcd" / "head_sets.json").write_text(json.dumps(dict(source="circuit_heads.npz", selected_on_first=a.select,
                                                               sets=sets), indent=1))
    (fd / "gcd" / "head_stability.json").write_text(json.dumps(out, indent=1))
    print(f"-> {fd / 'gcd' / 'head_stability.json'}, head_sets.json")


if __name__ == "__main__":
    main()
