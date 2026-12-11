"""Summarise a generalisation run (circuit_sym.py --set S --routes_only --head_sets_from ... --tag _S) against the
base occlusion set, for the four checks of the vault note Experiments/Generalisation sets.md. CPU only.

    1. memory direction: cos of each (pair, t) memory (vanish - empty, past-only, final layer) with base g / w
    2. head ranking: Spearman of the 384 per-head writes (mean over (pair, t)) with the base run's writes along the
       same g / w (circuit_sym_gcal.json attr), and with circuit_heads.npz (the ranking head_sets.json came from);
       ranks of the base top-4 heads in the set's |write| ranking
    3. head knockouts: base top4/top12 (far-ranked) vs the 3 random same-layer sets, % of the unmasked d.dir
    4. routes at all layers, % of unmasked (ball_out, cur_past must be 0)

    .venv/bin/python scripts/probe/sets_compare.py out/features/vjepa2_vit_large_r256 --tag _two_wall
"""
import argparse
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

READS = ("far", "wall")


def ranks(x):
    return np.argsort(np.argsort(-x)) + 1


def pct(ko, c, k):
    return 100 * np.nanmean([q[k] for q in ko[c]]) / np.nanmean([q[k] for q in ko["none"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base_tag", default="_gcal")
    a = ap.parse_args()
    gd = pathlib.Path(a.feat_dir) / "gcd"
    S = json.loads((gd / f"circuit_sym{a.tag}.json").read_text())
    B = json.loads((gd / f"circuit_sym{a.base_tag}.json").read_text())
    z = np.load(gd / f"circuit_heads{a.tag}.npz")
    zb = np.load(gd / "circuit_heads.npz")
    hs = json.loads((gd / "head_sets.json").read_text())["sets"]
    st = json.loads((gd / "head_stability.json").read_text())
    ko, kb = S["knockout"], B["knockout"]
    res = dict(model=S["model"], set=a.tag, pairs=len(S["scenes"]), rows=len(ko["none"]))
    print(f"[{S['model']}] {a.tag}: {res['pairs']} pairs, {res['rows']} (pair, t) rows; past-only")

    # 1
    n = ko["none"]
    c1 = {}
    for k in ("cos_far", "cos_wall"):
        v = np.array([q[k] for q in n])
        c1[k] = dict(mean=float(v.mean()), sd=float(v.std()), min=float(v.min()), frac_pos=float((v > 0).mean()))
    c1["base_cos_far"] = float(np.mean([q["cos_far"] for q in kb["none"]])) if "cos_far" in kb["none"][0] else None
    for k in ("far_dir", "wall_dir", "far_norm", "wall_norm"):
        c1[k] = float(np.mean([q[k] for q in n]))
        c1["base_" + k] = float(np.mean([q[k] for q in kb["none"]]))
    if "wall_other_dir" in n[0]:
        v = np.array([q["wall_other_dir"] for q in n])
        c1["wall_other_dir"] = float(v.mean())
        c1["wall_other_over_wall"] = float(v.mean() / c1["wall_dir"])
    res["memory"] = c1
    print("1. cos with base: far %.3f ± %.3f (min %.3f), wall %.3f ± %.3f (min %.3f)" % (
        c1["cos_far"]["mean"], c1["cos_far"]["sd"], c1["cos_far"]["min"],
        c1["cos_wall"]["mean"], c1["cos_wall"]["sd"], c1["cos_wall"]["min"]))
    print("   d.g far %.2f (base %.2f), d.w wall %.2f (base %.2f), ||d|| far %.2f (base %.2f), wall %.2f (base %.2f)" % (
        c1["far_dir"], c1["base_far_dir"], c1["wall_dir"], c1["base_wall_dir"],
        c1["far_norm"], c1["base_far_norm"], c1["wall_norm"], c1["base_wall_norm"]))
    if "wall_other_dir" in c1:
        print("   other wall d.w %.2f (%.0f%% of the hiding wall)" % (c1["wall_other_dir"], 100 * c1["wall_other_over_wall"]))

    # 2
    c2 = {}
    for r in READS:
        x = z[f"head_{r}"].mean(0).ravel()
        H = z[f"head_{r}"].shape[-1]
        xb = np.asarray(B["attr"][r]["head"]).ravel()
        xn = zb[f"head_{r}"].mean(0).ravel()
        rk = ranks(np.abs(x))
        top4 = [l * H + h for l, h in hs[f"top4_{r}"]]
        top4b = np.argsort(-np.abs(xb))[:4]
        own4 = np.argsort(-np.abs(x))[:4]
        c2[r] = dict(spearman_vs_base_gcal=float(spearmanr(x, xb).statistic),
                     spearman_vs_circuit_heads=float(spearmanr(x, xn).statistic),
                     spearman_base_split_half=st[r]["split_half_spearman"][0],
                     ranks_of_head_sets_top4=[int(rk[i]) for i in top4],
                     head_sets_top4=[f"L{i // H}h{i % H}" for i in top4],
                     ranks_of_base_gcal_top4=[int(rk[i]) for i in top4b],
                     own_top4=[f"L{i // H}h{i % H} {x[i]:+.2f}" for i in own4],
                     top12_overlap=len(set(np.argsort(-np.abs(x))[:12]) & set(np.argsort(-np.abs(xb))[:12])) / 12)
        q = c2[r]
        print(f"2. {r}: Spearman vs base (g_cal run) {q['spearman_vs_base_gcal']:.2f}, vs circuit_heads.npz "
              f"{q['spearman_vs_circuit_heads']:.2f} (base split-half {q['spearman_base_split_half']:.2f}); "
              f"head_sets top4 {q['head_sets_top4']} rank {q['ranks_of_head_sets_top4']}; "
              f"top-12 overlap {q['top12_overlap']:.0%}; own top4 {q['own_top4']}")
    res["heads"] = c2

    # 3
    c3 = {}
    for k in (4, 12):
        top, rnd = f"top{k}_far", [f"rand{k}_far_{j}" for j in range(3)]
        if top not in ko:
            continue
        c3[top] = {m: dict(top=pct(ko, top, m), rand=[pct(ko, c, m) for c in rnd]) for m in ("far_dir", "wall_dir")}
        for m in ("far_dir", "wall_dir"):
            q = c3[top][m]
            print(f"3. zero {top}: {m} {q['top']:.0f}% (random same-layer {', '.join(f'{v:.0f}' for v in q['rand'])}%)")
    res["knockout_heads"] = c3

    # 4
    c4 = {}
    for kind in ("ball_out", "cur_past", "cur_ball", "cur_wall", "cur_far"):
        c = f"{kind}@all"
        if c in ko:
            c4[kind] = {m: pct(ko, c, m) for m in ("far_dir", "wall_dir")}
            if c in kb:
                c4[kind].update({f"base_{m}": pct(kb, c, m) for m in ("far_dir", "wall_dir")})
            q = c4[kind]
            print(f"4. {kind:>8}@all: far {q['far_dir']:6.1f}%  wall {q['wall_dir']:6.1f}%" +
                  (f"   (base far {q['base_far_dir']:.1f}%, wall {q['base_wall_dir']:.1f}%)" if "base_far_dir" in q else ""))
    res["routes"] = c4
    out = gd / f"sets_compare{a.tag}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
