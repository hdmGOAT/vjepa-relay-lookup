"""Is the reveal swing a function of how recently a ball was seen, whatever happened to it?

From reveal_surprise.py's output (the _null run has vanish1, vanish2 and null1), per scene and pair:
    swing   = mean dS over rel +2..+10 - mean over the pre window (rel -4..0, where available), x1e3
    post    = mean dS over rel +2..+10
    recency = frames from the last frame the extra ball is visible (before the switch) to the reveal frame
    seen    = frames the extra ball is visible before the switch
Pools vanish1 (ball vanished: impossible) and null1 (ball left visibly: possible); if one line in recency fits
both, the swing tracks how recently a ball was seen, not whether its absence is impossible. Least squares
    swing ~ b0 + b1 * recency + b2 * [null]   (b2 = what remains of the null/vanish difference)

    .venv/bin/python scripts/probe/recency.py out/reveal_v1 --model vjepa2_vit_large
"""
import argparse
import json
import pathlib

import numpy as np

EXTRA = dict(vanish1=("gone1", 0), null1=("exit1", 0), vanish2=("gone2_1", 1))  # clip, index of the extra ball


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--tag", default="_null")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    rows = json.loads((root / f"reveal_surprise_{a.model}{a.tag}.json").read_text())
    pts = []
    for r in rows:
        d = root / "scenes" / r["scene"]
        rel = {int(k): v for k, v in r["rel"].items()}
        for pr, (clip, bi) in EXTRA.items():
            m = d / clip / "meta.json"
            if not m.exists():
                continue
            meta = json.loads(m.read_text())
            p = meta["params"]
            vis = meta["balls"][bi]["visible_px"][: p["switch"] - 1]
            fr = [f + 1 for f, v in enumerate(vis) if v > 0]
            if not fr:
                continue
            key = f"{pr}_all"
            pre = [rel[k][key] for k in range(-4, 1) if k in rel and key in rel[k]]
            post = [rel[k][key] for k in range(2, 11) if k in rel and key in rel[k]]
            if not post:
                continue
            pts.append(dict(scene=r["scene"], pair=pr, recency=p["reveal"] - fr[-1], seen=len(fr),
                            post=1e3 * np.mean(post), swing=1e3 * (np.mean(post) - np.mean(pre)) if pre else np.nan,
                            pre=1e3 * np.mean(pre) if pre else np.nan))
    print(f"{a.model}: per pair, mean (range) of recency (frames, last seen -> reveal), frames seen, pre, post, swing (x1e3)")
    for pr in EXTRA:
        P = [q for q in pts if q["pair"] == pr]
        if not P:
            continue
        f = lambda k: np.array([q[k] for q in P])
        print(f"  {pr:>8} n={len(P):2d}  recency {f('recency').mean():5.1f} ({f('recency').min()}-{f('recency').max()})  "
              f"seen {f('seen').mean():5.1f}  pre {np.nanmean(f('pre')):+7.2f}  post {f('post').mean():+7.2f}  swing {np.nanmean(f('swing')):+7.2f}")
    for y in ("post", "swing"):
        P = [q for q in pts if q["pair"] in ("vanish1", "null1") and np.isfinite(q[y])]
        Y = np.array([q[y] for q in P])
        rec = np.array([q["recency"] for q in P], float)
        nul = np.array([q["pair"] == "null1" for q in P], float)
        print(f"\n  {y}, vanish1 + null1 pooled (n={len(P)}):")
        for name, X in (("recency only", np.c_[np.ones_like(rec), rec]), ("null only", np.c_[np.ones_like(rec), nul]),
                        ("recency + null", np.c_[np.ones_like(rec), rec, nul])):
            b, *_ = np.linalg.lstsq(X, Y, rcond=None)
            res = Y - X @ b
            r2 = 1 - res.var() / Y.var()
            se = np.sqrt(np.diag(res.var() * len(Y) / (len(Y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
            terms = ["b0"] + (["recency"] if name != "null only" else []) + (["null"] if "null" in name else [])
            print(f"    {name:>15}: R2 {r2:.2f}  " + "  ".join(f"{t} {v:+.2f}±{s:.2f}" for t, v, s in zip(terms, b, se)))
        for pr in ("vanish1", "null1"):
            m = [q["pair"] == pr for q in P]
            if sum(m) > 2:
                print(f"    within {pr}: corr(recency, {y}) {np.corrcoef(rec[m], Y[m])[0, 1]:+.2f}")
    (root / f"recency_{a.model}.json").write_text(json.dumps(pts))


if __name__ == "__main__":
    main()
