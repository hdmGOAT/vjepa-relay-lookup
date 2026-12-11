"""CPU checks on the saved nonlinear-probe features (out/nonlin/<model>.pt, past-only, fully hidden tubelets).

Ridge on mean-pooled tokens, 5-fold CV grouped by scene, alpha chosen by inner CV (RidgeCV).
Feature sets: reappear (final layer), empty clip (same scene, no ball), memory (reappear - empty).
Targets:
    speed, elapsed, dist                   as in nonlinear_probe.py
    speed | duration bin                   speed minus its duration-bin mean (is it more than knowing the scene type?)
    elapsed | t                            elapsed beyond absolute clip time
    dist | duration bin                    distance minus its duration-bin mean
Baseline: the duration-bin one-hot alone (and clip time t) predicting each raw target.

    .venv/bin/python scripts/probe/nonlin_ctrl.py out/nonlin/vjepa2_vit_large.pt out/nonlin/vjepa2_1_vit_large_384.pt
"""
import sys

import numpy as np
import torch
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cv(X, y, g, ridge=True):
    p = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, groups=g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        m = RidgeCV(alphas=np.logspace(-1, 5, 13)) if ridge else LinearRegression()
        m.fit((X[tr] - mu) / sd, y[tr])
        p[te] = m.predict((X[te] - mu) / sd)
    return r2(y, p)


def resid(y, bins):
    out = y.copy()
    for b in np.unique(bins):
        out[bins == b] -= y[bins == b].mean()
    return out


for f in sys.argv[1:]:
    D = torch.load(f, mmap=True, weights_only=False)
    L = {k: np.asarray(v, float) for k, v in D["labels"].items()}
    g = L["scene"]
    last = D["last"]
    R = np.concatenate([last[i:i + 64].float().mean(1).numpy() for i in range(0, len(last), 64)])
    E = D["empty_pooled"].float().numpy()
    feats = {"reappear": R, "empty": E, "memory": R - E}
    dur = L["duration"]
    onehot = (dur[:, None] == np.unique(dur)[None]).astype(float)
    tgt = {"speed": L["speed"], "elapsed": L["elapsed"], "dist": L["dist"],
           "speed | dur bin": resid(L["speed"], dur), "dist | dur bin": resid(L["dist"], dur),
           "elapsed | t": L["elapsed"] - LinearRegression().fit(L["t"][:, None], L["elapsed"]).predict(L["t"][:, None])}
    print(f"\n## {D['model']} (n = {len(g)} tubelets, {len(np.unique(g))} scenes, {len(np.unique(dur))} duration bins; "
          f"corr(speed, duration) = {np.corrcoef(L['speed'], dur)[0, 1]:+.2f})")
    print("| target | var kept | dur-bin one-hot | " + " | ".join(feats) + " |")
    print("|---|---|---|" + "---|" * len(feats))
    for tn, y in tgt.items():
        kept = y.var() / tgt[tn.split(" |")[0]].var()
        base = cv(np.c_[onehot, L["t"]], y, g, ridge=False)
        row = [f"{cv(X, y, g):+.3f}" for X in feats.values()]
        print(f"| {tn} | {kept:.0%} | {base:+.3f} | " + " | ".join(row) + " |", flush=True)
