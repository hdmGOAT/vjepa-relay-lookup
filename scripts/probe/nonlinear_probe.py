"""Linear vs nonlinear probes for where a hidden ball is (past-only features from hidden_feats.py).

Targets (fully hidden tubelets of occlusion_v1 'reappear'): dist = distance travelled since the last visible frame
(256-px units, along the motion), progress (dist / hidden span), speed, elapsed (the clock), direction.
Baselines for dist: stays-put (predict 0), clock (dist ~ a * elapsed, fit on train), oracle (speed * elapsed),
history (MLP on the last-visible tubelet's pooled features + elapsed).
Probes on the hidden tubelet's tokens, final and mid layer:
    ridge_pool   ridge on mean-pooled tokens
    mlp_pool     2 x 512 GELU MLP on mean-pooled tokens
    ridge_grid   linear on the full token grid (kernel ridge, linear kernel)
    attn         attentive probe: D -> 128 projection + learned position embedding, 1 query, 4 heads, MLP
Control (selectivity): dist permuted among samples with the same elapsed frame count (keeps the clock, destroys
speed and position); probes re-trained on it. 5-fold cross-validation grouped by scene; R^2 on held-out folds.
Presence sanity: logistic on pooled reappear vs empty features at the same tubelets.

    .venv/bin/python scripts/probe/nonlinear_probe.py out/nonlin/vjepa2_vit_large.pt
"""
import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold

dev = "cuda"


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def split_val(groups, tr, frac=0.15, seed=0):
    g = np.unique(groups[tr])
    rng = np.random.default_rng(seed)
    v = set(rng.choice(g, max(1, int(len(g) * frac)), replace=False).tolist())
    m = np.array([groups[i] in v for i in tr])
    return tr[~m], tr[m]


def fit_torch(model, Xtr, ytr, Xva, yva, epochs=300, lr=1e-3, wd=1e-2, bs=64):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, state, bad = 1e9, None, 0
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = ((model(Xtr[b]).squeeze(-1) - ytr[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(((model(Xva).squeeze(-1) - yva) ** 2).mean())
        if vl < best - 1e-5:
            best, state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad > 30:
                break
    model.load_state_dict(state)
    return model


class MLP(nn.Module):
    def __init__(self, d, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)


class Attn(nn.Module):
    def __init__(self, D, P, k=128, heads=4):
        super().__init__()
        self.proj = nn.Linear(D, k)
        self.pos = nn.Parameter(torch.zeros(P, k))
        self.q = nn.Parameter(torch.randn(1, 1, k) * 0.02)
        self.att = nn.MultiheadAttention(k, heads, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.LayerNorm(k), nn.Linear(k, k), nn.GELU(), nn.Linear(k, 1))

    def forward(self, x):
        h = self.proj(x) + self.pos
        o, _ = self.att(self.q.expand(len(x), -1, -1), h, h)
        return self.head(o[:, 0])


def standardize(tr, *xs):
    mu, sd = tr.mean(0, keepdim=True), tr.std(0, keepdim=True) + 1e-4
    return [(x - mu) / sd for x in (tr,) + xs]


def run_probe(kind, X, y, groups, folds):
    """held-out predictions of probe `kind` on features X (N, P, D) fp16 cpu tensor."""
    pred = np.zeros(len(y))
    for k, (tr, te) in enumerate(folds):
        tr2, va = split_val(groups, tr, seed=k)
        yt = torch.tensor(y, dtype=torch.float32, device=dev)
        ym, ys = yt[tr2].mean(), yt[tr2].std() + 1e-6
        yn = (yt - ym) / ys
        if kind in ("ridge_pool", "mlp_pool"):
            Xp = X.float().mean(1).to(dev)
            a, b, c, d = standardize(Xp[tr2], Xp[va], Xp[te], Xp[tr])
            if kind == "ridge_pool":
                m = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(d.cpu().numpy(), y[tr])
                pred[te] = m.predict(c.cpu().numpy())
                continue
            torch.manual_seed(k)
            m = fit_torch(MLP(Xp.shape[1]).to(dev), a, yn[tr2], b, yn[va])
        elif kind == "ridge_grid":
            Xf = X.reshape(len(X), -1)
            mu = Xf[tr].float().mean(0)
            sd = Xf[tr].float().std(0) + 1e-4
            Z = torch.cat([((Xf[i:i + 64].float() - mu) / sd).to(dev).half() for i in range(0, len(Xf), 64)])
            K = torch.zeros(len(Z), len(Z), device=dev)
            for c0 in range(0, Z.shape[1], 32768):  # fp32 accumulation in column chunks
                zc = Z[:, c0:c0 + 32768].float()
                K += zc @ zc.T
            K /= Z.shape[1]
            Ktr, Kte = K[tr][:, tr], K[te][:, tr]
            ytr = torch.tensor(y[tr], dtype=torch.float32, device=dev)
            scale = float(Ktr.diagonal().mean())
            best = None
            for lam in np.logspace(-4, 1, 11) * scale:  # relative to the kernel scale; chosen on the inner val split
                i_tr = np.searchsorted(tr, tr2)
                i_va = np.searchsorted(tr, va)
                A = Ktr[i_tr][:, i_tr] + lam * torch.eye(len(i_tr), device=dev)
                al = torch.linalg.solve(A, ytr[i_tr] - ytr[i_tr].mean())
                pv = Ktr[i_va][:, i_tr] @ al + ytr[i_tr].mean()
                e = float(((pv - ytr[i_va]) ** 2).mean())
                if best is None or e < best[0]:
                    best = (e, lam)
            al = torch.linalg.solve(Ktr + best[1] * torch.eye(len(tr), device=dev), ytr - ytr.mean())
            pred[te] = (Kte @ al + ytr.mean()).cpu().numpy()
            del Z, K
            continue
        else:  # attn
            Xg = X.to(dev)
            mu = Xg[tr2].float().mean((0, 1))
            sd = Xg[tr2].float().std((0, 1)) + 1e-4
            norm = lambda idx: ((Xg[idx].float() - mu) / sd)  # noqa: E731
            torch.manual_seed(k)
            m = fit_torch(Attn(X.shape[2], X.shape[1]).to(dev), norm(tr2), yn[tr2], norm(va), yn[va],
                          epochs=200, lr=5e-4, wd=0.05)
            c = norm(te)
        m.eval()
        with torch.no_grad():
            pred[te] = (m(c).squeeze(-1) * ys + ym).cpu().numpy()
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feats")
    ap.add_argument("--probes", default="ridge_pool,mlp_pool,ridge_grid,attn")
    a = ap.parse_args()
    D = torch.load(a.feats, weights_only=False)
    L = {k: v.numpy() for k, v in D["labels"].items()}
    groups = L["scene"]
    folds = list(GroupKFold(5).split(np.zeros(len(groups)), groups=groups))
    rng = np.random.default_rng(0)
    # control labels: dist permuted within equal elapsed values (keeps the clock)
    ctrl = L["dist"].copy()
    for e in np.unique(L["elapsed"]):
        i = np.flatnonzero(L["elapsed"] == e)
        ctrl[i] = L["dist"][rng.permutation(i)]
    res = dict(model=D["model"], n=int(len(groups)), n_scenes=int(len(np.unique(groups))), baselines={}, probes={})
    y = L["dist"]
    # baselines
    p_clock = np.zeros(len(y))
    for tr, te in folds:
        a_ = (L["elapsed"][tr] @ y[tr]) / (L["elapsed"][tr] @ L["elapsed"][tr])
        p_clock[te] = a_ * L["elapsed"][te]
    res["baselines"] = dict(stays_put=float(r2(y, np.zeros_like(y))), clock=float(r2(y, p_clock)),
                            oracle=float(r2(y, L["speed"] * L["elapsed"])),
                            clock_on_ctrl=float(r2(ctrl, p_clock)))
    H = D["hist_last"].float().mean(1)[torch.from_numpy(groups).long()]  # (N, D) last-visible pooled
    Xh = torch.cat([H, torch.from_numpy(L["elapsed"]).float()[:, None].expand(-1, 32)], 1)[:, None]
    res["baselines"]["history_mlp"] = float(r2(y, run_probe("mlp_pool", Xh.half(), y, groups, folds)))
    # presence sanity
    Xr = D["last"].float().mean(1).numpy()
    Xe = D["empty_pooled"].float().numpy()
    Xc, yc, gc = np.concatenate([Xr, Xe]), np.r_[np.ones(len(Xr)), np.zeros(len(Xe))], np.r_[groups, groups]
    acc = []
    for tr, te in GroupKFold(5).split(Xc, groups=gc):
        mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-4
        m = LogisticRegression(C=0.5, max_iter=2000).fit((Xc[tr] - mu) / sd, yc[tr])
        acc.append(m.score((Xc[te] - mu) / sd, yc[te]))
    res["presence_acc_linear_pooled"] = float(np.mean(acc))
    print(json.dumps(res, indent=1), flush=True)
    for layer, X in (("last", D["last"]), (f"mid{D['mid']}", D["mid_feats"])):
        for kind in a.probes.split(","):
            out = {}
            for tname in ("dist", "progress", "speed", "elapsed"):
                out[tname] = float(r2(L[tname], run_probe(kind, X, L[tname], groups, folds)))
            out["dist_ctrl"] = float(r2(ctrl, run_probe(kind, X, ctrl, groups, folds)))
            res["probes"][f"{layer}/{kind}"] = out
            print(f"{layer:6s} {kind:11s} " + " ".join(f"{k} {v:+.3f}" for k, v in out.items()), flush=True)
            torch.cuda.empty_cache()
    dst = pathlib.Path(a.feats).with_suffix(".probe.json")
    dst.write_text(json.dumps(res, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
