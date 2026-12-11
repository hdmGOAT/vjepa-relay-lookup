"""Past-only memory circuit, run identically on V-JEPA 2 and V-JEPA 2.1 (symmetric version of flag_circuit_past.py).

Pair: vanish vs empty (occlusion set), pixel-identical once the ball is fully hidden. Context = tubelets <= t,
t = hidden tubelets after the ball's last visible pixels (--n_t per scene). Two readouts at the current tubelet t,
recorded in the same passes:
    far    tokens >= 2 patches from the ball's path, direction g = mean final-layer global vector (gcd/vectors.pt)
           -- V-JEPA 2's clip-wide flag
    wall   the occluder's tokens, direction w = mean unit final-layer difference at the wall tokens, calibrated on
           --n_cal scenes disjoint from the analysed ones -- V-JEPA 2.1's occluder mark
1. Attribution (exact residual sum): per layer attention / MLP write . direction at the readout, and per head.
2. Knockouts (attention masks over the context tokens, identical in both runs), by band of layers:
       ball_out  nobody reads ball tokens           -> must be exactly 0 at all layers (sanity)
       cur_ball  tubelet-t tokens may not read ball tokens
       cur_past  tubelet-t tokens may not read earlier tubelets -> must be 0 at all layers (sanity)
       cur_wall  tubelet-t tokens may not read the wall box in earlier tubelets
       cur_far   tubelet-t tokens may not read far tokens of earlier tubelets
   Readout: d.dir and ||d|| at both readouts, final layer.
V-JEPA 2.1's RoPEAttention takes no attn_mask: for masked layers the mask is injected into its
scaled_dot_product_attention call (same semantics, True = may attend).

    .venv/bin/python scripts/probe/circuit_sym.py out/features/vjepa2_vit_large_r256 --n 12
    .venv/bin/python scripts/probe/circuit_sym.py out/features/vjepa2_1_vit_large_384_r384 --n 12

Head-ranking stability (scripts/probe/head_stability.py reads the npz):
    circuit_sym.py FD --n 150 --attr_only            # attribution only (60 scenes qualify), per-(scene, t) head writes -> gcd/circuit_heads.npz
    head_stability.py FD                              # bootstrap / split-half, head sets -> gcd/head_sets.json
    circuit_sym.py FD --n 20 --skip 40 --ablate       # zero the head sets on held-out scenes -> gcd/head_ablation.json
Ablation zeroes the selected heads' outputs (input of attn.proj) at every token, on vanish and empty alike.
"""
import argparse
import json
import pathlib
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from extract import load_encoder  # noqa: E402
from flag_heads import occluder_tokens  # noqa: E402
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

READS = ("far", "wall")


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


class SymProbe:
    """Per block: attention / MLP / residual writes projected on a direction at each readout's tokens, per-head
    attention contributions, final residual; optional attention masks per layer (both model families)."""

    def __init__(self, enc, dirs):
        self.dirs, self.masks, self.rec, self.idx = dirs, {}, None, {}
        self.reads = tuple(dirs)  # readout names; READS ("far", "wall") in this script, any names elsewhere
        self.cur_mask = None
        self.ablate = {}  # layer -> list of heads zeroed at the input of attn.proj
        H = enc.blocks[0].attn.num_heads
        D = enc.embed_dim
        self.H, self.hd = H, D // H
        for l, b in enumerate(enc.blocks):
            a = b.attn
            orig = a.forward
            is21 = type(a).__name__ == "RoPEAttention" and "attn_mask" not in orig.__code__.co_varnames
            if is21:
                mod = sys.modules[type(a).__module__]
                realF = getattr(mod, "_realF", mod.F)
                mod._realF = realF
                probe = self

                def sdpa(q, k, v, *args, _r=realF, **kw):
                    if probe.cur_mask is not None:
                        kw["attn_mask"] = probe.cur_mask
                    return _r.scaled_dot_product_attention(q, k, v, *args, **kw)
                shim = types.SimpleNamespace(**{n: getattr(realF, n) for n in dir(realF) if not n.startswith("__")})
                shim.scaled_dot_product_attention = sdpa
                mod.F = shim

                def fwd(x, *args, _o=orig, _l=l, **kw):
                    self.cur_mask = self.masks.get(_l)
                    try:
                        return _o(x, *args, **kw)
                    finally:
                        self.cur_mask = None
            else:
                def fwd(x, mask=None, attn_mask=None, _o=orig, _l=l, **kw):
                    m = self.masks.get(_l)
                    return _o(x, mask=mask, attn_mask=m if m is not None else attn_mask, **kw)
            a.forward = fwd
            W = {r: (a.proj.weight.T.float() @ dirs[r]).view(H, self.hd) for r in self.reads}
            a.proj.register_forward_pre_hook(lambda m, i, _l=l, _W=W: self._head(_l, i[0], _W))
            a.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "attn", o))
            b.mlp.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "mlp", o))
            b.register_forward_hook(lambda m, i, o, _l=l: self._put(_l, "res", o))
        enc.patch_embed.register_forward_hook(lambda m, i, o: self._put(-1, "res", o))

    def _head(self, l, x, W):
        hs = self.ablate.get(l)
        if hs:
            x = x.clone()
            xv = x.view(*x.shape[:-1], self.H, self.hd)
            xv[..., hs, :] = 0
        if self.rec is None:
            return (x,) if hs else None
        for r in self.reads:
            ix = self.idx[r]
            if len(ix) == 0:
                continue
            o = x[0, ix].float().view(len(ix), self.H, self.hd)
            self.rec[("head", r, l)] = (o * W[r][None]).sum(-1).mean(0)  # (H,)
        return (x,) if hs else None

    def _put(self, l, kind, o):
        if self.rec is None:
            return
        o = o[0] if isinstance(o, tuple) else o
        if kind == "res" and l == self.last:
            self.rec["res_last"] = o[0].detach()
        for r in self.reads:
            ix = self.idx[r]
            if len(ix):
                self.rec[(kind, r, l)] = float((o[0, ix].float() @ self.dirs[r]).mean())


def scenes(ds, metas, id2i, order, cfg, n_t):
    """Yield per scene: videos, token sets, chosen hidden tubelets (as in flag_circuit_past.py)."""
    for si in order:
        s = ds[id2i[metas[si]["id"]]]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        x = {v: s["video"][v][None].cuda() for v in ("vanish", "empty")}
        dpx = (x["vanish"][0] - x["empty"][0]).abs().amax(0)
        om = (dpx.view(Tt, 2, G, 16, G, 16).amax((1, 3, 5)) > 1e-6).cpu()
        last_vis = max([t for t in range(Tt) if om[t].any()] or [-1])
        hid = [t for t in range(Tt) if bool(tl["hidden"][t]) and t > last_vis + 1]
        if len(hid) < n_t:
            continue
        ts = [hid[int(round(i))] for i in np.linspace(0, len(hid) - 1, n_t)]
        om_t = tl["obj_mask"] if torch.is_tensor(tl["obj_mask"]) else torch.from_numpy(np.asarray(tl["obj_mask"]))
        path = F.max_pool2d((om.any(0) | om_t.bool().any(0).cpu())[None, None].float(), 5, stride=1, padding=2)[0, 0] > 0
        wall2 = occluder_tokens(dict(occ_width=s["meta"]["params"]["occ_width"]) if "params" in s["meta"] else s["meta"],
                                cfg["res"], G, 1).view(G, G)
        yield metas[si]["id"], x, om, path, wall2, ts, last_vis, G


def tokens(t, G, om, path, wall2):
    P = G * G
    N = (t + 1) * P
    tub = torch.arange(N) // P
    cur, past = tub == t, tub < t
    ball = om[: t + 1].flatten()
    far = (~path).flatten().repeat(t + 1)
    wall = wall2.flatten().repeat(t + 1)
    return dict(N=N, cur=cur, past=past, ball=ball, far=far, wall=wall,
                far_i=torch.nonzero(far & cur)[:, 0].cuda(), wall_i=torch.nonzero(wall & cur)[:, 0].cuda())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n_cal", type=int, default=8)
    ap.add_argument("--n_t", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attr_only", action="store_true", help="skip knockouts; save per-(scene, t) head writes")
    ap.add_argument("--skip", type=int, default=0, help="skip the first SKIP analysable scenes (held-out ablation set)")
    ap.add_argument("--ablate", action="store_true", help="zero the head sets of gcd/SETS_FILE")
    ap.add_argument("--sets_file", default="head_sets.json", help="head-set file in gcd/ for --ablate")
    ap.add_argument("--all_scenes", action="store_true",
                    help="draw scenes from the whole dataset index (same order for every model) instead of the "
                         "scenes this model's vectors.pt covers")
    ap.add_argument("--g_cal", action="store_true",
                    help="calibrate g like w, on the calibration scenes: past-only vanish - empty at the far tokens of "
                         "the hidden moments (needed for models without vectors.pt, e.g. the 2.1 ViT-G)")
    ap.add_argument("--routes_only", action="store_true",
                    help="knockouts at all layers only (ball_out, cur_past sanity; cur_ball, cur_wall, cur_far)")
    ap.add_argument("--set", default=None,  # two_wall | reveal | multi | f_<factor set>
                    help="run on another controlled set (pair_sets.py) instead of the occlusion set")
    ap.add_argument("--dirs_from", default=None, help="g, w from this circuit_sym_dirs*.pt (required with --set)")
    ap.add_argument("--head_sets_from", default=None,
                    help="head_sets.json of the base set: adds its far-ranked top / random sets as conditions")
    ap.add_argument("--tag", default="", help="suffix for the output files (circuit_sym<tag>.json, _dirs<tag>.pt)")
    args = ap.parse_args()
    fd = pathlib.Path(args.feat_dir)
    cfg = json.loads((fd / "config.json").read_text())
    vp = fd / "gcd" / "vectors.pt"
    V = torch.load(vp, weights_only=False) if vp.exists() else None
    metas = V["meta"] if V is not None else None
    g_vec = unit(unit(V["glob"][:, -1]).mean(0)).cuda() if V is not None else None  # full-clip reappear - empty
    g = g_vec
    if cfg["model"] == "vjepa2_1_vitG_teacher":  # 2.1 ViT-G target (EMA) encoder, fp16 (teacher.py)
        from teacher import load_teacher
        enc = load_teacher().eval()
    else:
        enc = load_encoder(cfg["model"]).cuda()
    nL = len(enc.blocks)
    ds = OcclusionDataset(cfg["root"], res=cfg["res"])
    id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
    if args.all_scenes:
        metas = ds.rows  # rows carry "id"
    rng = np.random.default_rng(args.seed)
    order = list(rng.permutation(len(metas)))
    ac = torch.autocast("cuda", dtype=torch.float16)

    if args.set:  # another controlled set, read along the base set's directions (no calibration here)
        import pair_sets
        D_ = torch.load(args.dirs_from)
        g, w, cal_ids = D_["g"].cuda().float(), D_["w"].cuda().float(), set()
        src = lambda: pair_sets.scenes(args.set, cfg["res"], args.n_t)  # noqa: E731
    else:
        # -- calibrate the wall direction on the LAST scenes of the order (disjoint from the analysed first ones)
        assert metas is not None, "no vectors.pt: use --all_scenes"
        assert g is not None or args.g_cal, "no vectors.pt: use --g_cal"
        cal_dirs, cal_g, cal_ids = [], [], set()
        for sid, x, om, path, wall2, ts, lv, G in scenes(ds, metas, id2i, order[::-1], cfg, args.n_t):
            for t in ts:
                tk = tokens(t, G, om, path, wall2)
                ctx = torch.arange(tk["N"], device="cuda")[None]
                with torch.no_grad(), ac:
                    hh = {v: enc(x[v], masks=[ctx])[0].float() for v in x}
                d = hh["vanish"] - hh["empty"]
                cal_dirs.append(unit(d[tk["wall_i"]].mean(0)))
                cal_g.append(unit(d[tk["far_i"]].mean(0)))
            cal_ids.add(int(sid))
            if len(cal_ids) >= args.n_cal:
                break
        w = unit(torch.stack(cal_dirs).mean(0))
        if args.g_cal:
            g = unit(torch.stack(cal_g).mean(0))
            if g_vec is not None:
                print(f"recalibrated g: cos(g_cal, g from vectors.pt) = {float(g @ g_vec):+.3f}", flush=True)
        print(f"wall direction from {len(cal_dirs)} (scene, t) pairs; cos(w, g) = {float(w @ g):+.3f}", flush=True)
        src = lambda: (q + ({},) for q in scenes(ds, metas, id2i, order, cfg, args.n_t))  # noqa: E731
    pr = SymProbe(enc, {"far": g, "wall": w})
    pr.last = nL - 1
    k3 = nL // 3  # thirds of the depth (0-7 / 8-15 / 16-23 for 24 layers)
    bands = {"all": range(nL), **{f"{i * k3}-{(i + 1) * k3 - 1}": range(i * k3, (i + 1) * k3) for i in range(3)}}
    kinds = ("ball_out", "cur_ball", "cur_past", "cur_wall", "cur_far")
    conds = ["none"] + [f"{k}@{b}" for k in kinds for b in bands]
    if args.routes_only:
        conds = ["none"] + [f"{k}@all" for k in kinds]
    if args.attr_only:
        conds = ["none"]
    hsets = {}
    if args.ablate:
        hsets = json.loads((fd / "gcd" / args.sets_file).read_text())["sets"]
        conds = ["none"] + list(hsets)
    if args.head_sets_from:
        hsets = {k: v for k, v in json.loads(pathlib.Path(args.head_sets_from).read_text())["sets"].items()
                 if k.endswith("_far") or "_far_" in k}
        conds = conds + list(hsets)
    per = []  # (scene, t) rows of head diffs, for the stability analysis
    skipped = 0
    attr = {v: [] for v in ("vanish", "empty")}
    ko = {c: [] for c in conds}
    used = set()
    t0, done = time.time(), 0
    for sid, x, om, path, wall2, ts, lv, G, extra in src():
        if done >= args.n:
            break
        if not args.set and int(sid) in cal_ids:  # the wall direction was calibrated on these
            continue
        if skipped < args.skip:
            skipped += 1
            continue
        for t in ts:
            tk = tokens(t, G, om, path, wall2)
            ctx = torch.arange(tk["N"], device="cuda")[None]
            cur, past, ball, far, wall = tk["cur"], tk["past"], tk["ball"], tk["far"], tk["wall"]

            def run(v, layers=(), kind=None, heads=None):
                M = {"ball_out": lambda: ~(~ball[:, None] & ball[None, :]),
                     "cur_ball": lambda: ~(cur[:, None] & ball[None, :]),
                     "cur_past": lambda: ~(cur[:, None] & past[None, :]),
                     "cur_wall": lambda: ~(cur[:, None] & (past & wall)[None, :]),
                     "cur_far": lambda: ~(cur[:, None] & (past & far)[None, :])}.get(kind, lambda: None)()
                M = M.cuda()[None, None] if M is not None else None  # one copy shared by all masked layers
                pr.masks = {l: M for l in layers} if M is not None else {}
                pr.ablate = {}
                for l, h in heads or ():
                    pr.ablate.setdefault(int(l), []).append(int(h))
                pr.rec, pr.idx = {}, {"far": tk["far_i"], "wall": tk["wall_i"]}
                with torch.no_grad(), ac:
                    enc(x[v], masks=[ctx])
                rec = pr.rec
                pr.rec, pr.masks, pr.ablate = None, {}, {}
                return rec

            R = {v: run(v) for v in ("vanish", "empty")}
            for v in R:
                rec = R[v]
                attr[v].append({r: dict(emb=rec[("res", r, -1)],
                                        attn=[rec[("attn", r, l)] for l in range(nL)],
                                        mlp=[rec[("mlp", r, l)] for l in range(nL)],
                                        head=torch.stack([rec[("head", r, l)] for l in range(nL)]).cpu().numpy(),
                                        res=[rec[("res", r, l)] for l in range(nL)]) for r in READS})
            per.append(dict(scene=sid if args.set else int(sid), t=int(t), t_after_hide=int(t - lv),
                            head={r: (torch.stack([R["vanish"][("head", r, l)] - R["empty"][("head", r, l)]
                                                   for l in range(nL)])).cpu().numpy() for r in READS},
                            res={r: R["vanish"][("res", r, nL - 1)] - R["empty"][("res", r, nL - 1)] for r in READS}))
            for c in conds:
                if c == "none":
                    hv, he = R["vanish"]["res_last"], R["empty"]["res_last"]
                elif c in hsets:
                    hv = run("vanish", heads=hsets[c])["res_last"]
                    he = run("empty", heads=hsets[c])["res_last"]
                else:
                    kind, b = c.split("@")
                    hv = run("vanish", bands[b], kind)["res_last"]
                    he = run("empty", bands[b], kind)["res_last"]
                d = (hv - he).float()
                fi, wi = tk["far_i"], tk["wall_i"]
                xo = {}
                if c == "none":  # does the scene's own memory point along the base directions?
                    xo.update(cos_far=float(unit(d[fi].mean(0)) @ g), cos_wall=float(unit(d[wi].mean(0)) @ w))
                if "wall_other" in extra:  # an occluder the ball never went behind
                    oi = torch.nonzero(extra["wall_other"].flatten())[:, 0].cuda() + t * G * G
                    xo.update(wall_other_dir=float((d[oi] @ w).mean()))
                ko[c].append(dict(far_dir=float((d[fi] @ g).mean()), far_norm=float(d[fi].norm(dim=-1).mean()),
                                  wall_dir=float((d[wi] @ w).mean()), wall_norm=float(d[wi].norm(dim=-1).mean()),
                                  t_after_hide=int(t - lv), **xo))
            del R
        done += 1
        used.add(sid if args.set else int(sid))
        torch.cuda.empty_cache()
        print(f"scene {done}/{args.n} id {sid} hidden tubelets {ts} ({(time.time() - t0) / done:.0f}s/scene)", flush=True)

    if args.attr_only or args.ablate:
        if args.attr_only:
            np.savez(fd / "gcd" / "circuit_heads.npz", scene=np.array([q["scene"] for q in per]),
                     t=np.array([q["t"] for q in per]), t_after_hide=np.array([q["t_after_hide"] for q in per]),
                     **{f"head_{r}": np.stack([q["head"][r] for q in per]) for r in READS},
                     **{f"res_{r}": np.array([q["res"][r] for q in per]) for r in READS},
                     cal=np.array(sorted(cal_ids)), cos_wg=float(w @ g))
            print(f"-> {fd / 'gcd' / 'circuit_heads.npz'} ({len(per)} rows, {len(used)} scenes)")
        else:
            base = {k: np.nanmean([q[k] for q in ko["none"]]) for k in ("far_dir", "wall_dir")}
            for c in conds:
                print(f"{c:>18} | " + "  ".join(f"{k} {np.nanmean([q[k] for q in ko[c]]) / base[k]:6.0%}" for k in base))
            (fd / "gcd" / f"head_ablation{args.tag}.json").write_text(json.dumps(dict(model=cfg["model"], scenes=sorted(used),
                                                                           sets=hsets, knockout=ko), indent=1))
            print(f"-> {fd / 'gcd' / f'head_ablation{args.tag}.json'}")
        return
    A = {r: {k: np.mean([np.asarray(a[r][k]) for a in attr["vanish"]], 0) - np.mean([np.asarray(a[r][k]) for a in attr["empty"]], 0)
             for k in ("emb", "attn", "mlp", "head", "res")} for r in READS}
    base = {k: np.nanmean([q[k] for q in ko["none"]]) for k in ("far_dir", "far_norm", "wall_dir", "wall_norm")}
    for r in READS:
        a = A[r]
        print(f"\n[{cfg['model']}] readout {r}: final d.dir = {a['res'][-1]:.2f} (embedding {a['emb']:+.2f}, must be 0)")
        print(f"{'layer':>5} | attn write  mlp write | cumulative")
        for l in range(nL):
            print(f"{l:5d} | {a['attn'][l]:+10.2f} {a['mlp'][l]:+9.2f} | {a['res'][l]:+8.2f}")
        hd = a["head"]
        top = np.dstack(np.unravel_index(np.argsort(-np.abs(hd).ravel()), hd.shape))[0][:12]
        print("top heads: " + ", ".join(f"L{l}h{h} {hd[l, h]:+.2f}" for l, h in top))
    print("\nknockouts (same mask on vanish and empty), final layer, % of unmasked")
    print(f"{'condition':>14} | far d.g        far ||d||      wall d.w       wall ||d||")
    for c in conds:
        m = {k: np.nanmean([q[k] for q in ko[c]]) for k in base}
        print(f"{c:>14} | " + "  ".join(f"{m[k]:7.2f} ({m[k] / base[k]:5.0%})" for k in base))
    if args.set:
        np.savez(fd / "gcd" / f"circuit_heads{args.tag}.npz", scene=np.array([str(q["scene"]) for q in per]),
                 t=np.array([q["t"] for q in per]), **{f"head_{r}": np.stack([q["head"][r] for q in per]) for r in READS},
                 **{f"res_{r}": np.array([q["res"][r] for q in per]) for r in READS})
    out = fd / "gcd" / f"circuit_sym{args.tag}.json"
    out.write_text(json.dumps(dict(model=cfg["model"], scenes=sorted(used), calibration_scenes=sorted(cal_ids), cos_wg=float(w @ g),
                                   g_source="calibration (past-only vanish - empty, far tokens)" if args.g_cal else "vectors.pt",
                                   cos_gcal_gvec=float(g @ g_vec) if args.g_cal and g_vec is not None else None,
                                   attr={r: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in A[r].items()} for r in READS},
                                   knockout={c: ko[c] for c in conds}), indent=1))
    if not args.set:
        torch.save(dict(g=g.cpu(), w=w.cpu()), fd / "gcd" / f"circuit_sym_dirs{args.tag}.pt")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
