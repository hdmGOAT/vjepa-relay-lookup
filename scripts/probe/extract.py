"""Extract per-layer V-JEPA encoder activations on the occlusion dataset, ball vs. no ball.

For every scene, all three variants (reappear / vanish / empty) go through the frozen encoder. We hook
the patch embedding (layer 0) and every transformer block's output (layers 1..L, the residual stream
before any final norm) and keep:

  feats      {variant: (L+1, n_sel, D) fp16}  activations at selected tokens
  sel        (n_sel,) flat token index (t, h, w order), with sel_kind 0 = on the ball's trajectory
             (dilated by --dilate patches, includes hidden frames), 1 = random background
  dnorm      {pair: (L+1, Tt, G, G) fp16}     ||h_a - h_b|| at every token, for the pairs
             reappear-empty, vanish-empty, reappear-vanish
  hnorm      (L+1, Tt, G, G) fp16              ||h_empty||, to put dnorm on a relative scale
  noise      (L+1,) fp32 (first scene only)    median ||h_empty(run1) - h_empty(run2)||: numerical floor

plus the token-grid labels (token_labels) and scene meta. One .pt file per scene, so the run can be
stopped and resumed (finished scenes are skipped).

    .venv/bin/python scripts/probe/extract.py --root out/occlusion_v1 --model vjepa2_1_vit_large_384
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "kubric"))
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402

PAIRS = (("reappear", "empty"), ("vanish", "empty"), ("reappear", "vanish"))
NATIVE_RES = {"vjepa2_1_vit_base_384": 384, "vjepa2_1_vit_large_384": 384, "vjepa2_vit_large": 256}


def load_encoder(name):
    from src.hub import backbones
    enc, _ = getattr(backbones, name)(pretrained=True)
    return enc.eval()


class Tap:
    """Forward hooks on patch_embed + each block; captures the residual stream per layer."""

    def __init__(self, enc):
        self.out, self.hs = [], []
        self.hs.append(enc.patch_embed.register_forward_hook(lambda m, i, o: self.out.append(o)))
        for b in enc.blocks:
            self.hs.append(b.register_forward_hook(
                lambda m, i, o: self.out.append(o[0] if isinstance(o, tuple) else o)))

    def run(self, enc, x):
        self.out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            enc(x)
        return torch.stack([o[0] for o in self.out]).half()  # (L+1, N, D)


def diff_norm(a, b):
    """||a - b|| per token, one layer at a time in fp32 (keeps GPU memory flat)."""
    return torch.stack([(x.float() - y.float()).norm(dim=-1) for x, y in zip(a, b)])


def select_tokens(tl, n_bg, dilate, rng):
    m = tl["obj_mask"].float()  # (Tt, G, G), trajectory disc, ignores occlusion
    if dilate:
        k = 2 * dilate + 1
        m = F.max_pool2d(m[:, None], k, stride=1, padding=dilate)[:, 0]
    traj = torch.nonzero(m.flatten() > 0)[:, 0]
    rest = torch.nonzero(m.flatten() == 0)[:, 0].numpy()
    bg = torch.from_numpy(np.sort(rng.choice(rest, size=min(n_bg, len(rest)), replace=False)))
    sel = torch.cat([traj, bg])
    kind = torch.cat([torch.zeros(len(traj), dtype=torch.uint8), torch.ones(len(bg), dtype=torch.uint8)])
    return sel, kind, m.bool()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "out" / "occlusion_v1"))
    ap.add_argument("--model", default="vjepa2_1_vit_large_384")
    ap.add_argument("--res", type=int, default=None, help="default: the model's native resolution")
    ap.add_argument("--out", default=None, help="default: out/features/<model>_r<res>")
    ap.add_argument("--n_bg", type=int, default=256)
    ap.add_argument("--dilate", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    res = args.res or NATIVE_RES[args.model]
    out = pathlib.Path(args.out or REPO / "out" / "features" / f"{args.model}_r{res}")
    out.mkdir(parents=True, exist_ok=True)
    ds = OcclusionDataset(args.root, res=res)
    enc = load_encoder(args.model).cuda()
    tap = Tap(enc)
    (out / "config.json").write_text(json.dumps(dict(vars(args), res=res, n_layers=len(enc.blocks),
                                                    embed_dim=enc.embed_dim, pairs=PAIRS), indent=1))
    todo = [i for i in range(len(ds)) if not (out / f"{ds.rows[i]['id']:04d}.pt").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(ds)} scenes ready, {len(todo)} to extract -> {out}", flush=True)

    for k, i in enumerate(todo):
        t0 = time.time()
        s = ds[i]
        sid = s["meta"]["id"]
        tl = token_labels(s, patch=16, tubelet=2)
        Tt, G = tl["obj_mask"].shape[:2]
        sel, kind, traj_mask = select_tokens(tl, args.n_bg, args.dilate, np.random.default_rng(sid))
        H = {v: tap.run(enc, s["video"][v][None].cuda()) for v in ("empty", "reappear", "vanish")}
        rec = dict(sel=sel, sel_kind=kind, traj_mask=traj_mask,
                   feats={v: h[:, sel.cuda()].cpu() for v, h in H.items()},
                   hnorm=torch.stack([x.float().norm(dim=-1) for x in H["empty"]]).view(-1, Tt, G, G).half().cpu(),
                   dnorm={f"{a}-{b}": diff_norm(H[a], H[b]).view(-1, Tt, G, G).half().cpu() for a, b in PAIRS},
                   labels={k2: v2 for k2, v2 in tl.items()}, frame_labels=s["labels"], meta=s["meta"])
        if k == 0:  # numerical floor: the same input twice
            h2 = tap.run(enc, s["video"]["empty"][None].cuda())
            rec["noise"] = diff_norm(h2, H["empty"]).median(dim=1).values.cpu()
            print("noise floor per layer:", rec["noise"].numpy().round(4).tolist(), flush=True)
        tmp = out / f"{sid:04d}.pt.tmp"
        torch.save(rec, tmp)
        tmp.rename(out / f"{sid:04d}.pt")
        del H
        print(f"[{k + 1}/{len(todo)}] scene {sid:04d} D={s['meta']['duration']} "
              f"sel={len(sel)} ({int((kind == 0).sum())} traj) {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
