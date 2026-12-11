"""Past-only encoder features of fully hidden tubelets (occlusion_v1 'reappear' clips), for nonlinear probes.

For every fully hidden tubelet t of every scene: context = tubelets <= t (past-only, masks=[ctx]); keep the G x G
tokens of tubelet t at the final (normed) output and at block --mid (raw residual). Also per scene the same for the
last fully visible-ball tubelet before hiding (history baseline), and the 'empty' clip at the hidden tubelets
(presence sanity). Labels in 256-px units: x(t), entry x, exit x, direction, speed (px/frame), elapsed frames since
the last visible frame, distance travelled = (x(t) - x_in) * direction, progress = distance / (x_out - x_in) * dir.

    .venv/bin/python scripts/probe/hidden_feats.py --model vjepa2_vit_large --res 256 --mid 12
    -> out/nonlin/<model>.pt
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from multi_flag import load_video  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vjepa2_vit_large")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--mid", type=int, default=12, help="1-based block index for the mid-layer readout")
    ap.add_argument("--root", default="out/occlusion_v1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from src.hub import backbones
    enc, _ = getattr(backbones, a.model)(pretrained=True)
    enc = enc.cuda().eval()
    cap = {}
    enc.blocks[a.mid - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("mid", (o[0] if isinstance(o, tuple) else o)))
    G = a.res // 16
    P = G * G
    feat_dir = REPO / "out" / "features" / "vjepa2_vit_large_r256"
    files = sorted(feat_dir.glob("[0-9][0-9][0-9][0-9].pt"))
    files = files[: a.limit] if a.limit else files
    F_last, F_mid, E_last, H_last, H_mid, lab = [], [], [], [], [], []
    t0 = time.time()

    def run(x, t):
        ctx = torch.arange((t + 1) * P, device="cuda")[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            z = enc(x, masks=[ctx])
        return z[0, t * P:(t + 1) * P].half().cpu(), cap["mid"][0, t * P:(t + 1) * P].half().cpu()

    for n, f in enumerate(files):
        d = torch.load(f, weights_only=False)
        meta, fl, tl = d["meta"], d["frame_labels"], d["labels"]
        sd = pathlib.Path(meta["dir"])
        hid_f = fl["hidden"].numpy().astype(bool)
        hid_t = tl["hidden"].numpy().astype(bool)
        if not hid_t.any():
            continue
        f0, f1 = np.flatnonzero(hid_f)[[0, -1]]
        cx = fl["centre_px"][:, 0].numpy().astype(float)
        x_in, x_out = cx[f0 - 1], cx[f1 + 1]
        dirn = float(np.sign(x_out - x_in))
        speed = abs(x_out - x_in) / (f1 - f0 + 2)
        xr = load_video(sd / "reappear", a.res)[None].cuda()
        xe = load_video(sd / "empty", a.res)[None].cuda()
        ts = np.flatnonzero(hid_t)
        t_vis = int(ts[0]) - 1
        while t_vis >= 0 and hid_f[2 * t_vis: 2 * t_vis + 2].any():
            t_vis -= 1
        hl, hm = run(xr, t_vis)
        H_last.append(hl)
        H_mid.append(hm)
        for t in ts:
            zl, zm = run(xr, int(t))
            el, _ = run(xe, int(t))
            F_last.append(zl)
            F_mid.append(zm)
            E_last.append(el.float().mean(0).half())  # pooled only (RAM)
            xt = cx[2 * t: 2 * t + 2].mean()
            el_f = (2 * t + 0.5) - (f0 - 1)
            dist = (xt - x_in) * dirn
            lab.append(dict(scene=len(H_last) - 1, sid=int(meta["id"]), duration=int(meta["duration"]), t=int(t), x=xt, x_in=x_in,
                            x_out=x_out, direction=dirn, speed=speed, elapsed=el_f, dist=dist,
                            progress=dist / max(abs(x_out - x_in), 1e-6), t_vis=t_vis))
        print(f"{n + 1}/{len(files)} {sd.name} hidden tubelets {len(ts)} ({(time.time() - t0) / (n + 1):.1f}s/scene)",
              flush=True)
    keys = lab[0].keys()
    out = dict(model=a.model, res=a.res, mid=a.mid, G=G,
               last=torch.stack(F_last), mid_feats=torch.stack(F_mid), empty_pooled=torch.stack(E_last),
               hist_last=torch.stack(H_last), hist_mid=torch.stack(H_mid),
               labels={k: torch.tensor([r[k] for r in lab]) for k in keys})
    dst = REPO / "out" / "nonlin"
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst / f"{a.model}.pt")
    print(f"-> {dst / (a.model + '.pt')}  {len(lab)} hidden tubelets")


if __name__ == "__main__":
    main()
