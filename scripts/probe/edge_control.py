"""Control for hidden_contrast.py: is the wall-edge difference specific to the ball's lane, or are the wall's
edges in every row just as sensitive to the ball having been in the clip? 2.1 student, past-only context,
mid-hiding tubelet, ratio to the clip-wide level (median over non-lane rows).

    .venv/bin/python scripts/probe/edge_control.py out/features/vjepa2_1_vit_large_384_r384
"""
import json, pathlib, sys
import numpy as np, torch, torch.nn.functional as F
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric"), str(HERE.parents[1])]
from occlusion_dataset import OcclusionDataset, token_labels  # noqa: E402
from flag_heads import occluder_tokens  # noqa: E402

fd = pathlib.Path(sys.argv[1]); cfg = json.loads((fd / "config.json").read_text())
J = json.load(open(fd / "surprise/hidden_contrast.json"))["scenes"]
from src.hub import backbones  # noqa: E402
enc, _ = getattr(backbones, cfg["model"])(pretrained=True); enc = enc.cuda().eval(); D = enc.embed_dim
ds = OcclusionDataset(cfg["root"], res=cfg["res"]); id2i = {r["id"]: i for i, r in enumerate(ds.rows)}
out = []
for sc in J:
    s = ds[id2i[sc["id"]]]; tl = token_labels(s, 16, 2); Tt, G = tl["obj_mask"].shape[:2]; P = G * G
    occ = occluder_tokens(dict(occ_width=s["meta"]["occ_width"]), cfg["res"], G, Tt).view(Tt, G, G)[0]
    rows_w = torch.nonzero(occ.any(1))[:, 0].tolist(); w0, w1 = sc["wall"]
    x = {v: s["video"][v][None].cuda() for v in ("reappear", "empty")}
    row = sc["row"]; lane = list(range(max(row - 1, 0), row + 2)); right = sc["true_col"][-1] > sc["true_col"][0]
    en, ex = (w0, w1) if right else (w1, w0)
    other = [r for r in rows_w if abs(r - row) >= 3]  # the wall is ~6 rows tall: only its top row is clear of the ball
    for tau, t in (("mid", (sc["h0"] + sc["h1"]) // 2), ("late", sc["h1"])):
        ctx = torch.arange((t + 1) * P, device="cuda")[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            g = {v: F.layer_norm(enc(x[v], masks=[ctx]).float()[0, t * P:], (D,)) for v in x}
        d = (g["reappear"] - g["empty"]).abs().mean(-1).view(G, G).cpu().numpy()
        base = np.median(d[[r for r in range(G) if r not in lane]])
        f = lambda rows, c: float(d[np.ix_(rows, [max(c - 1, 0), c, min(c + 1, G - 1)])].mean() / base)
        out.append(dict(tau=tau, n_other=len(other), lane_entry=f(lane, en), lane_exit=f(lane, ex), lane_mid=f(lane, (w0 + w1) // 2),
                        other_entry=f(other, en) if other else np.nan, other_exit=f(other, ex) if other else np.nan,
                        other_mid=f(other, (w0 + w1) // 2) if other else np.nan))
    torch.cuda.empty_cache()
for tau in ("mid", "late"):
    R = [o for o in out if o["tau"] == tau]
    m = {k: np.nanmean([o[k] for o in R]) for k in R[0] if k not in ("tau", "n_other")}
    print(f"{tau}-hiding, {len(R)} scenes | ball's lane: entry {m['lane_entry']:.2f} exit {m['lane_exit']:.2f} wall middle {m['lane_mid']:.2f}"
          f" | other wall rows: entry {m['other_entry']:.2f} exit {m['other_exit']:.2f} middle {m['other_mid']:.2f}")
(fd / "surprise/edge_control.json").write_text(json.dumps(out))
