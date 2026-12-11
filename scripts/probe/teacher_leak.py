"""How much of the hidden-ball trace in a full-clip (bidirectional) encoder comes from the future?

Reveal set (reveal_scene.py). In the tubelets after ball 0 is fully hidden and before the switch:
    stop1 vs gone1   pixel-identical up to the switch, differ only after it (the ball revealed or not)
                     -> any feature difference here comes from FUTURE frames:   leak = mean |f_stop1 - f_gone1|
    gone1 vs none    differ only before the ball hid (identical after it)
                     -> a feature difference here is memory of the PAST:       memory = mean |f_gone1 - f_none|
Per tubelet before the switch, on the wall's box (dilated 1 patch) and on all tokens, for:
    teacher   the cached ViT-G target encoder of V-JEPA 2.1 (full clip)
    full      the student encoder on the full clip, layer-normed (V-JEPA 2's training / probe targets)
    past      the student given tubelets <= t only (no future; leak must be exactly 0: a sanity check)

    .venv/bin/python scripts/probe/teacher_leak.py out/reveal_v1                       # teacher only (CPU)
    .venv/bin/python scripts/probe/teacher_leak.py out/reveal_v1 --model vjepa2_vit_large --res 256
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from flag_heads import occluder_tokens  # noqa: E402
from multi_flag import load_video  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
VS = ("none", "stop1", "gone1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--model", default=None, help="also the student (full clip and past-only); default: teacher only")
    ap.add_argument("--res", type=int, default=384)
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    enc = None
    if a.model:
        from src.hub import backbones
        enc, _ = getattr(backbones, a.model)(pretrained=True)
        enc = enc.cuda().eval()
    rows = []
    for d in scenes:
        meta = {v: json.loads((d / v / "meta.json").read_text()) for v in VS}
        p, n = meta["none"]["params"], meta["none"]["n_frames"]
        Tt = n // 2
        sw = p["switch"]
        vis = meta["stop1"]["balls"][0]["visible_px"][: sw - 1]
        last = max(f for f, v in enumerate(vis) if v > 0)  # 0-based last visible frame
        t_hid = last // 2 + 1
        ts = [t for t in range(t_hid, Tt) if 2 * t + 1 <= sw - 2]  # both frames (0-based 2t, 2t+1) before the switch
        if not ts:
            continue
        reps = {}
        if (root / "teacher" / d.name / "none.pt").exists() and (a.model is None or "2_1" in a.model):  # teacher grid = 384
            reps["teacher"] = {v: torch.load(root / "teacher" / d.name / f"{v}.pt").float() for v in VS}
        G = round(np.sqrt(next(iter(reps.values()))["none"].shape[0] / Tt)) if reps else a.res // 16
        if enc is not None:
            G = a.res // 16
            P = G * G
            x = {v: load_video(d / v, a.res)[None].cuda() for v in VS}
            D = enc.embed_dim
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                reps["full"] = {v: F.layer_norm(enc(x[v]).float()[0], (D,)).cpu() for v in VS}
                past = {v: torch.zeros(Tt * P, D) for v in VS}
                for t in ts:
                    ctx = torch.arange((t + 1) * P, device="cuda")[None]
                    for v in VS:
                        past[v][t * P:(t + 1) * P] = F.layer_norm(enc(x[v], masks=[ctx]).float()[0, t * P:], (D,)).cpu()
                reps["past"] = past
            # pixel check: stop1 == gone1 in these tubelets
            px = float((x["stop1"][0, :, 2 * ts[0]: 2 * ts[-1] + 2] - x["gone1"][0, :, 2 * ts[0]: 2 * ts[-1] + 2]).abs().max())
            del x
        else:
            px = None
        P = G * G
        wall = occluder_tokens(dict(occ_width=p["occ_width"]), G * 16, G, 1).view(G, G)
        wall = (F.max_pool2d(wall.float()[None, None], 3, stride=1, padding=1)[0, 0] > 0).flatten()
        rec = dict(scene=d.name, delay=p["delay"], before_switch=[(sw - 1) // 2 - t for t in ts], pix_maxdiff=px)
        for k, R in reps.items():
            for name, (u, w) in (("leak", ("stop1", "gone1")), ("memory", ("gone1", "none"))):
                dd = (R[u] - R[w]).abs().mean(-1).view(Tt, P)[ts]
                rec[f"{k}_{name}_wall"] = dd[:, wall].mean(1).tolist()
                rec[f"{k}_{name}_all"] = dd.mean(1).tolist()
        rows.append(rec)
    keys = sorted({k.rsplit("_", 2)[0] for r in rows for k in r if k.endswith("_wall")})
    print(f"{len(rows)} scenes; tubelets after ball 0 is fully hidden and before the switch (stop1 == gone1 in pixels"
          f"{'' if a.model is None else ', max diff %.1e' % max(r['pix_maxdiff'] for r in rows)})")
    print("mean |difference| per token (x1e3); leak = stop1 vs gone1 (future only), memory = gone1 vs none (past only)")
    for k in keys:
        for reg in ("wall", "all"):
            L = np.concatenate([r[f"{k}_leak_{reg}"] for r in rows]) * 1e3
            M = np.concatenate([r[f"{k}_memory_{reg}"] for r in rows]) * 1e3
            print(f"  {k:>7} {reg:>4}: leak {L.mean():7.3f}  memory {M.mean():7.3f}  leak/memory {L.mean() / M.mean():5.2f}")
        # by distance to the switch (tubelets)
        by = {}
        for r in rows:
            for b, l, m in zip(r["before_switch"], r[f"{k}_leak_wall"], r[f"{k}_memory_wall"]):
                by.setdefault(b, []).append((l, m))
        print(f"  {k:>7} wall, by tubelets before the switch: " + "  ".join(
            f"{b}: {1e3 * np.mean([q[0] for q in v]):.2f}/{1e3 * np.mean([q[1] for q in v]):.2f}" for b, v in sorted(by.items())) + "  (leak/memory)")
    tag = a.model or "teacher"
    (root / f"teacher_leak_{tag}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
