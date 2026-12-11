"""Wall-aligned averages of extrapolate.py's maps, for the visualisation page.

Each scene's column profiles are resampled onto a wall-aligned axis  u = (col - entry edge) / (exit - entry),
signed so the ball moves towards +u (u = 0: the edge where it went in; u = 1: where it comes out), and time
onto  tau = (tubelet - h0) / (h1 + 1 - h0)  (0: first fully hidden tubelet; 1: first emerging tubelet).

    .venv/bin/python scripts/probe/extrapolate_viz_data.py out/extrapolate_viz.json
"""
import json
import pathlib
import sys

import numpy as np

MODELS = {"vjepa2_1": "out/features/vjepa2_1_vit_large_384_r384", "vjepa2": "out/features/vjepa2_vit_large_r256"}
U = np.round(np.arange(-1.0, 2.0001, 0.1), 2)
TAU = np.round(np.arange(0, 1.6001, 0.1), 2)


def align(s, key):
    P = np.array(s[key])  # (t, G)
    tc = np.array(s["true_col"])
    w0, w1 = s["wall"]
    right = tc[-1] > tc[0]
    entry, exit_ = (w0 + 0.5, w1 - 0.5) if right else (w1 - 0.5, w0 + 0.5)  # inner edge columns
    G = P.shape[1]
    u_cols = (np.arange(G) - entry) / (exit_ - entry)
    order = np.argsort(u_cols)
    tr = s["h1"] + 1 - s["h0"]
    tau_rows = np.arange(P.shape[0]) / tr
    # resample columns then rows (linear; NaN outside the scene's range)
    A = np.array([np.interp(U, u_cols[order], r[order], left=np.nan, right=np.nan) for r in P])
    B = np.array([np.interp(TAU, tau_rows, A[:, j], left=np.nan, right=np.nan) for j in range(len(U))]).T
    path = (tc[1:] - entry) / (exit_ - entry)  # true centre per predicted tubelet
    return B, (tau_rows.tolist(), path.tolist())


def main():
    dst = pathlib.Path(sys.argv[1])
    out = dict(u=U.tolist(), tau=TAU.tolist(), models={})
    for name, fd in MODELS.items():
        out["models"][name] = {}
        for mode in ("open", "rolling"):
            S = json.loads((pathlib.Path(fd) / "surprise" / f"extrapolate_{mode}.json").read_text())["scenes"]
            mm = np.array([align(s, "mprof")[0] for s in S])
            dd = np.array([align(s, "prof")[0] for s in S])
            # per-scene readouts at the first emerging tubelet: entry edge / exit edge / far
            tr = [s["h1"] + 1 - s["h0"] for s in S]
            def at(s, key, t):
                B, _ = align(s, key)
                row = B[list(TAU).index(1.0)]
                pick = lambda lo, hi: np.nanmean(row[(U >= lo) & (U <= hi)])
                return dict(entry=pick(-0.15, 0.15), mid=pick(0.35, 0.65), exit=pick(0.85, 1.15),
                            beyond=pick(1.3, 2.0), behind=pick(-1.0, -0.3))
            reads = [at(s, "mprof", t) for s, t in zip(S, tr)]
            # memory over time at entry / exit / true position
            trace = {k: [] for k in ("entry", "exit", "ball")}
            for s in S:
                B, (taus, path) = align(s, "mprof")
                for k in trace:
                    row = []
                    for i, tau in enumerate(TAU):
                        if k == "ball":
                            # nearest predicted tubelet's true position
                            j = int(np.argmin(np.abs(np.array(taus) - tau)))
                            c = path[j] if abs(taus[j] - tau) < 0.11 else np.nan
                        else:
                            c = 0.0 if k == "entry" else 1.0
                        row.append(np.nan if np.isnan(c) else B[i][int(np.argmin(np.abs(U - c)))])
                    trace[k].append(row)
            paths = []
            for s_ in S:
                _, (taus, path) = align(s_, "mprof")
                paths.append(np.interp(TAU, taus, path[:len(taus)], left=np.nan, right=np.nan))
            ex = S[0]
            examples = []
            for s in S[:6]:
                examples.append(dict(id=s["id"], duration=s["duration"], wall=s["wall"], G=s["G"], h0=s["h0"],
                                     h1=s["h1"], true_col=s["true_col"], m=s["mprof"], d=s["prof"]))
            def nm(a):
                return [[None if np.isnan(v) else round(float(v), 3) for v in r] for r in a]
            out["models"][name][mode] = dict(
                n=len(S), m=nm(np.nanmean(mm, 0)), d=nm(np.nanmean(dd, 0)),
                reads={k: [round(float(np.mean([r[k] for r in reads])), 3),
                           round(float(np.std([r[k] for r in reads]) / np.sqrt(len(reads))), 3),
                           round(float(np.mean([r[k] > 0 for r in reads])), 2)] for k in reads[0]},
                trace={k: [None if np.isnan(v) else round(float(v), 3) for v in np.nanmean(np.array(v, float), 0)]
                       for k, v in trace.items()},
                examples=examples, path=[None if np.isnan(v) else round(float(v), 3) for v in np.nanmean(paths, 0)])
            del ex
    dst.write_text(json.dumps(out))
    for name in out["models"]:
        for mode in ("open", "rolling"):
            print(name, mode, out["models"][name][mode]["reads"])
    print(f"-> {dst} ({dst.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
