"""Cache V-JEPA 2.1 ViT-G teacher targets (layer_norm(teacher(clip)), fp16, (N, 1664)) per clip; resumable.

    .venv/bin/python scripts/probe/teacher_cache.py multi out/multi_v1            # -> out/multi_v1/teacher/<scene>/<v>.pt
    .venv/bin/python scripts/probe/teacher_cache.py occlusion out/occlusion_v1    # -> out/occlusion_v1/teacher/...
    .venv/bin/python scripts/probe/teacher_cache.py reveal out/reveal_v1 --res 256 --tdir teacher_r256
"""
import argparse
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kubric")]
from multi_flag import VARS as MULTI_VARS, load_video  # noqa: E402
from teacher import load_teacher, teacher_targets  # noqa: E402

OCC_VARS = ("reappear", "vanish", "empty")
REVEAL_VARS = ("stop1", "appear1", "gone1", "none", "exit1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("multi", "occlusion", "reveal"))
    ap.add_argument("root")
    ap.add_argument("--variants", default=None)
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--tdir", default="teacher", help="output folder under root (e.g. teacher_r256 for a 256 px run)")
    ap.add_argument("--scenes", default=None, help="comma-separated scene dir names (default: all DONE)")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    vs = a.variants.split(",") if a.variants else {"multi": MULTI_VARS, "occlusion": OCC_VARS, "reveal": REVEAL_VARS}[a.kind]
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    if a.scenes:
        keep = set(a.scenes.split(","))
        scenes = [d for d in scenes if d.name in keep]
    todo = [(d, v) for d in scenes for v in vs if (d / v / "meta.json").exists()
            and not (root / a.tdir / d.name / f"{v}.pt").exists()]
    print(f"{len(todo)} clips to encode", flush=True)
    if not todo:
        return
    enc = load_teacher()
    t0 = time.time()
    for i, (d, v) in enumerate(todo):
        out = root / a.tdir / d.name / f"{v}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        h = teacher_targets(enc, load_video(d / v, a.res)[None].cuda()).half().cpu()
        tmp = out.with_suffix(".tmp")
        torch.save(h, tmp)
        tmp.rename(out)
        print(f"{i + 1}/{len(todo)} {d.name}/{v} {(time.time() - t0) / (i + 1):.1f}s/clip", flush=True)


if __name__ == "__main__":
    main()
