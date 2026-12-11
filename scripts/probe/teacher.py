"""V-JEPA 2.1 ViT-G teacher (target_encoder of vjepa2_1_vitG_384), fp16, for distillation targets.

One-time: the 30 GB training checkpoint is streamed (mmap) into a 3.7 GB fp16 encoder-only file:
    ~/.cache/torch/hub/checkpoints/vjepa2_1_vitG_384_target_fp16.pt
Target used by the distilled students (n_output_distillation=1, teacher_embed_dim=1664):
    F.layer_norm(norms_block[-1](block_47 output))  ==  F.layer_norm(teacher(x))
"""
import pathlib
import sys

import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CKPT = pathlib.Path("~/.cache/torch/hub/checkpoints").expanduser()
SRC, FP16 = CKPT / "vjepa2_1_vitG_384.pt", CKPT / "vjepa2_1_vitG_384_target_fp16.pt"
KW = dict(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
          wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)


def make_fp16():
    ck = torch.load(SRC, map_location="cpu", mmap=True, weights_only=True)
    sd = {k.replace("module.", "").replace("backbone.", ""): v.half() for k, v in ck["target_encoder"].items()}
    torch.save(sd, FP16)


def load_teacher(device="cuda"):
    from app.vjepa_2_1.models import vision_transformer as vit
    if not FP16.exists():
        make_fp16()
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)  # build in fp16 on the CPU (~3.7 GB; meta init fails on .item())
    try:
        enc = vit.vit_gigantic_xformers(**KW)
    finally:
        torch.set_default_dtype(old)
    sd = torch.load(FP16, map_location="cpu", mmap=True, weights_only=True)
    enc.load_state_dict(sd, strict=True)
    return enc.to(device).eval()


@torch.no_grad()
def teacher_targets(enc, x):
    """(N, 1664) layer-normed teacher features for one clip x (1, C, T, H, W)."""
    with torch.autocast("cuda", dtype=torch.float16):
        z = enc(x.half())
    return F.layer_norm(z.float()[0], (z.shape[-1],))
