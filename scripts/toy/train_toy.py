"""Train a small video JEPA on the toy occlusion world, with V-JEPA 2.1's recipe switches.

Uses the V-JEPA 2.1 model code (app/vjepa_2_1: ViT with RoPE, predictor with mask tokens), the multiblock 3D
mask collator and the 2.1 loss, at toy scale. Two switches, for a 2 x 2 factorial:
    --context_loss 1   2.1's dense predictive loss: the predictor also predicts the (visible) context tokens,
                       weighted by distance to the masked region (weight_distance_loss), lambda 0.5 ramped in
                       ('predict_all' in the 2.1 configs). 0 = loss on masked tokens only (V-JEPA 2).
    --levels 4         deep supervision: targets / predictions are 4 encoder levels [2, 5, 8, 11], each
                       layer-normed, and the predictor reads the 4 levels (2.1). 1 = last layer only (V-JEPA 2).
Target encoder = EMA of the encoder (2.1 phase-1 style; no distillation teacher). Masks: the two mask types of
the 2.1 ViT-L config (8 blocks at spatial scale 0.15, 2 blocks at 0.7, full temporal extent).

    .venv/bin/python scripts/toy/train_toy.py --context_loss 1 --levels 4 --steps 20000 --out out/toy/cl1_lv4_s0
"""
import argparse
import copy
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
import app.vjepa_2_1.models.predictor as vit_pred  # noqa: E402
import app.vjepa_2_1.models.vision_transformer as video_vit  # noqa: E402
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance  # noqa: E402
from app.vjepa_2_1.wrappers import MultiSeqWrapper, PredictorMultiSeqWrapper  # noqa: E402
from src.masks.multiseq_multiblock3d import MaskCollator  # noqa: E402
from src.masks.utils import apply_masks  # noqa: E402
from toyworld import PATCH, RES, T, TUBELET, TrainClips  # noqa: E402

MASKS = [dict(aspect_ratio=(0.75, 1.5), num_blocks=8, spatial_scale=(0.15, 0.15), temporal_scale=(1.0, 1.0),
              max_temporal_keep=1.0, full_complement=False, max_keep=None),
         dict(aspect_ratio=(0.75, 1.5), num_blocks=2, spatial_scale=(0.7, 0.7), temporal_scale=(1.0, 1.0),
              max_temporal_keep=1.0, full_complement=False, max_keep=None)]


def build(levels, context_loss, model="vit_tiny", pred_depth=4, pred_dim=192):
    enc = video_vit.__dict__[model](img_size=RES, patch_size=PATCH, num_frames=T, tubelet_size=TUBELET,
                                    uniform_power=True, use_sdpa=True, use_rope=True, n_output_distillation=levels)
    enc = MultiSeqWrapper(enc)
    pred = vit_pred.__dict__["vit_predictor"](
        img_size=RES, patch_size=PATCH, num_frames=T, tubelet_size=TUBELET, embed_dim=enc.backbone.embed_dim,
        predictor_embed_dim=pred_dim, depth=pred_depth, num_heads=enc.backbone.num_heads, uniform_power=True,
        use_mask_tokens=True, num_mask_tokens=len(MASKS), zero_init_mask_tokens=True, use_rope=True, use_sdpa=True,
        return_all_tokens=bool(context_loss), n_output_distillation=levels)
    return enc, PredictorMultiSeqWrapper(pred)


class Sample(torch.utils.data.IterableDataset):
    """TrainClips in the (buffer, label, clip_indices) form the 2.1 collator expects."""

    def __init__(self, seed):
        self.src = TrainClips(seed)

    def __iter__(self):
        for x in self.src:
            yield [x], 0, [list(range(T))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context_loss", type=int, default=1)
    ap.add_argument("--levels", type=int, default=4, choices=[1, 4])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--lambda_value", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--snap_every", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    torch.manual_seed(a.seed)
    dev = a.device
    enc, pred = build(a.levels, a.context_loss)
    enc, pred = enc.to(dev), pred.to(dev)
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    params = [p for p in list(enc.parameters()) + list(pred.parameters()) if p.requires_grad]
    decay = [p for p in params if p.ndim > 1]
    nodecay = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=nodecay, weight_decay=0.0)], lr=a.lr)
    step = 0
    if (out / "ckpt.pt").exists():  # resume: weights, EMA target, optimiser and step
        ck = torch.load(out / "ckpt.pt", map_location=dev)
        enc.backbone.load_state_dict(ck["encoder"])
        tgt.backbone.load_state_dict(ck["target"])
        pred.backbone.load_state_dict(ck["predictor"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resuming from step {step}", flush=True)
    D = enc.backbone.embed_dim
    G = RES // PATCH
    collate = MaskCollator(cfgs_mask=MASKS, dataset_fpcs=[T], crop_size=RES, patch_size=PATCH, tubelet_size=TUBELET)
    # a resumed run gets a fresh clip stream (seed offset by the step), not a replay of the first clips
    dl = torch.utils.data.DataLoader(Sample(a.seed * 1_000_003 + step), batch_size=a.bs, collate_fn=collate,
                                     num_workers=a.workers, pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    lam_lo, lam_hi = int(0.15 * a.steps), int(0.3 * a.steps)  # 2.1: ramp over iters 15k-30k of 100k+

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    def norm_levels(h):
        if a.levels > 1:
            return torch.cat([F.layer_norm(c, (D,)) for c in h.split(D, dim=2)], dim=2)
        return F.layer_norm(h, (h.size(-1),))

    def l1(z, h, masks, weights=None):
        """2.1 loss_fn (no cls token): mean |z - h| per (fpc, mask), optionally divided by distance weights."""
        h = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h, masks)]
        loss, n = 0, 0
        for i, (zi, hi) in enumerate(zip(z, h)):
            for j, (zij, hij) in enumerate(zip(zi, hi)):
                e = (zij - hij).abs()
                if weights is not None:
                    e = e / weights[i][j].unsqueeze(2)
                loss += e.mean()
                n += 1
        return loss / n

    log = open(out / "log.jsonl", "a")
    t0, step0 = time.time(), step
    enc.train(), pred.train()
    for batch in dl:
        if step >= a.steps:
            break
        (clips_b, _, _), m_enc, m_pred = batch[0]
        clips = [clips_b[0].to(dev, non_blocking=True)]
        masks_enc = [[m.to(dev, non_blocking=True) for m in m_enc]]
        masks_pred = [[m.to(dev, non_blocking=True) for m in m_pred]]
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(dev, dtype=torch.bfloat16):
            with torch.no_grad():
                h = [norm_levels(hi) for hi in tgt(clips, gram_mode=False, training_mode=True)]
            z = enc(clips, masks_enc, gram_mode=False, training_mode=True)
            z_pred, z_ctx = pred(z, masks_enc, masks_pred, mod="video")
            loss_pred = l1(z_pred, h, masks_pred)
            loss = loss_pred
            loss_ctx = torch.zeros((), device=dev)
            lam = 0.0
            if a.context_loss:
                dw = compute_mask_distance(masks_pred, masks_enc, G, False)
                loss_ctx = l1(z_ctx, h, masks_enc, dw)
                lam = a.lambda_value * min(1.0, max(0.0, (step - lam_lo) / max(1, lam_hi - lam_lo)))
                loss = loss + lam * loss_ctx
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            for pt, ps in zip(tgt.parameters(), enc.parameters()):
                pt.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
        step += 1
        if step % a.log_every == 0 or step == 1:
            with torch.no_grad():  # collapse check: spread of target features across the batch
                std = h[0][..., -D:].float().std(0).mean().item()
            rec = dict(step=step, loss=loss.item(), loss_pred=loss_pred.item(), loss_ctx=float(loss_ctx), lam=lam,
                       lr=lr_at(step), tgt_std=std, sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(dict(encoder=enc.backbone.state_dict(), target=tgt.backbone.state_dict(),
                            predictor=pred.backbone.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)),
                       out / "ckpt.tmp")
            (out / "ckpt.tmp").replace(out / "ckpt.pt")  # atomic: a kill mid-save keeps the previous checkpoint
            if step % a.snap_every == 0 and step < a.steps:  # kept snapshots, to probe when the memory emerges
                torch.save(dict(encoder=enc.backbone.state_dict(), target=tgt.backbone.state_dict(), step=step,
                                args=vars(a)), out / f"snap_{step}.pt")
    print(f"done {step - step0} steps in {(time.time() - t0) / 60:.1f} min (now at {step}) -> {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
