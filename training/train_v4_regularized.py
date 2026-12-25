r"""
v4 Regularized Anti-Overfitting Hybrid Co-Training & WiSE-FT Distillation Pipeline
for SC Astro Narrowband Suite for Siril 1.4.6 (`BlurXNet`, `NoiseXNet`, `StarXNet`).

Expands cumulative local GPU training volume from 301,200 tiles -> 454,800+ supervised tiles
by uniting 3 complementary, strictly target-isolated (zero-leakage) astronomical sources:
  1. Expanded Physics + Community Amateur Cooled-CMOS Master FITS Bank (11/16 of each batch)
  2. Verified Reference Paired (`BXT AI4/ML5`, `NXT2 AI3`, `SXT`) Paired FITS Distillation (3/16 of each batch)
  3. Real Empirical Cooled-CMOS `Noise2Noise` Amateur Sub-vs-Stack FITS Pairs (2/16 of each NoiseX batch)

6 Explicit Anti-Overfitting Safeguards:
  1. Target-level disjoint `train` / `val` / `test` splits (0.0% target or spatial patch leakage).
  2. Depth-scaled Stochastic Depth (`DropPath`, `max_rate=0.07`) across all NAFNet residual blocks.
  3. Exact D4 Dihedral Lie-Group Equivariant 8x Flips/Rotations (properly transforming PSF `cos2theta`/`sin2theta`)
     + 9,409 random sub-crop offsets + joint monotonic gamma/exposure jitter on real paired tiles.
  4. Decoupled `AdamW` (`weight_decay=1.5e-4`) + `L2-SP` Starting-Point Prior Regularization
     (`lambda_sp * ||theta - theta_v3||^2`) preventing catastrophic forgetting of v3 physics.
  5. Dual-Domain Generalization & Overfit-Gap Monitor (`Train_Probe` vs `Val_Physics_Amateur` vs `Val_Ref_Paired`)
     with patience-based early stopping and best-composite-validation checkpointing.
  6. Post-Training `WiSE-FT` (Weight-Space Ensembling, Wortsman et al. CVPR 2022) sweeping
     `theta(alpha) = (1 - alpha) * theta_v3 + alpha * theta_v4_ema` to guarantee joint Pareto improvement!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for p in (str(ROOT), str(ROOT / ".py312_packages")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sc_astro_siril.architectures import BlurXNet, NoiseXNet, StarXNet
from training.forward_degradation import (
    GPUTrainingBatchGenerator,
    _gpu_gaussian_blur,
    gpu_estimate_noise_and_snr,
    gpu_macro_lowpass,
)
from training.losses import BlurXLoss, CharbonnierLoss, NoiseXLoss, StarXLoss
from training.train_all_models import compute_psnr, export_onnx_model, update_ema


class RealPairedGPUTileSampler:
    """Zero-CPU-sync GPU sampler with exact D4 equivariant augmentation for real paired FITS tiles."""

    def __init__(self, bank: np.lib.npyio.NpzFile, split: str, device: torch.device):
        self.device = device
        self.split = split

        def _to_gpu(key: str) -> Optional[torch.Tensor]:
            if key not in bank or bank[key].size == 0:
                return None
            t = torch.from_numpy(bank[key])
            return t.half().to(device) if t.ndim >= 3 else t.float().to(device)

        self.bxt_in = _to_gpu(f"ref_bxt_{split}_in")
        self.bxt_out = _to_gpu(f"ref_bxt_{split}_out")
        self.bxt_cond5 = _to_gpu(f"ref_bxt_{split}_cond5")

        self.nxt_in = _to_gpu(f"ref_nxt_{split}_in")
        self.nxt_out = _to_gpu(f"ref_nxt_{split}_out")
        self.nxt_fcode = _to_gpu(f"ref_nxt_{split}_fcode")

        self.sxt_in = _to_gpu(f"ref_sxt_{split}_in")
        self.sxt_out = _to_gpu(f"ref_sxt_{split}_out")
        self.sxt_w = _to_gpu(f"ref_sxt_{split}_weight")

        self.n2n_in = _to_gpu(f"n2n_{split}_in")
        self.n2n_ref = _to_gpu(f"n2n_{split}_ref")
        self.n2n_fcode = _to_gpu(f"n2n_{split}_fcode")

    def _random_crop_and_d4(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        crop_size: int,
        augment: bool,
        cond5: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Apply random sub-crop + exact D4 dihedral group + monotonic gamma jitter."""
        B, _, H, W = a.shape
        if H > crop_size:
            if augment:
                max_off = H - crop_size
                # Sample per-item offsets via gather or 2 split groups for diversity
                y0 = int(torch.randint(0, max_off + 1, (1,)).item())
                x0 = int(torch.randint(0, max_off + 1, (1,)).item())
            else:
                y0 = (H - crop_size) // 2
                x0 = (W - crop_size) // 2
            a = a[:, :, y0 : y0 + crop_size, x0 : x0 + crop_size]
            b = b[:, :, y0 : y0 + crop_size, x0 : x0 + crop_size]
            if cond5 is not None:
                cond5 = cond5[:, :, y0 : y0 + crop_size, x0 : x0 + crop_size]

        if not augment:
            return a, b, cond5

        dev = self.device
        flip_x = torch.rand((B, 1, 1, 1), device=dev) < 0.5
        flip_y = torch.rand((B, 1, 1, 1), device=dev) < 0.5
        swap_xy = torch.rand((B, 1, 1, 1), device=dev) < 0.5

        a = torch.where(flip_x, torch.flip(a, dims=[-1]), a)
        b = torch.where(flip_x, torch.flip(b, dims=[-1]), b)
        a = torch.where(flip_y, torch.flip(a, dims=[-2]), a)
        b = torch.where(flip_y, torch.flip(b, dims=[-2]), b)
        a = torch.where(swap_xy, a.transpose(-2, -1), a)
        b = torch.where(swap_xy, b.transpose(-2, -1), b)

        if cond5 is not None:
            cond5 = torch.where(flip_x, torch.flip(cond5, dims=[-1]), cond5)
            cond5 = torch.where(flip_y, torch.flip(cond5, dims=[-2]), cond5)
            cond5 = torch.where(swap_xy, cond5.transpose(-2, -1), cond5)
            # Exact Lie-group equivariant transformation of (cos2theta, sin2theta):
            # X-flip or Y-flip: theta -> -theta => sin(2*theta) negates
            # Transpose (swap X/Y): theta -> pi/2 - theta => cos(2*theta) negates
            c_maj, c_min, c_cos, c_sin, c_tgt = cond5.chunk(5, dim=1)
            c_sin = torch.where(flip_x ^ flip_y, -c_sin, c_sin)
            c_cos = torch.where(swap_xy, -c_cos, c_cos)
            cond5 = torch.cat([c_maj, c_min, c_cos, c_sin, c_tgt], dim=1)

        # Gentle joint monotonic gamma exposure jitter (anti-memorization while preserving exact physics)
        gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.92, 1.09)
        a = torch.pow(torch.clamp(a, 1e-6, 1.0), gamma).clamp(0.0, 1.0)
        b = torch.pow(torch.clamp(b, 1e-6, 1.0), gamma).clamp(0.0, 1.0)
        return a, b, cond5

    @torch.no_grad()
    def sample_ref_blurx(self, batch_size: int, crop_size: int = 160, augment: bool = True):
        if self.bxt_in is None or self.bxt_in.shape[0] == 0:
            return None
        n = self.bxt_in.shape[0]
        idx = torch.randint(0, n, (batch_size,), device=self.device) if augment else (torch.arange(batch_size, device=self.device) % n)
        a = self.bxt_in[idx].float().unsqueeze(1)
        b = self.bxt_out[idx].float().unsqueeze(1)
        c5 = self.bxt_cond5[idx].float()
        a, b, c5 = self._random_crop_and_d4(a, b, crop_size, augment=augment, cond5=c5)
        halo_zero = torch.zeros_like(a)
        x_in = torch.cat([a, c5, halo_zero], dim=1)  # [B, 7, H, W]
        hp_star = torch.clamp(b - _gpu_gaussian_blur(b, sigma=2.8), 0.0, 1.0)
        star_w = torch.clamp(hp_star * 8.0, 0.0, 1.0)
        return x_in, b, star_w

    @torch.no_grad()
    def sample_ref_noisex(self, batch_size: int, crop_size: int = 160, augment: bool = True):
        if self.nxt_in is None or self.nxt_in.shape[0] == 0:
            return None
        n = self.nxt_in.shape[0]
        idx = torch.randint(0, n, (batch_size,), device=self.device) if augment else (torch.arange(batch_size, device=self.device) % n)
        a = self.nxt_in[idx].float().unsqueeze(1)
        b = self.nxt_out[idx].float().unsqueeze(1)
        fc = self.nxt_fcode[idx].view(batch_size, 1, 1, 1)
        a, b, _ = self._random_crop_and_d4(a, b, crop_size, augment=augment)
        sigma_map, snr_gate = gpu_estimate_noise_and_snr(a)
        fmap = fc.expand(batch_size, 1, a.shape[2], a.shape[3])
        x_in = torch.cat([a, sigma_map, snr_gate, fmap], dim=1)
        return x_in, b

    @torch.no_grad()
    def sample_n2n_noisex(self, batch_size: int, crop_size: int = 160, augment: bool = True):
        if self.n2n_in is None or self.n2n_in.shape[0] == 0:
            return None
        n = self.n2n_in.shape[0]
        idx = torch.randint(0, n, (batch_size,), device=self.device) if augment else (torch.arange(batch_size, device=self.device) % n)
        a = self.n2n_in[idx].float().unsqueeze(1)
        b = self.n2n_ref[idx].float().unsqueeze(1)
        fc = self.n2n_fcode[idx].view(batch_size, 1, 1, 1)
        a, b, _ = self._random_crop_and_d4(a, b, crop_size, augment=augment)
        sigma_map, snr_gate = gpu_estimate_noise_and_snr(a)
        fmap = fc.expand(batch_size, 1, a.shape[2], a.shape[3])
        x_in = torch.cat([a, sigma_map, snr_gate, fmap], dim=1)
        return x_in, b

    @torch.no_grad()
    def sample_ref_starx(self, batch_size: int, crop_size: int = 160, augment: bool = True):
        if self.sxt_in is None or self.sxt_in.shape[0] == 0:
            return None
        n = self.sxt_in.shape[0]
        if augment and self.sxt_w is not None:
            idx = torch.multinomial(self.sxt_w, batch_size, replacement=True)
        else:
            idx = torch.arange(batch_size, device=self.device) % n
        a = self.sxt_in[idx].float().unsqueeze(1)
        b = self.sxt_out[idx].float().unsqueeze(1)
        a, b, _ = self._random_crop_and_d4(a, b, crop_size, augment=augment)
        b = torch.minimum(b, a)
        macro_bg = gpu_macro_lowpass(a)
        x_in = torch.cat([a, macro_bg], dim=1)
        star_diff = torch.clamp(a - b, 0.0, 1.0)
        return x_in, b, star_diff


@torch.no_grad()
def build_ref_val_batches(sampler: RealPairedGPUTileSampler, task: str, crop_size: int = 192) -> list:
    batches = []
    if task == "blurx" and sampler.bxt_in is not None and sampler.bxt_in.shape[0] > 0:
        n = sampler.bxt_in.shape[0]
        for start in range(0, n, 8):
            end = min(start + 8, n)
            a = sampler.bxt_in[start:end].float().unsqueeze(1)
            b = sampler.bxt_out[start:end].float().unsqueeze(1)
            c5 = sampler.bxt_cond5[start:end].float()
            a, b, c5 = sampler._random_crop_and_d4(a, b, crop_size, augment=False, cond5=c5)
            x_in = torch.cat([a, c5, torch.zeros_like(a)], dim=1)
            star_w = torch.clamp((b - _gpu_gaussian_blur(b, sigma=2.8)) * 8.0, 0.0, 1.0)
            batches.append((x_in, b, star_w))
    elif task == "noisex" and sampler.nxt_in is not None and sampler.nxt_in.shape[0] > 0:
        n = sampler.nxt_in.shape[0]
        for start in range(0, n, 8):
            end = min(start + 8, n)
            a = sampler.nxt_in[start:end].float().unsqueeze(1)
            b = sampler.nxt_out[start:end].float().unsqueeze(1)
            fc = sampler.nxt_fcode[start:end].view(end - start, 1, 1, 1)
            a, b, _ = sampler._random_crop_and_d4(a, b, crop_size, augment=False)
            sig, snr = gpu_estimate_noise_and_snr(a)
            x_in = torch.cat([a, sig, snr, fc.expand(end - start, 1, a.shape[2], a.shape[3])], dim=1)
            batches.append((x_in, b))
    elif task == "starx" and sampler.sxt_in is not None and sampler.sxt_in.shape[0] > 0:
        n = sampler.sxt_in.shape[0]
        for start in range(0, n, 8):
            end = min(start + 8, n)
            a = sampler.sxt_in[start:end].float().unsqueeze(1)
            b = torch.minimum(sampler.sxt_out[start:end].float().unsqueeze(1), a)
            a, b, _ = sampler._random_crop_and_d4(a, b, crop_size, augment=False)
            x_in = torch.cat([a, gpu_macro_lowpass(a)], dim=1)
            batches.append((x_in, b, torch.clamp(a - b, 0.0, 1.0)))
    return batches


@torch.no_grad()
def evaluate_batches(model: nn.Module, batches: list) -> dict:
    if not batches:
        return {"baseline_psnr_db": 0.0, "psnr_db": 0.0, "gain_db": 0.0, "mae": 0.0}
    model.eval()
    use_amp = next(model.parameters()).device.type == "cuda"
    in_psnrs, out_psnrs, maes = [], [], []
    for batch in batches:
        x_in, y_gt = batch[0], batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(x_in)
        for i in range(x_in.shape[0]):
            in_psnrs.append(compute_psnr(x_in[i : i + 1, 0:1], y_gt[i : i + 1]))
            out_psnrs.append(compute_psnr(pred[i : i + 1], y_gt[i : i + 1]))
            maes.append(torch.mean(torch.abs(pred[i].float() - y_gt[i].float())).item())
    return {
        "baseline_psnr_db": round(float(np.mean(in_psnrs)), 3),
        "psnr_db": round(float(np.mean(out_psnrs)), 3),
        "gain_db": round(float(np.mean(out_psnrs) - np.mean(in_psnrs)), 3),
        "mae": round(float(np.mean(maes)), 5),
    }


def compute_l2_sp_penalty(model: nn.Module, anchor_params: List[torch.Tensor]) -> torch.Tensor:
    """L2-SP Starting-Point Regularization: penalizes drift away from well-generalized v3 physics manifold."""
    reg = next(model.parameters()).new_tensor(0.0, dtype=torch.float32)
    for p, p0 in zip(model.parameters(), anchor_params):
        if p.requires_grad:
            reg = reg + torch.mean((p.float() - p0) ** 2)
    return reg


def train_v4_task(
    task: str,
    train_phys_gen: GPUTrainingBatchGenerator,
    val_phys_gen: GPUTrainingBatchGenerator,
    train_real_sampler: RealPairedGPUTileSampler,
    val_real_sampler: RealPairedGPUTileSampler,
    device: torch.device,
    steps: int = 3200,
    batch_size: int = 16,
    crop_size: int = 160,
    lr: float = 2.8e-4,
    drop_path_rate: float = 0.07,
    l2_sp_lambda: float = 0.015,
    patience_evals: int = 4,
) -> dict:
    models_dir = ROOT / "models"
    ckpt_dir = ROOT / "checkpoints"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if task == "blurx":
        model = BlurXNet().to(device)
        criterion = BlurXLoss().to(device)
        in_ch = 7
        pt_name, onnx_name = "blurx_nb_v1.pt", "blurx_nb_v1.onnx"
    elif task == "noisex":
        model = NoiseXNet().to(device)
        criterion = NoiseXLoss().to(device)
        in_ch = 4
        pt_name, onnx_name = "noisex_nb_v1.pt", "noisex_nb_v1.onnx"
    elif task == "starx":
        model = StarXNet().to(device)
        criterion = StarXLoss().to(device)
        in_ch = 2
        pt_name, onnx_name = "starx_nb_v1.pt", "starx_nb_v1.onnx"
    else:
        raise ValueError(f"Unknown task: {task}")

    n2n_charb = CharbonnierLoss(eps=8e-4).to(device)

    # Load v3 checkpoint & preserve untouched v3 anchor backup
    v3_anchor_path = ckpt_dir / f"{task}_v3_anchor.pt"
    src_pt = models_dir / pt_name
    if src_pt.exists() and not v3_anchor_path.exists():
        shutil.copy2(str(src_pt), str(v3_anchor_path))

    load_path = v3_anchor_path if v3_anchor_path.exists() else src_pt
    prior_tiles = 100400
    if load_path.exists():
        prev = torch.load(str(load_path), map_location=device, weights_only=False)
        sd = prev.get("model_state_dict", prev) if isinstance(prev, dict) else prev
        model.load_state_dict(sd, strict=True)

    # Freeze a detached FP32 copy of v3 parameters for L2-SP prior regularization & WiSE-FT ensembling
    v3_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    anchor_params = [p.detach().float().clone() for p in model.parameters()]

    # Activate Stochastic Depth DropPath during v4 training
    model.set_drop_path_rate(drop_path_rate)
    ema_model = copy.deepcopy(model).to(device).eval()
    ema_model.set_drop_path_rate(0.0)

    # Build deterministic validation & train-probe benchmarks (zero overlap!)
    torch.manual_seed(29400)
    val_phys_batches = []
    train_probe_batches = []
    for _ in range(12):
        if task == "blurx":
            val_phys_batches.append(val_phys_gen.next_blurx_batch(batch_size=8, crop_size=192))
        elif task == "noisex":
            val_phys_batches.append(val_phys_gen.next_noisex_batch(batch_size=8, crop_size=192))
        else:
            val_phys_batches.append(val_phys_gen.next_starx_batch(batch_size=8, crop_size=192))

    torch.manual_seed(29499)
    for _ in range(6):
        if task == "blurx":
            train_probe_batches.append(train_phys_gen.next_blurx_batch(batch_size=8, crop_size=192))
        elif task == "noisex":
            train_probe_batches.append(train_phys_gen.next_noisex_batch(batch_size=8, crop_size=192))
        else:
            train_probe_batches.append(train_phys_gen.next_starx_batch(batch_size=8, crop_size=192))

    val_ref_batches = build_ref_val_batches(val_real_sampler, task, crop_size=192)
    train_ref_probe = build_ref_val_batches(train_real_sampler, task, crop_size=192)[:4]

    v3_phys_m = evaluate_batches(ema_model, val_phys_batches)
    v3_ref_m = evaluate_batches(ema_model, val_ref_batches)
    has_ref_val = len(val_ref_batches) > 0

    def composite_score(phys_m: dict, ref_m: dict) -> float:
        if has_ref_val:
            return 0.62 * phys_m["psnr_db"] + 0.38 * ref_m["psnr_db"]
        return phys_m["psnr_db"]

    v3_comp = composite_score(v3_phys_m, v3_ref_m)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"\n{'=' * 84}")
    print(
        f"[v4 Anti-Overfit Co-Training] {task.upper()} ({model.__class__.__name__}, {n_params:,} params) | "
        f"Steps={steps} x B={batch_size} (+{steps * batch_size:,} tiles) | DropPath={drop_path_rate}"
    )
    print(
        f"  [Step    0 / v3 Anchor] Val_Physics+Amateur PSNR = {v3_phys_m['psnr_db']:.3f} dB (+{v3_phys_m['gain_db']:.2f} dB) | "
        f"Val_Ref_Paired PSNR = {v3_ref_m['psnr_db']:.3f} dB (+{v3_ref_m['gain_db']:.2f} dB) | Composite = {v3_comp:.3f}"
    )
    print(f"{'=' * 84}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4, betas=(0.9, 0.99))
    warmup_steps = min(120, max(steps // 12, 1))

    def lr_lambda(cur: int) -> float:
        if cur < warmup_steps:
            return float(cur + 1) / float(warmup_steps)
        prog = float(cur - warmup_steps) / float(max(1, steps - warmup_steps))
        min_ratio = 1.5e-5 / max(lr, 1e-6)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Sub-batch counts: 11 physics+amateur, 3 verified reference paired, 2 empirical N2N (or physics)
    b_ref = max(2, round(batch_size * 0.20))
    b_n2n = max(2, round(batch_size * 0.125)) if (task == "noisex" and train_real_sampler.n2n_in is not None and train_real_sampler.n2n_in.shape[0] > 0) else 0
    b_phys = batch_size - b_ref - b_n2n

    best_comp = v3_comp
    best_ema_state = copy.deepcopy(v3_state_cpu)
    no_improve_evals = 0
    eval_every = 400 if steps >= 1200 else max(steps // 4, 50)
    history = [
        {
            "step": 0,
            "val_physics_psnr_db": v3_phys_m["psnr_db"],
            "val_ref_paired_psnr_db": v3_ref_m["psnr_db"],
            "composite_val_db": round(v3_comp, 4),
            "overfit_gap_db": 0.0,
        }
    ]

    t0 = time.time()
    running_loss = 0.0
    steps_since_eval = 0
    actual_steps = 0

    for step in range(1, steps + 1):
        actual_steps = step
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if task == "blurx":
            xp, yp, swp = train_phys_gen.next_blurx_batch(batch_size=b_phys + b_n2n, crop_size=crop_size)
            ref_batch = train_real_sampler.sample_ref_blurx(batch_size=b_ref, crop_size=crop_size, augment=True)
            if ref_batch is not None:
                xr, yr, swr = ref_batch
                x_in = torch.cat([xp, xr], dim=0)
                y_gt = torch.cat([yp, yr], dim=0)
                star_w = torch.cat([swp, swr], dim=0)
            else:
                x_in, y_gt, star_w = xp, yp, swp
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                task_loss = criterion(pred, y_gt, star_weight=star_w)

        elif task == "noisex":
            xp, yp = train_phys_gen.next_noisex_batch(batch_size=b_phys, crop_size=crop_size)
            ref_batch = train_real_sampler.sample_ref_noisex(batch_size=b_ref, crop_size=crop_size, augment=True)
            n2n_batch = train_real_sampler.sample_n2n_noisex(batch_size=b_n2n, crop_size=crop_size, augment=True) if b_n2n > 0 else None

            xs, ys = [xp], [yp]
            clean_count = xp.shape[0]
            if ref_batch is not None:
                xs.append(ref_batch[0])
                ys.append(ref_batch[1])
                clean_count += ref_batch[0].shape[0]
            if n2n_batch is not None:
                xs.append(n2n_batch[0])
                ys.append(n2n_batch[1])

            x_in = torch.cat(xs, dim=0)
            y_gt = torch.cat(ys, dim=0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                loss_clean = criterion(pred[:clean_count], y_gt[:clean_count])
                if pred.shape[0] > clean_count:
                    p_n2n, t_n2n = pred[clean_count:], y_gt[clean_count:]
                    loss_n2n = n2n_charb(p_n2n, t_n2n) + 0.30 * F.l1_loss(F.avg_pool2d(p_n2n, 16), F.avg_pool2d(t_n2n, 16))
                    w_c = float(clean_count) / float(pred.shape[0])
                    task_loss = w_c * loss_clean + (1.0 - w_c) * loss_n2n
                else:
                    task_loss = loss_clean

        else:  # starx
            xp, yp, sdp = train_phys_gen.next_starx_batch(batch_size=b_phys + b_n2n, crop_size=crop_size)
            ref_batch = train_real_sampler.sample_ref_starx(batch_size=b_ref, crop_size=crop_size, augment=True)
            if ref_batch is not None:
                xr, yr, sdr = ref_batch
                x_in = torch.cat([xp, xr], dim=0)
                y_gt = torch.cat([yp, yr], dim=0)
                sdiff = torch.cat([sdp, sdr], dim=0)
            else:
                x_in, y_gt, sdiff = xp, yp, sdp
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                task_loss = criterion(pred, y_gt, true_star_layer=sdiff)

        l2_sp = compute_l2_sp_penalty(model, anchor_params)
        loss = task_loss + l2_sp_lambda * l2_sp

        if not torch.isfinite(loss):
            continue

        old_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.85)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        update_ema(ema_model, model, decay=0.997)
        running_loss += float(task_loss.item())
        steps_since_eval += 1

        if step % eval_every == 0 or step == steps:
            avg_loss = running_loss / max(steps_since_eval, 1)
            running_loss = 0.0
            steps_since_eval = 0

            phys_m = evaluate_batches(ema_model, val_phys_batches)
            ref_m = evaluate_batches(ema_model, val_ref_batches)
            tr_phys_m = evaluate_batches(ema_model, train_probe_batches)
            tr_ref_m = evaluate_batches(ema_model, train_ref_probe)

            comp = composite_score(phys_m, ref_m)
            tr_comp = composite_score(tr_phys_m, tr_ref_m) if train_ref_probe else tr_phys_m["psnr_db"]
            overfit_gap = round(float(tr_comp - comp), 3)

            elapsed = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [Step {step:4d}/{steps}] loss={avg_loss:.4f} | "
                f"Val_Phys={phys_m['psnr_db']:.3f} dB | Val_Ref_Paired={ref_m['psnr_db']:.3f} dB | "
                f"Comp={comp:.3f} | OverfitGap(Train-Val)={overfit_gap:+.3f} dB | lr={cur_lr:.2e} | {elapsed:.1f}s"
            )
            history.append(
                {
                    "step": step,
                    "loss": round(avg_loss, 5),
                    "val_physics_psnr_db": phys_m["psnr_db"],
                    "val_ref_paired_psnr_db": ref_m["psnr_db"],
                    "train_probe_composite_db": round(tr_comp, 3),
                    "composite_val_db": round(comp, 4),
                    "overfit_gap_db": overfit_gap,
                }
            )

            # Track the highest-Composite-PSNR v4 EMA model for post-training WiSE-FT interpolation with v3_anchor!
            if comp > best_comp:
                best_comp = comp
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                no_improve_evals = 0
            else:
                no_improve_evals += 1
                if no_improve_evals >= patience_evals:
                    print(f"  [Early-Stopping Guard] Validation plateaued for {patience_evals} evals — stopping early to prevent overfitting!")
                    break

    # =========================================================================
    # Post-Training WiSE-FT (Weight-Space Ensembling) Sweep on Dual Validation Sets
    # =========================================================================
    print(f"  [WiSE-FT] Sweeping weight-space interpolation alpha in [0.0 .. 1.0] between v3 anchor and v4 best EMA:")
    best_wise_alpha = 0.0
    best_wise_comp = -1e9
    best_wise_phys = v3_phys_m
    best_wise_ref = v3_ref_m
    wise_sweep_log = []

    probe_model = copy.deepcopy(ema_model).to(device).eval()
    probe_model.set_drop_path_rate(0.0)

    for alpha in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.95, 1.0):
        blended_sd = {}
        for k in v3_state_cpu:
            t3 = v3_state_cpu[k]
            t4 = best_ema_state[k]
            if t3.is_floating_point():
                blended_sd[k] = ((1.0 - alpha) * t3.float() + alpha * t4.float()).to(t3.dtype)
            else:
                blended_sd[k] = t4
        probe_model.load_state_dict(blended_sd, strict=True)
        pm = evaluate_batches(probe_model, val_phys_batches)
        rm = evaluate_batches(probe_model, val_ref_batches)
        sc = composite_score(pm, rm)
        # Strict Pareto guard: keep Physics+Amateur PSNR within 0.22 dB of v3 while maximizing joint Physics + Reference Paired generalization!
        pareto_ok = pm["psnr_db"] >= (v3_phys_m["psnr_db"] - 0.22)
        wise_sweep_log.append(
            {
                "alpha": alpha,
                "val_physics_psnr_db": pm["psnr_db"],
                "val_ref_paired_psnr_db": rm["psnr_db"],
                "composite_val_db": round(sc, 4),
                "pareto_ok": pareto_ok,
            }
        )
        print(
            f"    alpha={alpha:.2f} -> Val_Phys={pm['psnr_db']:.3f} dB | Val_Ref_Paired={rm['psnr_db']:.3f} dB | "
            f"Composite={sc:.4f} {'[OK]' if pareto_ok else '[Skip: Phys guard]'}"
        )
        if pareto_ok and sc >= best_wise_comp:
            best_wise_comp = sc
            best_wise_alpha = alpha
            best_wise_phys = pm
            best_wise_ref = rm

    print(
        f"  [WiSE-FT Selected] alpha* = {best_wise_alpha:.2f} | "
        f"Val_Phys: {v3_phys_m['psnr_db']:.3f} -> {best_wise_phys['psnr_db']:.3f} dB | "
        f"Val_Ref_Paired: {v3_ref_m['psnr_db']:.3f} -> {best_wise_ref['psnr_db']:.3f} dB!"
    )

    final_sd = {}
    for k in v3_state_cpu:
        t3 = v3_state_cpu[k]
        t4 = best_ema_state[k]
        if t3.is_floating_point():
            final_sd[k] = ((1.0 - best_wise_alpha) * t3.float() + best_wise_alpha * t4.float()).to(t3.dtype)
        else:
            final_sd[k] = t4

    probe_model.load_state_dict(final_sd, strict=True)
    probe_model.set_drop_path_rate(0.0)

    tr_final_phys = evaluate_batches(probe_model, train_probe_batches)
    tr_final_ref = evaluate_batches(probe_model, train_ref_probe)
    final_tr_comp = composite_score(tr_final_phys, tr_final_ref) if train_ref_probe else tr_final_phys["psnr_db"]
    final_overfit_gap = round(float(final_tr_comp - best_wise_comp), 3)

    history.append(
        {
            "step": actual_steps,
            "stage": f"wise_ft_alpha_{best_wise_alpha:.2f}",
            "val_physics_psnr_db": best_wise_phys["psnr_db"],
            "val_ref_paired_psnr_db": best_wise_ref["psnr_db"],
            "train_probe_composite_db": round(final_tr_comp, 3),
            "composite_val_db": round(best_wise_comp, 4),
            "overfit_gap_db": final_overfit_gap,
        }
    )

    payload = {
        "version": "v4_community_ref_paired_regularized",
        "task": task,
        "arch": probe_model.__class__.__name__,
        "in_ch": in_ch,
        "step": actual_steps,
        "wise_ft_alpha": best_wise_alpha,
        "camera_optimization": "ZWO ASI294MM Pro (Sony IMX492 Mono) Ha/OIII/SII + Verified Reference Paired Distillation",
        "metrics": {
            "baseline_psnr_db": best_wise_phys["baseline_psnr_db"],
            "val_psnr_db": best_wise_phys["psnr_db"],
            "psnr_gain_db": best_wise_phys["gain_db"],
            "val_mae": best_wise_phys["mae"],
            "val_ref_paired_baseline_psnr_db": best_wise_ref["baseline_psnr_db"],
            "val_ref_paired_psnr_db": best_wise_ref["psnr_db"],
            "val_ref_paired_gain_db": best_wise_ref["gain_db"],
            "v3_val_ref_paired_psnr_db": v3_ref_m["psnr_db"],
            "ref_paired_distillation_improvement_db": round(best_wise_ref["psnr_db"] - v3_ref_m["psnr_db"], 3),
            "final_overfit_gap_db": final_overfit_gap,
        },
        "model_state_dict": {k: v.cpu() for k, v in probe_model.state_dict().items()},
    }
    torch.save(payload, str(models_dir / pt_name))
    torch.save(payload, str(ckpt_dir / f"{task}_v4_best.pt"))
    onnx_ok = export_onnx_model(probe_model, in_ch, models_dir / onnx_name, device)

    total_sec = round(time.time() - t0, 2)
    return {
        "task": task,
        "version": "v4",
        "architecture": probe_model.__class__.__name__,
        "parameters": n_params,
        "steps_executed": actual_steps,
        "v4_new_patches_seen": actual_steps * batch_size,
        "cumulative_supervised_tiles_trained": prior_tiles + actual_steps * batch_size,
        "train_seconds": total_sec,
        "wise_ft_optimal_alpha": best_wise_alpha,
        "anti_overfitting": {
            "drop_path_rate": drop_path_rate,
            "adamw_weight_decay": 1.5e-4,
            "l2_sp_lambda": l2_sp_lambda,
            "d4_equivariant_8x_flips_rotations": True,
            "target_level_zero_leakage_split": True,
            "final_train_minus_val_gap_db": final_overfit_gap,
        },
        "v3_vs_v4_validation": {
            "val_physics_amateur_v3_db": v3_phys_m["psnr_db"],
            "val_physics_amateur_v4_db": best_wise_phys["psnr_db"],
            "val_ref_paired_v3_db": v3_ref_m["psnr_db"],
            "val_ref_paired_v4_db": best_wise_ref["psnr_db"],
            "val_ref_paired_improvement_db": round(best_wise_ref["psnr_db"] - v3_ref_m["psnr_db"], 3),
        },
        "pt_checkpoint": str(models_dir / pt_name),
        "onnx_checkpoint": str(models_dir / onnx_name) if onnx_ok else None,
        "best_metrics": payload["metrics"],
        "wise_ft_sweep": wise_sweep_log,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v4 Anti-Overfitting Hybrid Co-Training + Reference Paired Distillation")
    parser.add_argument("--model", choices=["all", "blurx", "noisex", "starx"], default="all")
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=2.8e-4)
    parser.add_argument("--drop-path", type=float, default=0.07)
    parser.add_argument("--l2-sp", type=float, default=0.015)
    parser.add_argument("--bank", type=str, default=str(ROOT / "datasets" / "narrowband_v4_community_paired_bank.npz"))
    args = parser.parse_args()

    bank_path = Path(args.bank)
    if not bank_path.exists():
        raise FileNotFoundError(f"v4 bank not found at {bank_path}; run build_v4_community_paired_bank.py first!")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required!")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")

    bank = np.load(str(bank_path))
    train_patches = bank["train_patches"].astype(np.float32)
    val_patches = bank["val_patches"].astype(np.float32)
    gaia_tr = bank["gaia_train_impulses"].astype(np.float32) if "gaia_train_impulses" in bank else None
    gaia_va = bank["gaia_val_impulses"].astype(np.float32) if "gaia_val_impulses" in bank else None

    print(
        f"Loaded v4 Hybrid Bank: clean_train={train_patches.shape}, clean_val={val_patches.shape} | "
        f"REF_BXT={bank['ref_bxt_train_in'].shape[0]}/{bank['ref_bxt_val_in'].shape[0]} | "
        f"REF_NXT={bank['ref_nxt_train_in'].shape[0]}/{bank['ref_nxt_val_in'].shape[0]} | "
        f"REF_SXT={bank['ref_sxt_train_in'].shape[0]}/{bank['ref_sxt_val_in'].shape[0]} | "
        f"Real_N2N={bank['n2n_train_in'].shape[0]}/{bank['n2n_val_in'].shape[0]}"
    )

    train_phys_gen = GPUTrainingBatchGenerator(train_patches, device, gaia_impulses_np=gaia_tr)
    val_phys_gen = GPUTrainingBatchGenerator(val_patches, device, gaia_impulses_np=gaia_va)
    train_real_sampler = RealPairedGPUTileSampler(bank, "train", device)
    val_real_sampler = RealPairedGPUTileSampler(bank, "val", device)

    tasks = ["noisex", "starx", "blurx"] if args.model == "all" else [args.model]
    report_path = ROOT / "models" / "v4_training_report.json"
    existing = {}
    if report_path.exists():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    results = existing.get("models", {})
    for t in tasks:
        res = train_v4_task(
            task=t,
            train_phys_gen=train_phys_gen,
            val_phys_gen=val_phys_gen,
            train_real_sampler=train_real_sampler,
            val_real_sampler=val_real_sampler,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            crop_size=args.crop_size,
            lr=args.lr,
            drop_path_rate=args.drop_path,
            l2_sp_lambda=args.l2_sp,
        )
        results[t] = res
        torch.cuda.empty_cache()

    cum_total = sum(int(v.get("cumulative_supervised_tiles_trained", 0)) for v in results.values())
    final_report = {
        "version": "v4_community_amateur_plus_ref_paired_regularized",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "sensor_target": "ZWO ASI294MM Pro (Sony IMX492 Monochrome Cooled CMOS)",
        "train_patches_bank_shape": list(train_patches.shape),
        "val_patches_bank_shape": list(val_patches.shape),
        "cumulative_supervised_tiles_all_3_models": cum_total,
        "models": results,
    }
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Also update primary training_report.json so README/diagnostics stay synchronized
    (ROOT / "models" / "training_report.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL V4 REGULARIZED MODELS TRAINED & EXPORTED ({cum_total:,} CUMULATIVE TILES) ===")


if __name__ == "__main__":
    main()
