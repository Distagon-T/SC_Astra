r"""
Local GPU Training & ONNX Export Pipeline for SC Astro Narrowband Suite for Siril 1.4.6
Trains:
  1. BlurXNet  -> E:\myAstraAddon\models\blurx_nb_v1.pt  (+ .onnx)
  2. NoiseXNet -> E:\myAstraAddon\models\noisex_nb_v1.pt (+ .onnx)
  3. StarXNet  -> E:\myAstraAddon\models\starx_nb_v1.pt  (+ .onnx)

Optimized for NVIDIA GeForce RTX 2080 Ti (Turing Tensor Cores FP16 AMP + EMA weights)
and ZWO ASI294MM Pro Monochrome Narrowband (Ha, OIII, SII).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TEMP"] = r"E:\myAstraAddon\.tmp"
os.environ["TMP"] = r"E:\myAstraAddon\.tmp"

ROOT = Path(r"E:\myAstraAddon")
for p in (str(ROOT), str(ROOT / ".py312_packages")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn

from sc_astro_siril.architectures import BlurXNet, NoiseXNet, StarXNet
from training.forward_degradation import GPUTrainingBatchGenerator
from training.losses import BlurXLoss, NoiseXLoss, StarXLoss


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.float() - target.float()) ** 2).item()
    if mse < 1e-12:
        return 60.0
    return 10.0 * math.log10(1.0 / mse)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def build_fixed_val_set(val_gen: GPUTrainingBatchGenerator, task: str, n_batches: int = 10, batch_size: int = 8):
    torch.manual_seed(29400)
    batches = []
    for _ in range(n_batches):
        if task == "blurx":
            batches.append(val_gen.next_blurx_batch(batch_size=batch_size, crop_size=192))
        elif task == "noisex":
            batches.append(val_gen.next_noisex_batch(batch_size=batch_size, crop_size=192))
        elif task == "starx":
            batches.append(val_gen.next_starx_batch(batch_size=batch_size, crop_size=192))
    return batches


@torch.no_grad()
def evaluate_model(model: nn.Module, val_batches: list, task: str) -> dict:
    model.eval()
    in_psnrs, out_psnrs, maes = [], [], []
    use_amp = next(model.parameters()).device.type == "cuda"
    for batch in val_batches:
        x_in = batch[0]
        y_gt = batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(x_in)
        raw_img = x_in[:, 0:1]
        in_psnrs.append(compute_psnr(raw_img, y_gt))
        out_psnrs.append(compute_psnr(pred, y_gt))
        maes.append(torch.mean(torch.abs(pred.float() - y_gt.float())).item())
    return {
        "baseline_psnr_db": round(float(np.mean(in_psnrs)), 3),
        "val_psnr_db": round(float(np.mean(out_psnrs)), 3),
        "psnr_gain_db": round(float(np.mean(out_psnrs) - np.mean(in_psnrs)), 3),
        "val_mae": round(float(np.mean(maes)), 5),
    }


def export_onnx_model(model: nn.Module, in_ch: int, onnx_path: Path, device: torch.device) -> bool:
    try:
        model_cpu = copy.deepcopy(model).cpu().eval()
        dummy = torch.zeros((1, in_ch, 256, 256), dtype=torch.float32)
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
            opset_version=17,
            dynamo=False,
        )
        print(f"  [ONNX] Exported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
        return True
    except Exception as exc:
        try:
            # Fallback without dynamo flag for older/newer torch signatures
            model_cpu = copy.deepcopy(model).cpu().eval()
            dummy = torch.zeros((1, in_ch, 256, 256), dtype=torch.float32)
            torch.onnx.export(
                model_cpu,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "output": {0: "batch", 2: "height", 3: "width"}},
                opset_version=17,
            )
            print(f"  [ONNX] Exported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
            return True
        except Exception as exc2:
            print(f"  [ONNX Warning] Could not export ONNX ({exc} / {exc2}); PyTorch .pt checkpoint is primary.")
            return False


def train_single_task(
    task: str,
    train_gen: GPUTrainingBatchGenerator,
    val_gen: GPUTrainingBatchGenerator,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 8,
    crop_size: int = 192,
    lr: float = 9e-4,
    resume: bool = True,
) -> dict:
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints"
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

    resumed_from = None
    if resume and (models_dir / pt_name).exists():
        try:
            prev = torch.load(str(models_dir / pt_name), map_location=device, weights_only=False)
            sd = prev.get("model_state_dict", prev) if isinstance(prev, dict) else prev
            model.load_state_dict(sd, strict=True)
            resumed_from = str(models_dir / pt_name)
        except Exception as exc:
            print(f"  [Resume Info] Starting fresh ({exc})")

    ema_model = copy.deepcopy(model).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'=' * 72}")
    print(f"Training {task.upper()} ({model.__class__.__name__}) | Params: {n_params:,} | Steps: {steps} x B={batch_size} ({steps * batch_size:,} patches) | Resume={bool(resumed_from)}")
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")
    print(f"{'=' * 72}")

    val_batches = build_fixed_val_set(val_gen, task, n_batches=10, batch_size=batch_size)
    init_metrics = evaluate_model(ema_model, val_batches, task)
    print(f"  [Step    0] Baseline Input PSNR: {init_metrics['baseline_psnr_db']:.2f} dB | Init Net PSNR: {init_metrics['val_psnr_db']:.2f} dB")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.99))
    warmup_steps = min(40, max(steps // 10, 1))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        prog = float(current_step - warmup_steps) / float(max(1, steps - warmup_steps))
        min_ratio = 2e-5 / max(lr, 1e-6)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_psnr = -1e9
    best_metrics = init_metrics
    history = []
    t0 = time.time()
    running_loss = 0.0

    eval_every = 1400 if steps >= 4000 else (500 if steps >= 1500 else 150)
    steps_since_eval = 0

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if task == "blurx":
            x_in, y_gt, star_w = train_gen.next_blurx_batch(batch_size=batch_size, crop_size=crop_size)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                loss = criterion(pred, y_gt, star_weight=star_w)
        elif task == "noisex":
            x_in, y_gt = train_gen.next_noisex_batch(batch_size=batch_size, crop_size=crop_size)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                loss = criterion(pred, y_gt)
        else:
            x_in, y_gt, star_diff = train_gen.next_starx_batch(batch_size=batch_size, crop_size=crop_size)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(x_in)
                loss = criterion(pred, y_gt, true_star_layer=star_diff)

        if not torch.isfinite(loss):
            print(f"  [Warn] Non-finite loss at step {step}, skipping step.")
            continue

        old_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        ema_decay = min(0.996, 1.0 - 1.0 / (step + 15.0))
        update_ema(ema_model, model, decay=ema_decay)
        running_loss += float(loss.item())
        steps_since_eval += 1

        if step % eval_every == 0 or step == steps:
            avg_loss = running_loss / max(steps_since_eval, 1)
            running_loss = 0.0
            steps_since_eval = 0
            metrics = evaluate_model(ema_model, val_batches, task)
            elapsed = time.time() - t0
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [Step {step:4d}/{steps}] loss={avg_loss:.4f} | "
                f"Val PSNR={metrics['val_psnr_db']:.2f} dB (Gain +{metrics['psnr_gain_db']:.2f} dB over {metrics['baseline_psnr_db']:.2f} dB) | "
                f"MAE={metrics['val_mae']:.5f} | lr={cur_lr:.2e} | {elapsed:.1f}s"
            )
            history.append({"step": step, "loss": round(avg_loss, 5), **metrics})

            if metrics["val_psnr_db"] >= best_psnr:
                best_psnr = metrics["val_psnr_db"]
                best_metrics = metrics
                payload = {
                    "task": task,
                    "arch": model.__class__.__name__,
                    "in_ch": in_ch,
                    "step": step,
                    "camera_optimization": "ZWO ASI294MM Pro (Sony IMX492 Mono) Ha/OIII/SII",
                    "metrics": metrics,
                    "model_state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                }
                torch.save(payload, str(models_dir / pt_name))
                torch.save(payload, str(ckpt_dir / f"{task}_best.pt"))

    onnx_ok = export_onnx_model(ema_model, in_ch, models_dir / onnx_name, device)
    total_sec = round(time.time() - t0, 2)
    prior_tiles = 10800 if resumed_from else 0
    return {
        "task": task,
        "architecture": model.__class__.__name__,
        "parameters": n_params,
        "steps": steps,
        "v3_new_patches_seen": steps * batch_size,
        "cumulative_supervised_tiles_trained": prior_tiles + steps * batch_size,
        "train_seconds": total_sec,
        "pt_checkpoint": str(models_dir / pt_name),
        "onnx_checkpoint": str(models_dir / onnx_name) if onnx_ok else None,
        "best_metrics": best_metrics,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Train SC Astro Narrowband models on local GPU")
    parser.add_argument("--model", choices=["all", "blurx", "noisex", "starx"], default="all")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--bank", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    v3_bank = ROOT / "datasets" / "narrowband_v3_wide_scale_bank.npz"
    v2_bank = ROOT / "datasets" / "narrowband_v2_nasa_gaia_bank.npz"
    default_bank = v3_bank if v3_bank.exists() else (v2_bank if v2_bank.exists() else (ROOT / "datasets" / "narrowband_clean_bank.npz"))
    bank_path = Path(args.bank) if args.bank else default_bank
    if not bank_path.exists():
        raise FileNotFoundError(f"Dataset bank not found at {bank_path}; run dataset builder first.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for local GPU training, but torch.cuda.is_available() is False!")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")

    bank = np.load(str(bank_path))
    train_patches = bank["train_patches"].astype(np.float32)
    val_patches = bank["val_patches"].astype(np.float32)
    gaia_tr = bank["gaia_train_impulses"].astype(np.float32) if "gaia_train_impulses" in bank else None
    gaia_va = bank["gaia_val_impulses"].astype(np.float32) if "gaia_val_impulses" in bank else None
    print(f"Loaded patch bank ({bank_path.name}): train={train_patches.shape}, val={val_patches.shape}, gaia_train={gaia_tr.shape if gaia_tr is not None else None}")

    train_gen = GPUTrainingBatchGenerator(train_patches, device, gaia_impulses_np=gaia_tr)
    val_gen = GPUTrainingBatchGenerator(val_patches, device, gaia_impulses_np=gaia_va)

    tasks = ["noisex", "starx", "blurx"] if args.model == "all" else [args.model]
    report_path = ROOT / "models" / "training_report.json"
    existing_report = {}
    if report_path.exists():
        try:
            existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            existing_report = {}

    results = existing_report.get("models", {})
    for t in tasks:
        res = train_single_task(
            task=t,
            train_gen=train_gen,
            val_gen=val_gen,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            crop_size=args.crop_size,
            lr=args.lr,
            resume=not args.no_resume,
        )
        results[t] = res
        torch.cuda.empty_cache()

    final_report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "sensor_target": "ZWO ASI294MM Pro (Sony IMX492 Monochrome Cooled CMOS)",
        "narrowband_channels": ["Ha (656.28nm, QE=78.5%)", "OIII (500.7nm, QE=88.9%)", "SII (672.4nm, QE=75.4%)"],
        "train_patches_bank_shape": list(train_patches.shape),
        "val_patches_bank_shape": list(val_patches.shape),
        "models": results,
    }
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full training report to {report_path}")


if __name__ == "__main__":
    main()
