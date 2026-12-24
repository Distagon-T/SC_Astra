"""Train a dedicated narrowband NoiseX model for weak-signal mono integrations.

Run from the repository root with python -m training.train_narrowband.
Only the diffuse texture split of the local bank is used; real evaluation
targets are never read. Physical positivity in empty sky (eliminating false
dark cracks), L2+Charbonnier multi-scale quiet-sky flatness up to 64 px
(eliminating OIII/SII mottling under Siril AutoStretch without TV staircasing),
and optical-PSF faint filament sharpness are jointly supervised.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from sc_astro_siril.narrowband_net import NarrowbandNet


def smooth(a, n):
    return F.avg_pool2d(a, n, 1, n // 2, count_include_pad=False)


def charbonnier(x, eps=0.025):
    return (x.square() + eps * eps).sqrt() - eps


def load_bank(data, split, device='cuda'):
    """Prepare crisp optical-PSF diffuse references with scrubbed quiet floors."""
    arr = data[split + '_patches_384']
    code = data[split + '_patches_fcode']
    extra = np.flatnonzero(np.isin(code, [0.25, 0.5, 0.75]))
    idx = np.concatenate([np.arange(len(arr)), extra, extra])
    patches = torch.from_numpy(arr[idx]).to(device)
    for i in range(0, len(idx), 64):
        p = patches[i:i + 64, None].float()
        # Gentle 3x3 optical anti-spike smoothing preserves 1.8-2 px nebula detail
        fine = 0.35 * p + 0.65 * smooth(p, 3)
        med = F.interpolate(
            smooth(smooth(F.avg_pool2d(p, 2), 3), 3),
            scale_factor=2,
            mode='bilinear',
            align_corners=False,
        )
        macro = F.interpolate(
            smooth(smooth(F.avg_pool2d(p, 8), 5), 5),
            scale_factor=8,
            mode='bilinear',
            align_corners=False,
        )
        gy = fine[:, :, 2:, 1:-1] - fine[:, :, :-2, 1:-1]
        gx = fine[:, :, 1:-1, 2:] - fine[:, :, 1:-1, :-2]
        grad = F.pad((gx.square() + gy.square() + 1e-10).sqrt(), (1, 1, 1, 1), mode='replicate')
        grad_s = smooth(smooth(grad, 5), 5)
        hi_dev = smooth((fine - macro).abs(), 9)
        q_grad = torch.quantile(grad_s.flatten(1), 0.25, dim=1)[:, None, None, None].clamp_min(1e-4)
        q_dev = torch.quantile(hi_dev.flatten(1), 0.25, dim=1)[:, None, None, None].clamp_min(1e-4)
        snr = torch.maximum(grad_s / (1.9 * q_grad), hi_dev / (2.2 * q_dev))
        gate = ((snr - 0.90) / 1.75).clamp(0.0, 1.0)
        gate = gate * gate * (3.0 - 2.0 * gate)
        sharp_ref = 0.78 * fine + 0.22 * med
        ref = gate * sharp_ref + (1.0 - gate) * macro
        patches[i:i + 64] = ref[:, 0].half()
    return patches


def batch(bank, count, n, filaments=False, faint=False):
    dev = bank.device

    def u(k=1):
        return torch.rand(count, k, 1, 1, device=dev)

    def rnd(k=1):
        return 2.0 * u(k) - 1.0

    t = torch.arange(n, device=dev)
    y = t[:, None] - n * 0.5
    x = t[None, :] - n * 0.5
    idx = torch.randint(len(bank), (count, 1, 1, 1), device=dev)
    ofs = torch.randint(bank.shape[-1] - n, (2, count, 1, 1, 1), device=dev)
    ref = bank[idx, ofs[0] + t[:, None], ofs[1] + t[None, :]].float()
    ref = ref - ref.quantile(0.15, dim=-1, keepdim=True).quantile(0.15, dim=-2, keepdim=True)
    ref = ref.clamp_min(0.0)
    ref = ref / ref.square().mean((2, 3), keepdim=True).clamp_min(1e-4).sqrt()
    ref = torch.where(u() < 0.5, ref.transpose(-2, -1), ref)
    ref = torch.where(u() < 0.5, ref.flip(-1), ref)

    # 34% genuine empty/ultra-quiet OIII sky fields; 66% non-negative diffuse emission nebulae.
    has_neb = (u() > 0.34).float()
    sky_neb = ref * torch.exp(5.35 * u() - 3.35) * has_neb

    # Physically realistic dark dust absorption ONLY attenuates existing positive nebula emission
    # (never digs non-physical negative razor cracks below 0-sigma empty sky!).
    angle = u(2) * 6.2831853
    along = angle.cos() * x + angle.sin() * y
    cross = -angle.sin() * x + angle.cos() * y
    cross = cross + rnd(2) * (0.48 * n) + along.square() * rnd(2) * 0.0032
    cross = cross + (along * (0.020 + 0.045 * u(2)) + rnd(2) * 3.1).sin() * (1.0 + 3.8 * u(2))
    fade = 0.62 + 0.38 * (along * (0.025 + 0.028 * u(2)) + rnd(2) * 3.1).cos()

    dust_w = 2.4 + u(1) ** 1.5 * 8.0
    dust_lane = (-0.5 * (cross[:, :1] / dust_w).square()).exp() * fade[:, :1] * (u(1) < 0.42)
    sky_neb = sky_neb * (1.0 - (0.35 + 0.50 * u(1)) * dust_lane).clamp_min(0.05)

    # Positive optical-PSF emission filaments (width >= 1.45 px, strictly positive emission!).
    em_w = 1.45 + u(2) ** 1.8 * 6.8
    em_ridge = (-0.5 * (cross / em_w).square()).exp() * fade
    sky_neb = sky_neb + (em_ridge * torch.exp(3.9 * u(2) - 1.75) * (u(2) < 0.44)).sum(1, keepdim=True)

    # Planar slow skyglow gradient (passes cleanly through the 140 px B-spline macro bypass).
    planar = (rnd() * x + rnd() * y) / n * (0.05 + 2.4 * u() ** 2.8) + rnd() * 1.1
    sky = sky_neb + planar

    # Preserve compact stellar PSFs on unseparated frames.
    r2 = (x - rnd(2) * 0.44 * n).square() + (y - rnd(2) * 0.44 * n).square()
    sky = sky + (((1.0 + r2 / (1.4 + u(2) * 20.0)).pow(-2.7)) * torch.exp(5.8 * u(2) - 0.3) * (u(2) < 0.14)).sum(
        1, keepdim=True
    )
    sky = sky.clamp(-15.0, 95.0)

    # Realistic ASI294MM Pro correlated mono stack noise across all scales (1..80 px):
    white = torch.randn_like(sky)
    a = u() * 0.92
    reg = F.avg_pool2d(torch.randn_like(sky), 2, 1, 1)[:, :, :n, :n] * 2.0
    noise = (1.0 - a.square()).sqrt() * white + a * reg
    noise = noise * (0.84 + u() * 0.46)
    for k, amplitude in ((4, 0.22), (8, 0.21), (16, 0.19), (32, 0.17), (64, 0.135)):
        m = max(3, round(n / k))
        patch = torch.randn(count, 1, m, m, device=dev)
        patch = F.interpolate(patch, size=(n, n), mode='bicubic', align_corners=False)
        noise = noise + patch * (0.035 + amplitude * u() ** 1.35)
    noise = noise + torch.randn(count, 1, n, 1, device=dev) * (0.085 * u() ** 2)
    noise = noise + torch.randn(count, 1, 1, n, device=dev) * (0.085 * u() ** 2)
    noise = noise + torch.randn_like(sky) * (torch.rand_like(sky) < 0.0025) * 1.8

    if filaments:
        # Paired counterfactual: positive optical-PSF weak emission filaments (plus dust absorption
        # ONLY where bright nebula exists), never negative trenches in empty sky!
        quiet_bg = u() < 0.50
        sky = torch.where(quiet_bg, planar, sky)
        w_inj = (1.40 + u(2) ** 1.85 * 4.8) if faint else (1.35 + u(2) ** 1.75 * 5.6)
        amp_pos = (0.45 + 1.05 * u(2) ** 1.5) if faint else (0.48 + 1.75 * u(2) ** 1.7)
        lane_inj = (-0.5 * (cross / w_inj).square()).exp() * (0.58 + 0.42 * fade)
        # Allow absorption lane ONLY on bright nebula half (!quiet_bg) and width >= 2.2 px
        allow_abs = (~quiet_bg) & (w_inj > 2.2) & (u(2) < 0.28)
        sig_each = torch.where(
            allow_abs,
            -torch.minimum(amp_pos, 0.45 * (sky - planar).clamp_min(0.0)) * lane_inj,
            amp_pos * lane_inj,
        )
        active = (u(2) < 0.65).float()
        active[:, :1] = 1.0  # guarantee at least 1 clean filament per paired sample
        sig = (sig_each * active).sum(1, keepdim=True)
        sky = torch.cat((sky, sky + sig), dim=0)
        noise = torch.cat((noise, noise), dim=0)

    return (sky + noise).contiguous(memory_format=torch.channels_last), sky


def loss(net, pair, filaments=False, faint=False):
    x, target = pair
    pred = net(x)
    err = pred - target

    # 1. Smooth Charbonnier full-field fidelity (eliminates TV staircasing / waxy plates!)
    local_contrast = (target - smooth(target, 9)).abs()
    wt = 1.0 + 1.8 * local_contrast.clamp_max(1.2)
    a = (charbonnier(err, 0.025) * wt)[:, :, 12:-12, 12:-12].mean()
    b = charbonnier(F.avg_pool2d(err, 6), 0.01).mean()
    c = charbonnier(F.avg_pool2d(err, 16), 0.008).mean()
    d_low = charbonnier(F.avg_pool2d(err, 32), 0.006).mean()

    # 2. Smooth 2-px gradient consistency (preserves optical edge crispness without 1-px shock cracks)
    g2 = F.avg_pool2d(err, 2)
    grad2 = charbonnier(g2[:, :, 2:] - g2[:, :, :-2], 0.015).mean()
    grad2 = grad2 + charbonnier(g2[:, :, :, 2:] - g2[:, :, :, :-2], 0.015).mean()

    # 3. Siril AutoStretch Quiet-Sky Multi-Scale Mottling Suppression (up to 63 px!)
    # Protect any >= 0.16 sigma structure with a 7-px moat; crush 1..63 px blotches in empty sky!
    activity = F.max_pool2d((target - smooth(target, 31)).abs(), 15, 1, 7)
    quiet = torch.exp(-(activity / 0.15).square())[:, :, 32:-32, 32:-32]
    e0 = err[:, :, 32:-32, 32:-32]
    e3 = smooth(err, 3)[:, :, 32:-32, 32:-32]
    e7 = smooth(err, 7)[:, :, 32:-32, 32:-32]
    e15 = smooth(err, 15)[:, :, 32:-32, 32:-32]
    e31 = smooth(err, 31)[:, :, 32:-32, 32:-32]
    e63 = smooth(err, 63)[:, :, 32:-32, 32:-32]

    def q_pen(band_err):
        return (quiet * (0.55 * band_err.abs() + 1.35 * band_err.square())).mean()

    sky_mottle = (
        0.55 * q_pen(e0 - e3)
        + 1.35 * q_pen(e3 - e7)
        + 1.75 * q_pen(e7 - e15)
        + 2.10 * q_pen(e15 - e31)
        + 2.30 * q_pen(e31 - e63)
    )
    # Extra asymmetric penalty against non-physical negative dips in quiet sky!
    neg_dip = (quiet * F.relu(-(e0 - e63) - 0.08).square()).mean()

    value = a + 0.36 * b + 0.30 * c + 0.28 * d_low + 0.22 * grad2 + 1.65 * sky_mottle + 2.5 * neg_dip

    if filaments:
        base_err, inj_err = err.chunk(2)
        ref_t, extra_t = target.chunk(2)
        delta_err = inj_err - base_err
        sig = extra_t - ref_t
        sig_w = sig.abs().clamp_max(1.2)
        response = (charbonnier(delta_err, 0.02) * (0.14 + 1.25 * sig_w))[:, :, 12:-12, 12:-12].mean()
        g_d = F.avg_pool2d(delta_err, 2)
        sharp_d = (
            charbonnier(g_d[:, :, 1:] - g_d[:, :, :-1], 0.015).mean()
            + charbonnier(g_d[:, :, :, 1:] - g_d[:, :, :, :-1], 0.015).mean()
        )
        bias = F.avg_pool2d(delta_err * sig, 24).abs().mean()
        w_r = 1.05 if faint else 0.80
        value = value + w_r * response + 0.32 * sharp_d + (3.8 if faint else 1.5) * bias
    return value


def export(net, out):
    axes = {2: 'height', 3: 'width'}
    torch.onnx.export(
        net.cpu().eval(),
        torch.zeros(1, 1, 256, 256),
        out.with_suffix('.onnx'),
        dynamo=False,
        opset_version=17,
        input_names=['input'],
        output_names=['clean'],
        dynamic_axes={'input': axes, 'clean': axes},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, default=Path('datasets/starless_v5/starless_v5_clean_bank.npz'))
    p.add_argument('--steps', type=int, default=13000)
    p.add_argument('--output', type=Path, default=Path('models/narrowband_new.pt'))
    p.add_argument('--batch', type=int, default=10)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--refine', type=Path, help='Fine-tune a saved model on paired faint injections')
    p.add_argument('--faint', action='store_true', help='Emphasize sub-sigma filaments during refinement')
    p.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'),
                   help='Training device (auto prefers CUDA, then Apple Silicon Metal MPS, then CPU)')
    args = p.parse_args()
    if args.faint and not args.refine:
        p.error('--faint requires --refine')
    if args.output.exists() or args.output.with_suffix('.onnx').exists():
        p.error('Use a fresh output path')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.device == 'auto':
        mps = getattr(getattr(torch, 'backends', None), 'mps', None)
        dev_str = 'cuda' if torch.cuda.is_available() else ('mps' if (mps and mps.is_built() and mps.is_available()) else 'cpu')
    else:
        dev_str = args.device
    use_cuda = dev_str == 'cuda'
    torch.manual_seed(31415 if args.refine else 20264)
    torch.set_num_threads(3)
    t = time.monotonic()
    mem_fmt = torch.channels_last if use_cuda else torch.contiguous_format
    net = NarrowbandNet().to(dev_str, memory_format=mem_fmt)
    with np.load(args.bank) as data:
        train = load_bank(data, 'train', device=dev_str)
        check = load_bank(data, 'val', device=dev_str)
    print('device', dev_str, 'texture counts including oversampling', len(train), len(check), flush=True)
    refine = args.refine is not None
    if refine:
        net.load_state_dict(torch.load(args.refine, map_location='cpu', weights_only=True)['model'])
    fixed = [batch(check, args.batch, args.size, True, args.faint) for _ in range(10)]
    opt = torch.optim.AdamW(net.parameters(), weight_decay=1e-4, fused=use_cuda)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00022 if refine else 0.0010,
        pct_start=0.06,
        total_steps=args.steps,
        final_div_factor=10,
    )
    scaler = torch.amp.GradScaler('cuda', init_scale=512, enabled=use_cuda)
    best = float('inf')
    history = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        paired = (step % 2 == 0) if refine else (step % 3 == 0)
        pair = batch(train, args.batch, args.size, paired, args.faint and paired)
        with torch.autocast('cuda', enabled=use_cuda):
            err = loss(net, pair, paired, args.faint and paired)
        scaler.scale(err).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        if step in (1, 50, 200, args.steps) or step % 500 == 0:
            with torch.no_grad(), torch.autocast('cuda', enabled=use_cuda):
                val = torch.stack([loss(net, v, True, args.faint) for v in fixed]).mean().item()
            print(f'{step} train {err.item():.5f} val {val:.5f} {time.monotonic() - t:.1f}s', flush=True)
            history.append(dict(step=step, train=err.item(), val=val))
            if val < best:
                best = val
                tmp = args.output.with_suffix('.partial')
                torch.save(dict(model=net.state_dict(), step=step, loss=best), tmp)
                tmp.replace(args.output)
            args.output.with_suffix('.json').write_text(json.dumps(history, indent=2))
    net.load_state_dict(torch.load(args.output, weights_only=True)['model'])
    export(net, args.output)


if __name__ == '__main__':
    main()
