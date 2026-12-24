"""Train an integration-specific RGB diffuse estimator on independent sky and texture patches.

Run from the project root with python -m training.train_field_rgb INPUT.fit.
The validation split holds out both texture crops and detector strips.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from torch.nn import functional as F

from sc_astro_siril.field_rgb import FieldNet, encode, pedestal


def sky_patches(image, size=160):
    # Keep the actual interpolation kernel, faint stars, SCNR covariance and colour.
    # Exclude bright nebulosity and broad scattered light from the noise distribution.
    _, h, w = image.shape
    zero = pedestal(image)
    train, val = [], []
    for y in range(0, h - size, size):
        for x in range(0, w - size, size):
            a = (image[:, y:y+size, x:x+size].astype('f') - zero) * 1e4
            small = a.reshape(3, 5, size//5, 5, size//5)
            grid = np.median(small, axis=(2, 4))
            if np.max(abs(np.median(grid, axis=(1, 2)))) > .8 or grid[1].std() > .33:
                continue
            # Exclude stellar peaks and their nearest wings from the zero point only.
            sel = (a[1] < np.median(a[1]) + 1.5) & (a[2] < np.median(a[2]) + 1.5)
            sel = F.avg_pool2d(torch.from_numpy(sel.astype('f'))[None], 7, 1, 3)[0].numpy() > .999
            if sel.mean() < .45:
                continue
            a -= a[:, sel].mean(axis=1)[:, None, None]
            (val if x < 5 * size else train).append(a)
    if min(len(train), len(val)) < 8:
        raise ValueError('Insufficient flat sky in this integration')
    return np.stack(train), np.stack(val)


def batch(sky, bank, count=12, n=128, fine_tune=True):
    dev = sky.device

    def uniform(c=1):
        return torch.rand(count, c, 1, 1, device=dev)

    def samples(data, num):
        idx = torch.randint(len(data), (num,), device=dev)
        offset = torch.randint(data.shape[-1] - n + 1, (2, num, 1, 1), device=dev)
        t = torch.arange(n, device=dev)
        return data[idx[:, None, None], :, offset[0] + t[:, None],
                    offset[1] + t].permute(0, 3, 1, 2).float()

    stars = samples(sky, count)
    patches = samples(bank, 2*count)
    detail = F.avg_pool2d(patches, 3, 1, 1, count_include_pad=False)
    if fine_tune:
        a, b = (.6 * patches + .4 * detail).chunk(2)
        a = a + uniform() * (a - F.avg_pool2d(a, 9, 1, 4, count_include_pad=False))
    else:
        a, b = detail.chunk(2)
    # Vary emission / continuum ratio and local contrast independently.
    red = torch.tensor([1., .32, .27], device=dev)[None, :, None, None]
    colour = (uniform(3) * .45 + .76) * (1 - uniform() * (1 - red))
    contrast = (uniform() * 4.3 - 1.5).exp()
    diffuse = (a - a.mean((2, 3), keepdim=True)) * contrast
    diffuse += uniform() ** 6 * 14 + uniform() * 1.6 - .65
    truth = diffuse * colour + (uniform(3) - .48) * .92
    truth += (b - .2) * (uniform(3) - .35) * (uniform() ** 2 * 6)
    truth = truth.clamp_min(-1.5)
    # Additional shot variance in (1e-4)^2 per unit signal. The sky term is empirical.
    alpha = torch.tensor([.098, .055, .019], device=dev)[None, :, None, None]
    shot = F.avg_pool2d(torch.randn_like(truth), 2, 1, 1)[:, :, :n, :n] * 2
    obs = truth + stars + shot * (truth.relu() * alpha).sqrt() * (.55 + .6 * uniform())
    if not fine_tune:
        return (encode(obs).contiguous(memory_format=torch.channels_last), encode(truth),
                torch.ones_like(obs[:, :1]))
    # Teach the estimator to handle bright, partly saturated residual PSFs after
    # an independent large-radius wing fit. Do not train on entire halo disks.
    t = torch.arange(n, device=dev)
    dx = (t[None, None, None, :] - n * (.2 + .6 * uniform())) / (1.1 + .85 * uniform())
    dy = (t[None, None, :, None] - n * (.2 + .6 * uniform())) / (1.1 + .85 * uniform())
    r2 = (dx + .32 * uniform(3)).square() + (dy + .32 * uniform(3)).square()
    psf = (uniform() * 7 + 3).exp() * (.25 + uniform(3)) * (uniform() < .6)
    obs += psf * ((1 + r2 / 4).pow(-3.9) + .0004 * (1 + r2 / 30).pow(-2))
    weight = (1 + 5 * F.max_pool2d((obs - truth).mean(1, keepdim=True)
                                   .sub(1.8).clamp(0, 1), 9, 1, 4))
    return encode(obs).clamp_max(5).contiguous(memory_format=torch.channels_last), encode(truth), weight


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--bank', type=Path, default=Path('datasets/starless_v5/starless_v5_clean_bank.npz'))
    p.add_argument('--steps', type=int)
    p.add_argument('--initialize', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    fine_tune = args.initialize is not None
    args.steps = args.steps or (8000 if fine_tune else 6000)
    args.output = args.output or Path('models/field_rgb_ic434_detail.pt' if fine_tune
                                      else 'models/field_rgb_ic434.pt')
    if args.output.exists():
        p.error('Use a new --output path to keep existing weights')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1919)
    torch.set_num_threads(2)
    t0 = time.time()
    device = torch.device('cuda')
    net = FieldNet().to(device, memory_format=torch.channels_last)
    if args.initialize:
        net.load_state_dict(torch.load(args.initialize, map_location='cpu', weights_only=True)['model'])
    train, val = sky_patches(fits.getdata(args.source))
    print('Sky train and validation', train.shape, val.shape, flush=True)
    bank = np.load(args.bank)
    def data(x, k):
        return (torch.from_numpy(x).to(device).half(),
                torch.from_numpy(bank[k+'_patches_384'][:, None]).to(device))

    samples = data(train, 'train')
    check = data(val, 'val')
    fixed = [batch(*check, fine_tune=fine_tune) for _ in range(6)]
    opt = torch.optim.AdamW(net.parameters(), lr=7e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4 if args.initialize else 1.1e-3,
                        pct_start=.06, total_steps=args.steps, final_div_factor=5)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    best = float('inf')
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        x, y, weight = batch(*samples, fine_tune=fine_tune)
        with torch.autocast('cuda', dtype=torch.float16):
            pred = net(x)
        err = (pred - y)[:, :, 12:-12, 12:-12]
        weight = weight[:, :, 12:-12, 12:-12]
        low_weight, grad_weight = (.32, .36) if fine_tune else (.4, .12)
        loss = (err.abs() * weight).mean() / weight.mean() + low_weight * F.avg_pool2d(err, 8).abs().mean()
        loss += grad_weight * (err[:, :, 3:, :] - err[:, :, :-3, :]).abs().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        if step in (1, 50) or step % 250 == 0 or step == args.steps:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                metric = torch.stack([((net(v) - ref).abs() * w)[:, :, 16:-16, 16:-16].mean() / w.mean()
                                      for v, ref, w in fixed]).mean().item()
            print(f'{step}: loss {loss.item():.6f} val MAE {metric:.6f} {time.time()-t0:.1f}s', flush=True)
            if metric < best:
                best = metric
                torch.save(dict(model=net.state_dict(), step=step, mae=best), args.output)


if __name__ == '__main__':
    main()
