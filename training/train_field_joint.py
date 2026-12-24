"""Train FieldNet with a stellar support head for linear RGB and mono integrations.

python -m training.train_field_joint
The input unit is twice the background noise in each plane. No target FITS is needed.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from sc_astro_siril.field_rgb import FieldNet, encode


def batch(bank, count=12, n=128):
    dev = bank.device

    def u(c=1):
        return torch.rand(count, c, 1, 1, device=dev)

    t = torch.arange(n, device=dev)
    offsets = torch.randint(bank.shape[-1]-n, (2, count, 3, 1, 1), device=dev)
    idx = torch.randint(len(bank), (count, 3, 1, 1), device=dev)
    patches = bank[idx, offsets[0]+t[:, None], offsets[1]+t].float()
    patches = .45*patches + .55*F.avg_pool2d(patches, 3, 1, 1, count_include_pad=False)
    patches += u() * (patches - F.avg_pool2d(patches, 9, 1, 4, count_include_pad=False))
    mix = u() ** 2
    diffuse = patches * mix + (1-mix)*patches[:, :1]
    amp = (u()*5.4-1.5).exp()*(.18+u(3))
    sky = (diffuse - diffuse.mean((2, 3), keepdim=True))*amp
    sky += (.3+u(3))*(u()**5*65 + u()*2-1) + u(3)-.5
    sky = sky.clamp(-6, 160)

    # Render subpixel elliptical Moffats using sparse splatting. Each batch spans
    # different sampling, density, registration error and chromatic seeing.
    k, r = 60, 20
    axis = torch.arange(-r, r+1, device=dev)
    rand = lambda: torch.rand(count, 1, k, 1, 1, device=dev)
    ix = torch.randint(n, (count, 1, k, 1, 1), device=dev) + axis
    iy = torch.randint(n, (count, 1, k, 1, 1), device=dev) + axis[:, None]
    dx = axis + rand() - .5 + .65*(u(3)[:, :, None]-.5)
    dy = axis[:, None] + rand() - .5 + .65*(u(3)[:, :, None]-.5)
    fwhm = (1.55+4.2*u()**1.5)*(.86+.28*u(3))
    beta = (2.1+3.7*u())[:, :, None]
    ell = (u()-.5)[:, :, None]*.55
    d2 = (dx+ell*dy).square() + (dy*(.85+.3*u()[:, :, None])).square()
    shape = (1+4*(2**(1/beta)-1)*d2/fwhm[:, :, None].square()).pow(-beta)
    brightness = (.08 + 1.3*torch.rand(count, 3, k, 1, 1, device=dev))
    peak = (rand()**3*9.1-.7).exp()*brightness*(rand() < u()[:, :, None]**1.8)
    inside = (ix>=0)&(iy>=0)&(ix<n)&(iy<n)
    index = (iy*n+ix).clamp(0, n*n-1).flatten(2)
    psf = torch.zeros_like(sky).flatten(2)
    psf.scatter_add_(2, index.expand(-1, 3, -1), (peak*shape*inside).flatten(2))
    psf = psf.view_as(sky)
    psf = torch.minimum(psf, (u()*4+4).exp())
    # Photon variance scales with the signal. Mix independent and interpolated noise.
    noise = torch.randn_like(sky)
    corr = F.avg_pool2d(torch.randn_like(sky), 2, 1, 1)[:, :, :n, :n]*2
    a = u(3)*.95
    noise = noise*(1-a*a).sqrt() + a*corr
    sigma = (.25 + (sky+psf).relu()*(.003+.11*u(3)**2)).sqrt()
    obs = sky + psf + sigma*noise*(.74+.52*u(3))
    mono = u() < .43
    obs, sky, psf = [torch.where(mono, v[:, :1], v) for v in (obs, sky, psf)]
    flux = psf.mean(1, keepdim=True)
    weight = 1+3*F.max_pool2d(flux.clamp(0, 1), 7, 1, 3)
    return (encode(obs).clamp(-3, 8).contiguous(memory_format=torch.channels_last),
            encode(sky), encode(flux).clamp_max(8), weight)


def loss(net, data):
    x, y, flux, weight = data
    pred = net(x)
    err = (pred[:, :3]-y)[:, :, 10:-10, 10:-10]
    wt = weight[:, :, 10:-10, 10:-10]
    star = (pred[:, 3:]-flux)[:, :, 10:-10, 10:-10]
    mae = ((err.abs()+.32*star.abs())*wt).mean()/wt.mean()
    return (mae + .3*F.avg_pool2d(err, 8).abs().mean()
            + .28*(err[:, :, 3:]-err[:, :, :-3]).abs().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, default=Path('datasets/starless_v5/starless_v5_clean_bank.npz'))
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--output', type=Path, default=Path('sc_astro_siril/weights/field_joint.pt'))
    p.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'))
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.device == 'auto':
        mps = getattr(getattr(torch, 'backends', None), 'mps', None)
        dev_str = 'cuda' if torch.cuda.is_available() else ('mps' if (mps and mps.is_built() and mps.is_available()) else 'cpu')
    else:
        dev_str = args.device
    use_cuda = dev_str == 'cuda'
    torch.manual_seed(4341)
    torch.set_num_threads(2)
    t0 = time.time()
    mem_fmt = torch.channels_last if use_cuda else torch.contiguous_format
    net = FieldNet(outputs=4).to(dev_str, memory_format=mem_fmt)
    with np.load(args.bank) as bank:
        train = torch.from_numpy(bank['train_patches_384']).to(dev_str)
        check = torch.from_numpy(bank['val_patches_384']).to(dev_str)
    fixed = [batch(check) for _ in range(10)]
    opt = torch.optim.AdamW(net.parameters(), fused=use_cuda)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.00092, pct_start=.07,
                                              total_steps=args.steps, final_div_factor=8)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024, enabled=use_cuda)
    best = float('inf')
    for step in range(1, args.steps+1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', enabled=use_cuda):
            err = loss(net, batch(train))
        scaler.scale(err).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        sch.step()
        if step in (1, 50, args.steps) or step % 500 == 0:
            with torch.no_grad(), torch.autocast('cuda', enabled=use_cuda):
                val = torch.stack([loss(net, v) for v in fixed]).mean().item()
            print(f'{step} train {err.item():.5f} val {val:.5f} {time.time()-t0:.1f}s', flush=True)
            if val < best:
                best = val
                torch.save(dict(model=net.state_dict(), step=step, loss=best), args.output)
    net.load_state_dict(torch.load(args.output, weights_only=True)['model'])
    net.cpu().eval()
    axes = {2:'height', 3:'width'}
    torch.onnx.export(net, torch.zeros(1, 3, 256, 256), args.output.with_suffix('.onnx'),
                      dynamo=False, opset_version=17, input_names=['image'], output_names=['layers'],
                      dynamic_axes={'image':axes, 'layers':axes})


if __name__ == '__main__':
    main()
