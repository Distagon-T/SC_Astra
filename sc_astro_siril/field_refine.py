"""Confidence-weighted diffuse reconstruction and linear stellar photometry."""
import numpy as np
import torch
from torch.nn import functional as F


def ramp(x):
    u = x.clamp(0, 1)
    return u*u*(3 - 2*u)


def blur(t, sigma):
    """Low pass with decimation for large support. Input shape C,H,W."""
    factor = 1
    while sigma / factor >= 3.8:
        factor *= 2
    x = t.unsqueeze(0)
    if factor > 1:
        x = F.avg_pool2d(x, factor, factor, ceil_mode=True)
    s = sigma / factor
    n = int(2.8*s+.5)
    k = torch.arange(-n, n+1, device=t.device, dtype=t.dtype)
    k = torch.softmax(-.5*(k/s)**2, dim=0)
    x = x.reshape(-1, 1, *x.shape[2:])
    x = F.conv2d(F.pad(x, (n,n,0,0), mode='replicate'), k.view(1,1,1,-1))
    x = F.conv2d(F.pad(x, (0,0,n,n), mode='replicate'), k.view(1,1,-1,1))
    if factor > 1:
        x = F.interpolate(x, scale_factor=factor, mode='bilinear', align_corners=False)
    return x[:, 0, :t.shape[1], :t.shape[2]]


def enlarge(t, rad):
    return F.max_pool2d(F.max_pool2d(t, (2*rad+1,1), 1, (rad,0)),
                        (1,2*rad+1), 1, (0,rad))


def fill(image, trust):
    """Only discard unusable samples. Use nearby support before wider scales."""
    stack = torch.cat([trust, image * trust])
    out = None
    for s in (112, 56, 28, 14, 7, 3.5):
        z = blur(stack, s)
        estimate = z[1:] / z[:1].clamp_min(1e-6)
        if out is None:
            out = estimate
        else:
            out = torch.lerp(out, estimate, ramp((z[:1]-.07)/.36))
    return torch.lerp(out, image, trust)


def lum(x):
    return .20*x[0:1]+.41*x[1:2]+.39*x[2:3]


def finish_tile(raw, net, wing, core):
    # Flux units in this module are 1e-4. Measure star significance against
    # the diffuse estimate, allowing shot variance to rise in the bright parts.
    a = raw - wing
    n = net.clamp(-2, 150)
    signal = lum(n).clamp_min(0)
    sigma = (.111 + .016*signal + .023*lum(wing)).sqrt()
    resid = (lum(a-n) / (1+.18*signal)).clamp_min(0)
    # Reject core and undershoot in the *prediction*. Grow by a few px only
    # at bright sources, with gradual transitions between SNR classes.
    m = enlarge(ramp((resid-3)/5), 2)
    m = torch.maximum(m, enlarge(ramp((resid-13)/30), 4))
    m = torch.maximum(m, enlarge(ramp((resid-50)/145), 7))
    m = blur(m, 2.55)
    trust = 1 - torch.maximum(core, ramp(m*1.25))
    base = fill(n, trust.square())

    # Independent *sample* confidence for the residual. Normalized convolution
    # prevents stellar photons bleeding into the detail bands.
    d = a-base
    pos = lum(d) / sigma
    pk = blur(pos, .94)
    bad = torch.maximum(ramp((pk-1.55)/1.), ramp((pos-2.55)/1.3))
    bad = torch.maximum(bad, enlarge(ramp((pk-2.8)/3.), 2))
    bad = torch.maximum(bad, enlarge(ramp((pk-9.)/18), 4))
    good = (1-bad)*(1-core)
    scale = (.3 + .055*base.clamp_min(0)).sqrt()
    e = (d / scale).clamp(-2.9,2.9)*scale

    def measured(s, conf):
        z = blur(torch.cat((good, e * good)), s)
        return z[1:] / z[:1].clamp_min(.08) * ramp(z[:1]/conf)

    fine = measured(1.05,.82)
    mid = measured(2.65,.58)
    coarse = measured(6.,.48)
    # More measured bandwidth at dark-lane edges and in well-exposed gas.
    clean_lum = lum(base)
    edges = blur((clean_lum-blur(clean_lum, 5)).abs(), 4)
    snr = ramp((clean_lum-.05)/2.4)
    detail = torch.maximum(snr*.72, ramp((edges-.012)/.070))
    gain = torch.maximum(detail, ramp((base[:1]-.45)/3.)*.60)
    fine_l = lum(fine-mid)
    mid_l = lum(mid-coarse)
    # Small achromatic noise floor comes from measured pixels only.
    micro = lum(e-fine) * good
    correction = (.05+.40*gain)*fine_l + (.12+.55*gain)*mid_l
    correction += (.012+.032*gain)*micro
    correction = correction + (.06+.23*gain)*(mid-coarse-mid_l)
    correction += (.1+.46*gain)*coarse
    sharpening = (base-blur(base, 3.4)) * (.12 + .29*gain)
    diffuse = base + correction + sharpening

    # Retain measured stellar colour at significant detections. Low-SNR wings
    # use a smooth estimate. In bright PSFs take the original core unchanged.
    residual = raw-diffuse-wing
    significance = lum(residual)/sigma
    match = blur(significance, 1.08)
    detect = ramp((match-1.15)/1.65)
    detect = torch.maximum(detect, blur(enlarge(ramp((match-3.)/3.),2),1.3))
    detect = torch.maximum(detect, ramp((lum(wing)-.8)/3.8))
    direct = ramp((significance-.9)/5.5)
    direct = torch.maximum(direct, ramp((lum(wing)-2.)/7.))
    local = blur(residual.clamp_max(3*sigma), .88)
    stars = wing + detect * torch.lerp(local, residual, direct)
    stars = stars.clamp_min(0)
    return diffuse, stars


@torch.inference_mode()
def refine(raw, net, wing, core, device='cuda', tile=1536):
    h,w = core.shape
    result = np.empty_like(raw)
    stars = np.empty_like(raw)
    margin = 320
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            sy, sx = max(0, y-margin), max(0, x-margin)
            def part(q):
                v = q[:, sy:y+tile+margin, sx:x+tile+margin]
                return torch.from_numpy(np.array(v, dtype='f', order='C', copy=True)).to(device)
            d,s = finish_tile(*map(part, (raw,net,wing,core[None])))
            for src, dest in [(d,result), (s,stars)]:
                dest[:,y:y+tile,x:x+tile] = src[:, y-sy:y-sy+tile,x-sx:x-sx+tile].cpu().numpy()
        print('Refined',min(h,y+tile),'/',h,flush=True)
    return result, stars
