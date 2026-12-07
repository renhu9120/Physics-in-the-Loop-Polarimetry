"""
Batched, autograd-friendly polarization-CDP forward (training engine for the unrolled
network). Per-sample masks/analyzers; dtype-agnostic (fp32 for training, fp64 for
checks). Mirrors core.pol_cdp (single image, fp64) but with a leading batch dim B.

x : (B,H,W,4) Jones field = quaternion (E_x = x[...,0]+i x[...,1], E_y = x[...,2]+i x[...,3])
d : (B,L,H,W,4) unit-quaternion SU(2) masks
a : (B,L,2) complex analyzer Jones vectors
y = Pi_a F(d (.) x) : (B,L,H,W) complex ;  b = |y|
"""
from __future__ import annotations
import torch


def qmul(p, q):  # dtype-agnostic Hamilton product (no fp64 assert)
    a, b, c, d = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    e, f, g, h = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack((a*e - b*f - c*g - d*h, a*f + b*e + c*h - d*g,
                        a*g - b*h + c*e + d*f, a*h + b*g - c*f + d*e), dim=-1)


def qconj(q):
    return q * torch.tensor([1., -1., -1., -1.], dtype=q.dtype, device=q.device)


def _sym(xq):
    return torch.complex(xq[..., 0], xq[..., 1]), torch.complex(xq[..., 2], xq[..., 3])


def _unsym(ex, ey):
    return torch.stack([ex.real, ex.imag, ey.real, ey.imag], dim=-1)


def A_forward(x, d, a=None):
    """x (B,H,W,4), d (B,L,H,W,4), a (B,L,2) complex|None.
    -> y (B,L,H,W) complex, or (FX,FY) if a is None."""
    xm = qmul(d, x.unsqueeze(1))                                  # (B,L,H,W,4)
    ex, ey = _sym(xm)
    FX = torch.fft.fft2(ex, norm="ortho"); FY = torch.fft.fft2(ey, norm="ortho")
    if a is None:
        return FX, FY
    ax = a[..., 0].unsqueeze(-1).unsqueeze(-1); ay = a[..., 1].unsqueeze(-1).unsqueeze(-1)
    return ax.conj() * FX + ay.conj() * FY                       # (B,L,H,W)


def measure(x, d, a=None):
    out = A_forward(x, d, a)
    if a is None:
        FX, FY = out
        return (FX.abs()**2 + FY.abs()**2).sqrt()
    return out.abs()


def _adjoint(R, d, a):
    ax = a[..., 0].unsqueeze(-1).unsqueeze(-1); ay = a[..., 1].unsqueeze(-1).unsqueeze(-1)
    ex = torch.fft.ifft2(ax * R, norm="ortho"); ey = torch.fft.ifft2(ay * R, norm="ortho")
    wm = _unsym(ex, ey)                                           # (B,L,H,W,4)
    return qmul(qconj(d), wm).sum(dim=1)                          # (B,H,W,4)


def amp_grad(x, d, a, b, eps=1e-8):
    """Quaternion data-consistency gradient of 1/2 sum_l || |A_l x| - b_l ||^2 (per sample)."""
    y = A_forward(x, d, a)
    R = (y.abs() - b) / y.abs().clamp_min(eps) * y
    return _adjoint(R, d, a)


def loss_amp(x, d, a, b):
    y = A_forward(x, d, a)
    return 0.5 * ((y.abs() - b) ** 2).flatten(1).sum(dim=1)       # (B,)


def spectral_init(d, a, b, n_iter=50, eps=1e-8, seed=0):
    B, L, H, W, _ = d.shape
    g = torch.Generator(device=d.device).manual_seed(seed)
    x = torch.randn(B, H, W, 4, generator=g, device=d.device, dtype=d.dtype)
    x = x / x.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1, 1)
    w = b ** 2; w = w - w.mean(dim=(1, 2, 3), keepdim=True)
    for _ in range(n_iter):
        x = _adjoint(w * A_forward(x, d, a), d, a)
        x = x / x.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1, 1)
    cur = (A_forward(x, d, a).abs()**2).flatten(1).sum(1).clamp_min(eps)
    tgt = (b**2).flatten(1).sum(1)
    return x * torch.sqrt(tgt / cur).view(-1, 1, 1, 1)
