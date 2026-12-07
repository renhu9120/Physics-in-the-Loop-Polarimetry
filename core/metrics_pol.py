"""Polarization metrics: Stokes / DoLP / AoLP + gauge-aware Jones PSNR.
For analyzer measurements the recovery gauge is the global sign +-1; Stokes (and DoLP,
DoP, AoLP) are sign-invariant and compared directly, while the Jones field is compared
after sign alignment. A full-SU(2) alignment is provided for the combined-modulus case.
"""
from __future__ import annotations
import math
import torch
from core.pol_batched import qmul, qconj


def stokes(x):
    """x (...,4) -> S (...,4) = (S0,S1,S2,S3)."""
    Ex = torch.complex(x[..., 0], x[..., 1]); Ey = torch.complex(x[..., 2], x[..., 3])
    exy = Ex * Ey.conj()
    return torch.stack([Ex.abs()**2 + Ey.abs()**2, Ex.abs()**2 - Ey.abs()**2,
                        2*exy.real, 2*exy.imag], dim=-1)


def dolp(x, eps=1e-8):
    S = stokes(x)
    return (S[..., 1]**2 + S[..., 2]**2).sqrt() / S[..., 0].clamp_min(eps)


def aolp(x):
    S = stokes(x)
    return 0.5 * torch.atan2(S[..., 2], S[..., 1])               # in (-pi/2, pi/2]


def align_sign(xh, xt):
    """Per-sample global sign alignment (analyzer gauge). xh,xt (B,H,W,4)."""
    s = torch.sign((xh * xt).flatten(1).sum(dim=1)).view(-1, 1, 1, 1)
    return xh * s


def align_su2(xh, xt, eps=1e-12):
    """Per-sample optimal right-quaternion alignment q=argmin||xh - xt q|| (combined case)."""
    s = qmul(qconj(xt), xh).flatten(1, -2).sum(dim=1)            # (B,4)
    q = s / s.norm(dim=-1, keepdim=True).clamp_min(eps)
    return qmul(xt, q.view(-1, 1, 1, 4))


def psnr_jones(xh, xt, gauge="sign", eps=1e-12):
    xa = align_sign(xh, xt) if gauge == "sign" else align_su2(xh, xt)
    out = []
    for i in range(xh.shape[0]):
        mse = ((xa[i] - xt[i])**2).mean().clamp_min(1e-20)
        peak = (xt[i]**2).mean().clamp_min(1e-20)                # signal-relative PSNR
        out.append(10 * math.log10(float(peak / mse)))
    return out


def stokes_rmse(xh, xt):
    """Relative RMSE on the full Stokes vector (sign-invariant), per sample."""
    Sh, St = stokes(xh), stokes(xt)
    out = []
    for i in range(xh.shape[0]):
        out.append(float(((Sh[i]-St[i])**2).mean().sqrt() / (St[i]**2).mean().sqrt().clamp_min(1e-12)))
    return out


def dolp_psnr(xh, xt):
    Dh, Dt = dolp(xh), dolp(xt)
    out = []
    for i in range(xh.shape[0]):
        mse = ((Dh[i]-Dt[i])**2).mean().clamp_min(1e-20)
        out.append(10 * math.log10(float(1.0 / mse)))            # DoLP in [0,1], peak=1
    return out


def aolp_err(xh, xt):
    """Mean angular error (radians), weighted by DoLP (AoLP undefined at zero polarization)."""
    Ah, At = aolp(xh), aolp(xt); w = dolp(xt)
    out = []
    for i in range(xh.shape[0]):
        dphi = Ah[i] - At[i]
        dphi = torch.atan2(torch.sin(2*dphi), torch.cos(2*dphi)) / 2   # wrap to (-pi/2,pi/2]
        out.append(float((w[i]*dphi.abs()).sum() / w[i].sum().clamp_min(1e-8)))
    return out


def summary(xh, xt, gauge="sign"):
    import numpy as np
    return {"psnr": float(np.mean(psnr_jones(xh, xt, gauge))),
            "stokes_rmse": float(np.mean(stokes_rmse(xh, xt))),
            "dolp_psnr": float(np.mean(dolp_psnr(xh, xt))),
            "aolp_err": float(np.mean(aolp_err(xh, xt)))}
