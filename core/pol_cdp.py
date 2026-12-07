"""
Polarization coded-diffraction forward model (vectorial / Jones-vector phase retrieval).

Signal: a Jones-vector field x = E_x + E_y j (quaternion field, shape (...,4) =
[Re Ex, Im Ex, Re Ey, Im Ey]). NO pure constraint: 4 real DOF/pixel (two complex Jones
components), as the physics dictates.

Forward (one config l): A_l x = Pi_{a_l} F( d_l (.) x ), b_l = |A_l x|, where
  - d_l : unit-quaternion mask field acting by left Hamilton multiplication.
    This is a mathematical norm-preserving cross-channel operator; it is not
    claimed to be a directly realizable passive Jones element.
  - F   : diffraction = ortho 2D FFT on E_x and E_y separately (symplectic);
  - Pi_{a_l} : analyzer (Jones vector a_l in C^2) projection ->
    y = conj(a_x) FX + conj(a_y) FY (complex scalar field, magnitude detected).
With a_l = None we measure the COMBINED total intensity |F(d_l (.) x)|_H =
sqrt(|FX|^2+|FY|^2), invariant under the global SU(2) gauge x -> x q (Prop. gauge).

Everything float64 / complex128.
"""
from __future__ import annotations
import torch
from core.quat_ops import quat_mul, quat_conj


def random_su2_masks(L, H, W, device="cpu", seed=None, dtype=torch.float64):
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    d = torch.randn(L, H, W, 4, generator=g, device=device, dtype=dtype)
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)        # unit quaternion = SU(2)


def random_analyzers(L, device="cpu", seed=None, dtype=torch.float64):
    """Random unit Jones vectors a_l in C^2, shape (L,2) complex."""
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    r = torch.randn(L, 2, 2, generator=g, device=device, dtype=dtype)   # (L,2,{re,im})
    a = torch.complex(r[..., 0], r[..., 1])                              # (L,2) complex
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _to_symplectic(xq):
    return torch.complex(xq[..., 0], xq[..., 1]), torch.complex(xq[..., 2], xq[..., 3])


def _from_symplectic(ex, ey):
    return torch.stack([ex.real, ex.imag, ey.real, ey.imag], dim=-1)


def A_forward(x, d, a=None):
    """x (H,W,4), d (L,H,W,4), a (L,2) complex or None.
    Returns y (L,H,W) complex (analyzer-projected field), or (FX,FY) if a is None."""
    xm = quat_mul(d, x.unsqueeze(0))                                  # (L,H,W,4)
    ex, ey = _to_symplectic(xm)
    FX = torch.fft.fft2(ex, norm="ortho")
    FY = torch.fft.fft2(ey, norm="ortho")
    if a is None:
        return FX, FY
    ax = a[:, 0].view(-1, 1, 1); ay = a[:, 1].view(-1, 1, 1)
    return ax.conj() * FX + ay.conj() * FY                            # (L,H,W) complex


def measure(x, d, a=None):
    """Phaseless measurement. analyzer: |y| (L,H,W); combined: sqrt(|FX|^2+|FY|^2)."""
    out = A_forward(x, d, a)
    if a is None:
        FX, FY = out
        return (FX.abs() ** 2 + FY.abs() ** 2).sqrt()
    return out.abs()


def _adjoint(R, d, a):
    """Adjoint of A_forward applied to measurement-domain residual R (L,H,W) complex
    (analyzer case) -> (H,W,4)."""
    ax = a[:, 0].view(-1, 1, 1); ay = a[:, 1].view(-1, 1, 1)
    FX_res = ax * R; FY_res = ay * R                                  # analyzer adjoint
    ex = torch.fft.ifft2(FX_res, norm="ortho")
    ey = torch.fft.ifft2(FY_res, norm="ortho")
    wm = _from_symplectic(ex, ey)                                     # (L,H,W,4)
    return quat_mul(quat_conj(d), wm).sum(dim=0)                      # (H,W,4)


def amp_grad(x, d, a, b, eps=1e-12):
    """Gradient of f(x)=1/2 sum_l || |A_l x| - b_l ||^2 (analyzer case)."""
    y = A_forward(x, d, a)
    R = (y.abs() - b) / y.abs().clamp_min(eps) * y
    return _adjoint(R, d, a)


def loss_amp(x, d, a, b):
    y = A_forward(x, d, a)
    return 0.5 * ((y.abs() - b) ** 2).sum()


def spectral_init(d, a, b, n_iter=100, eps=1e-12, seed=0):
    """Power method on the weighted (intensity) operator for a warm start."""
    L, H, W, _ = d.shape
    g = torch.Generator(device=d.device).manual_seed(seed)
    x = torch.randn(H, W, 4, generator=g, device=d.device, dtype=d.dtype)
    x = x / x.norm().clamp_min(eps)
    w = b ** 2; w = w - w.mean()                                      # centered weights
    for _ in range(n_iter):
        y = A_forward(x, d, a)
        x = _adjoint(w * y, d, a)
        x = x / x.norm().clamp_min(eps)
    y = A_forward(x, d, a)
    cur = (y.abs() ** 2).sum().clamp_min(eps); tgt = (b ** 2).sum()
    return x * torch.sqrt(tgt / cur)


def amplitude_flow(d, a, b, x0=None, T=600, mu=1.0, backtrack=True):
    """No-prior amplitude flow with backtracking (analyzer case)."""
    L = d.shape[0]
    x = spectral_init(d, a, b) if x0 is None else x0.clone()
    f = float(loss_amp(x, d, a, b))
    for t in range(T):
        gr = amp_grad(x, d, a, b)
        s = mu / L
        if backtrack:
            gn2 = float((gr * gr).sum())
            for _ in range(25):
                xn = x - s * gr; fn = float(loss_amp(xn, d, a, b))
                if fn <= f - 0.25 * s * gn2 or s < 1e-12:
                    break
                s *= 0.5
            x, f = xn, fn
        else:
            x = x - s * gr; f = float(loss_amp(x, d, a, b))
    return x
