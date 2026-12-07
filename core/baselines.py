"""
Training-free baselines for vectorial PR (the non-learned competitors to the learned
unrolled prior). All use the SAME fixed quaternion forward (core/pol_batched), so the
comparison isolates the prior, not the physics.

  * amplitude_flow      : no-prior first-order solver (the floor; also in modify_train).
  * pnp_tv              : plug-and-play proximal gradient with an isotropic-TV denoiser
                          (the hand-crafted-prior competitor: does a LEARNED prior beat a
                          standard training-free prior in the under-determined regime?).

(A proper vFP-style Gauss-Newton -- explicit Jacobian + linear solve per step -- is not
included here to avoid mislabeling a rescaled first-order step as second-order; add it as a
dedicated implementation if an abundant-L classical baseline is needed.)

Jones field x is (B,H,W,4) real = (Re Ex, Im Ex, Re Ey, Im Ey).
"""
from __future__ import annotations
import torch
from core import pol_batched as PB


def amplitude_flow(d, a, b, T=400, n_init=80):
    x = PB.spectral_init(d, a, b, n_iter=n_init); L = d.shape[1]
    for _ in range(T):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


def _grad_xy(u):
    """Forward differences of u (B,4,H,W) -> (gx, gy), Neumann (zero at the far border)."""
    gx = torch.zeros_like(u); gy = torch.zeros_like(u)
    gx[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
    gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    return gx, gy


def _div_xy(px, py):
    """Adjoint (negative divergence) matching _grad_xy."""
    dx = torch.zeros_like(px); dy = torch.zeros_like(py)
    dx[..., :, 1:] = px[..., :, 1:] - px[..., :, :-1]; dx[..., :, 0] = px[..., :, 0]
    dy[..., 1:, :] = py[..., 1:, :] - py[..., :-1, :]; dy[..., 0, :] = py[..., 0, :]
    return dx + dy


def tv_denoise(x, weight=0.02, n_iter=20, eps=1e-6, step=0.2):
    """Isotropic smoothed-TV denoising of each Jones channel (gradient descent on
    1/2||u-x||^2 + weight * sum sqrt(gx^2+gy^2+eps^2)). x (B,H,W,4) -> (B,H,W,4)."""
    x0 = x.permute(0, 3, 1, 2).contiguous()                     # (B,4,H,W)
    u = x0.clone()
    for _ in range(n_iter):
        gx, gy = _grad_xy(u)
        mag = torch.sqrt(gx**2 + gy**2 + eps)
        tv_grad = -_div_xy(gx / mag, gy / mag)
        u = u - step * ((u - x0) + weight * tv_grad)
    return u.permute(0, 2, 3, 1).contiguous()


def pnp_tv(d, a, b, K=200, eta=1.0, tv_weight=0.02, tv_iter=10, n_init=80):
    """PnP proximal gradient: alternate amplitude data-consistency and a TV denoiser.
    The training-free hand-crafted-prior baseline."""
    x = PB.spectral_init(d, a, b, n_iter=n_init); L = d.shape[1]
    for _ in range(K):
        x = x - (eta / L) * PB.amp_grad(x, d, a, b)             # data consistency
        x = tv_denoise(x, weight=tv_weight, n_iter=tv_iter)     # prox (denoiser)
    return x
