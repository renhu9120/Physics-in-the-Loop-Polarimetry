"""S1: polarization-CDP forward self-consistency.
(a) numerically verify the amplitude-flow gradient (finite differences) and that the
gradient vanishes at the truth; (b) verify no-prior amplitude flow recovers a synthetic
Jones field (up to the global SU(2) gauge) in the over-determined / low-noise regime."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_cdp as P
from core.quat_ops import quat_mul
from core.quat_metrics import quat_right_phase_align
torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def smooth_jones(H, W, seed=0):
    """Synthetic Jones field with low-pass random complex components."""
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(H, W, 4, generator=g, device=dev)
    Z = torch.fft.fft2(torch.complex(z[..., 0::2], z[..., 1::2]).permute(2, 0, 1), norm="ortho")
    # low-pass mask
    ky = torch.fft.fftfreq(H, device=dev).view(H, 1); kx = torch.fft.fftfreq(W, device=dev).view(1, W)
    lp = torch.exp(-((ky ** 2 + kx ** 2) / (2 * 0.08 ** 2)))
    Z = Z * lp
    e = torch.fft.ifft2(Z, norm="ortho")
    x = torch.stack([e[0].real, e[0].imag, e[1].real, e[1].imag], dim=-1)
    return x / x.norm() * math.sqrt(H * W)            # normalize scale


def su2_dist(xh, xt):
    q = quat_right_phase_align(xh.reshape(-1, 4), xt.reshape(-1, 4))
    aligned = quat_mul(xt, q.view(1, 1, 4))
    return float((xh - aligned).norm() / xt.norm()), float(q[1:].norm())


H = W = 24
x = smooth_jones(H, W, seed=1)
L = 24
d = P.random_su2_masks(L, H, W, device=dev, seed=0)
a = P.random_analyzers(L, device=dev, seed=0)
b = P.measure(x, d, a)

# (a) gradient finite-difference check
g_an = P.amp_grad(x + 0.3 * torch.randn_like(x), d, a, b)   # at a perturbed point
xp = x + 0.3 * torch.randn_like(x)
g0 = P.amp_grad(xp, d, a, b)
eps = 1e-6
gfd = torch.zeros_like(x)
idx = [(0, 0, 0), (5, 7, 2), (10, 3, 1), (2, 9, 3)]        # spot-check a few entries
for (i, j, k) in idx:
    xpp = xp.clone(); xpp[i, j, k] += eps
    xpm = xp.clone(); xpm[i, j, k] -= eps
    gfd[i, j, k] = (float(P.loss_amp(xpp, d, a, b)) - float(P.loss_amp(xpm, d, a, b))) / (2 * eps)
rel = max(abs(float(g0[i, j, k]) - float(gfd[i, j, k])) / (abs(float(gfd[i, j, k])) + 1e-12) for (i, j, k) in idx)
g_at_truth = float(P.amp_grad(x, d, a, b).norm())
print(f"[grad check] FD rel_err={rel:.2e}   ||grad at truth||={g_at_truth:.2e}")

# (b) recovery (over-determined, noiseless)
for Ltest in [8, 16, 24]:
    d2 = P.random_su2_masks(Ltest, H, W, device=dev, seed=0)
    a2 = P.random_analyzers(Ltest, device=dev, seed=0)
    b2 = P.measure(x, d2, a2)
    xr = P.amplitude_flow(d2, a2, b2, T=800, mu=1.0)
    rerr, qimag = su2_dist(xr, x)
    psnr = -20 * math.log10(max(rerr, 1e-12))
    print(f"[recover L={Ltest:2d}] SU(2)-aligned rel_err={rerr:.2e}  (~{psnr:.1f} dB)  "
          f"align ||Im q||={qimag:.3f}")
