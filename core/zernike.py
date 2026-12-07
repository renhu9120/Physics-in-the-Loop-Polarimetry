"""
Zernike wavefront basis for the PHASE-COMPLEXITY CONTINUUM (the F2 fix from external
review): turn the 3-point phase story (zero / lowdim / random) into a defined complexity
AXIS with an information-theoretic measure.

Complexity scalar = n_modes, the number of active Zernike aberration modes (Noll index
j=2,3,... skipping piston). Each mode is normalized to unit std on the grid and given an
i.i.d. Gaussian coefficient, so adding modes increases the effective dimension / entropy
of the common wavefront phi in a controlled way:

  * n_modes=5  ~ the paper's "lowdim" wavefront (tilt + defocus + astigmatism),
  * n_modes large (>= ~40) approaches a high-entropy field ~ the "random" control.

This lets us plot validation Stokes RMSE versus (n_modes, spectral_entropy(phi)) and study the
learnability boundary as a MONOTONE curve, not three hand-picked points.

`spectral_entropy` reports the normalized Shannon entropy of the angular power spectrum of
a realized phi (0 = single frequency, 1 = white) as the information-theoretic x-axis.
"""
from __future__ import annotations
import math
import torch


def _noll_sequence(jmax):
    """Noll-indexed (n, m) pairs for j=1..jmax (j=1 is piston (0,0))."""
    seq = []
    n = 0
    while len(seq) < jmax:
        # all m of radial degree n with parity n, in Noll's within-n ordering
        ms = [m for m in range(-n, n + 1) if (n - abs(m)) % 2 == 0]
        ms.sort(key=lambda m: (abs(m), m < 0))   # |m| ascending; for ties, +m before -m at even j
        for m in ms:
            seq.append((n, m))
            if len(seq) >= jmax:
                break
        n += 1
    return seq[:jmax]


def _radial(n, m, r):
    m = abs(m)
    R = torch.zeros_like(r)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * math.factorial(n - k)
             / (math.factorial(k) * math.factorial((n + m) // 2 - k)
                * math.factorial((n - m) // 2 - k)))
        R = R + c * r ** (n - 2 * k)
    return R


def _zernike_nm(n, m, r, th):
    R = _radial(n, m, r)
    if m >= 0:
        return R * torch.cos(m * th)
    return R * torch.sin(-m * th)


def zernike_modes(H, W, dev, n_modes):
    """(n_modes, H, W) Zernike basis (Noll j=2..n_modes+1, skipping piston), each
    zero-mean and unit-std on the [-1,1]^2 grid so all modes contribute comparable energy."""
    u = torch.linspace(-1, 1, H, device=dev).view(H, 1).expand(H, W)
    v = torch.linspace(-1, 1, W, device=dev).view(1, W).expand(H, W)
    r = torch.sqrt(u ** 2 + v ** 2)
    th = torch.atan2(v, u)
    noll = _noll_sequence(n_modes + 1)            # j=1..n_modes+1
    mats = []
    for (n, m) in noll[1:]:                        # skip piston (constant common phase)
        Z = _zernike_nm(n, m, r, th)
        Z = Z - Z.mean()
        mats.append(Z / Z.std().clamp_min(1e-6))
    return torch.stack(mats)                       # (n_modes,H,W)


def zernike_wavefront(H, W, dev, gen, n_modes, scale=2.0):
    """Structured wavefront = scale * sum_k c_k Z_k, c_k ~ N(0,1), normalized to unit std.
    Continuum knob is n_modes; n_modes=5 ~ the lowdim (tilt/defocus/astig) wavefront."""
    Z = zernike_modes(H, W, dev, n_modes)          # (n_modes,H,W)
    c = torch.randn(n_modes, generator=gen, device=dev).view(n_modes, 1, 1)
    phi = (c * Z).sum(0)
    return scale * phi / phi.std().clamp_min(1e-6)


def spectral_entropy(phi):
    """Normalized Shannon entropy in [0,1] of the 2D power spectrum of phi: a defined,
    architecture-free complexity measure for the realized common phase (0=single mode,
    1=white). Reported as the information-theoretic x-axis for the boundary curve."""
    P = torch.fft.fft2(phi - phi.mean()).abs() ** 2
    p = (P / P.sum().clamp_min(1e-12)).flatten()
    p = p[p > 0]
    H = -(p * p.log()).sum()
    return float(H / math.log(p.numel()))


if __name__ == "__main__":     # sanity: entropy rises monotonically with n_modes
    dev = "cpu"
    for nm in [1, 2, 5, 10, 20, 40, 80]:
        gen = torch.Generator(device=dev).manual_seed(0)
        es = [spectral_entropy(zernike_wavefront(96, 96, dev, gen, nm)) for _ in range(8)]
        print(f"n_modes={nm:3d}  spectral_entropy={sum(es)/len(es):.3f}")
