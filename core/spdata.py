"""
Princeton Spectro-polarimetric (SPDataset) data layer for vectorial PR.

SPDataset provides full-Stokes fields S=(S0,S1,S2,S3), NOT a coherent Jones field.
This module loads SPDataset .npy scenes and converts each pixel's Stokes vector into a
Jones-vector SURROGATE x=(Re Ex, Im Ex, Re Ey, Im Ey) so it can feed the coherent
polarization-CDP forward used everywhere else (core/pol_batched.py).

HONEST MODELING (must be disclosed in the paper):
  * Stokes is second-order (intensity) and carries NO coherent wavefront phase.
  * For partial polarization (DoP<1) there is no single Jones vector. We use the
    POLARIZED component P=sqrt(S1^2+S2^2+S3^2) and build a fully-polarized Jones
    surrogate that reproduces (P,S1,S2,S3) exactly:
        |Ex|^2=(P+S1)/2, |Ey|^2=(P-S1)/2, delta=atan2(S3,S2),
        arg(Ex)=phi (a SYNTHETIC smooth common wavefront phase), arg(Ey)=phi-delta.
    Round-trip Stokes->Jones->Stokes reproduces the polarized Stokes (see __main__).
  * The unpolarized residual (S0-P) is dropped (optionally returnable as a weight).
  => The polarization STATISTICS (DoP, AoLP, ellipticity, spatial structure) are REAL;
     the coherent wavefront phase is SYNTHETIC. Standard semi-synthetic computational-
     imaging setup (real object in a simulated coherent measurement).

SPDataset shapes (per the CVPR 2024 dataset card):
  trichromatic .npy : (H, W, 4, 3)   [Stokes x 3 color channels]
  hyperspectral .npy: (H, W, 4, 21)  [Stokes x 21 spectral bands]
Anomalous hyperspectral scene IDs should be excluded (pass exclude=[...]).
"""
from __future__ import annotations
import os, glob, math
import numpy as np
import torch

_SP_FILES = None


def list_sp_files(sp_root, exclude=None):
    """All SPDataset .npy scenes under sp_root (recursive), minus excluded basenames."""
    global _SP_FILES
    fs = sorted(glob.glob(os.path.join(sp_root, "**", "*.npy"), recursive=True))
    exclude = set(exclude or [])
    fs = [f for f in fs if os.path.splitext(os.path.basename(f))[0] not in exclude]
    _SP_FILES = fs
    print(f"[spdata] {len(fs)} SPDataset scenes under {sp_root}", flush=True)
    return fs


def _load_stokes(path, channel=0):
    """Load one scene -> Stokes (H,W,4) float32 for the selected color/band channel."""
    a = np.load(path).astype(np.float32)
    if a.ndim == 4:            # (H,W,4,C) trichromatic/hyperspectral
        a = a[..., channel]
    elif a.ndim == 3 and a.shape[-1] != 4 and a.shape[0] == 4:
        a = np.moveaxis(a, 0, -1)   # (4,H,W) -> (H,W,4) just in case
    assert a.shape[-1] == 4, f"expected last-dim Stokes=4, got {a.shape}"
    return a                   # (H,W,4)


def stokes_to_jones(S, gen=None, phase_mode="lowdim", smooth_bw=0.10, eps=1e-8, phase_nmodes=5,
                    phase_std=None):
    """Stokes (...,4) torch -> Jones surrogate (...,4)=[Re Ex,Im Ex,Re Ey,Im Ey] with a
    synthetic common phase. Reproduces the polarized Stokes exactly (Stokes is phase-
    invariant). phase_mode selects the common wavefront phi:
      * "lowdim"  : structured five-parameter synthetic wavefront used by the
                    main benchmark.
      * "zernike" : structured wavefront with phase_nmodes Zernike modes.
      * "random"  : Gaussian low-pass random field used in the phase-family study.
      * "zero"    : phi==0 (sanity)."""
    S0, S1, S2, S3 = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    P = torch.sqrt((S1 ** 2 + S2 ** 2 + S3 ** 2).clamp_min(0.0))
    ax = torch.sqrt(((P + S1) / 2).clamp_min(0.0))      # |Ex|
    ay = torch.sqrt(((P - S1) / 2).clamp_min(0.0))      # |Ey|
    delta = torch.atan2(S3, S2)                          # arg(Ex)-arg(Ey)
    H, W = S.shape[-3], S.shape[-2]
    if phase_mode == "zero":
        phi = torch.zeros(H, W, device=S.device, dtype=S.dtype)
    elif phase_mode == "lowdim":
        phi = _lowdim_wavefront(H, W, S.device, gen).to(S.dtype)
    elif phase_mode == "zernike":
        from core.zernike import zernike_wavefront
        phi = zernike_wavefront(H, W, S.device, gen, phase_nmodes,
                                scale=(2.0 if phase_std is None else phase_std)).to(S.dtype)
    elif phase_mode == "random":
        phi = _smooth_phase(H, W, S.device, gen, smooth_bw, std=phase_std).to(S.dtype)
    else:
        raise ValueError(f"phase_mode must be lowdim|zernike|random|zero, got {phase_mode}")
    phi = phi.expand(S.shape[:-1])
    cdt = torch.complex64 if S.dtype == torch.float32 else torch.complex128
    Ex = ax * torch.exp(1j * phi.to(cdt))
    Ey = ay * torch.exp(1j * (phi - delta).to(cdt))
    return torch.stack([Ex.real, Ex.imag, Ey.real, Ey.imag], dim=-1)


def _smooth_phase(H, W, dev, gen, bw, std=None):
    r = torch.randn(H, W, generator=gen, device=dev)
    R = torch.fft.fft2(r)
    ky = torch.fft.fftfreq(H, device=dev).view(H, 1); kx = torch.fft.fftfreq(W, device=dev).view(1, W)
    R = R * torch.exp(-((ky ** 2 + kx ** 2) / (2 * bw ** 2)))
    ph = torch.fft.ifft2(R).real
    return (math.pi if std is None else std) * ph / ph.std().clamp_min(1e-6)


def _lowdim_wavefront(H, W, dev, gen, scale=2.0):
    """Structured low-dimensional synthetic common phase (tilt, defocus,
    and astigmatism terms)."""
    u = torch.linspace(-1, 1, H, device=dev).view(H, 1)
    v = torch.linspace(-1, 1, W, device=dev).view(1, W)
    c = torch.randn(5, generator=gen, device=dev)
    phi = (c[0] * u + c[1] * v + c[2] * (u**2 + v**2)
           + c[3] * (u**2 - v**2) + c[4] * (u * v))
    return scale * phi.expand(H, W)


def make_jones_batch_sp(B, size, dev, sp_root, channel=0, exclude=None, seed=0,
                        phase_mode="lowdim", phase_nmodes=5, phase_bw=0.10, phase_std=None,
                        dtype=torch.float32):
    """Random-patch Jones batch from real SPDataset scenes (mirrors datagen.make_jones_batch).
    phase_mode: synthetic common wavefront (see stokes_to_jones); default "lowdim" (learnable).
    phase_nmodes: Zernike-mode count when phase_mode="zernike" (complexity-continuum knob).
    phase_bw: random-field bandwidth when phase_mode="random" (ensemble-dimensionality knob;
              higher bw -> more high-frequency content -> higher spectral entropy)."""
    fs = _SP_FILES if _SP_FILES is not None else list_sp_files(sp_root, exclude)
    if not fs:
        raise FileNotFoundError(f"No SPDataset .npy under {sp_root}. Set --sp_root correctly.")
    rng = np.random.default_rng(seed); gen = torch.Generator(device=dev).manual_seed(int(seed))
    xs = []
    for _ in range(B):
        S = _load_stokes(fs[rng.integers(len(fs))], channel)
        H, W, _ = S.shape
        y = rng.integers(max(1, H - size + 1)); x = rng.integers(max(1, W - size + 1))
        patch = torch.tensor(S[y:y+size, x:x+size], device=dev, dtype=dtype)   # (size,size,4)
        xs.append(stokes_to_jones(patch, gen=gen, phase_mode=phase_mode,
                                  phase_nmodes=phase_nmodes, smooth_bw=phase_bw,
                                  phase_std=phase_std))
    xb = torch.stack(xs)
    return xb / xb.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(size * size)


if __name__ == "__main__":   # synthetic round-trip self-test (no real data needed)
    torch.manual_seed(0)
    S = torch.rand(8, 8, 4); S[..., 0] = S[..., 1:].norm(dim=-1) + torch.rand(8, 8) * 0.3  # S0>=P
    x = stokes_to_jones(S)
    Ex = torch.complex(x[..., 0], x[..., 1]); Ey = torch.complex(x[..., 2], x[..., 3])
    exy = Ex * Ey.conj()
    Sr = torch.stack([Ex.abs()**2 + Ey.abs()**2, Ex.abs()**2 - Ey.abs()**2,
                      2*exy.real, 2*exy.imag], dim=-1)
    P = S[..., 1:].norm(dim=-1)
    err1 = (Sr[..., 1:] - S[..., 1:]).abs().max()          # S1,S2,S3 reproduced
    err0 = (Sr[..., 0] - P).abs().max()                    # Jones S0 == polarized P
    print(f"[self-test] max|S1,2,3 err|={float(err1):.2e}  max|S0-P err|={float(err0):.2e} "
          f"(both ~0 => Stokes->Jones surrogate is consistent)")
