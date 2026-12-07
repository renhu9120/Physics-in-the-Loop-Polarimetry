"""
Controlled synthetic Jones generator for the architecture sanity (M1).

Construction mirrors the SPDataset Stokes->Jones surrogate (core/spdata.py): amplitudes
Ax, Ay plus a relative phase delta (which drives S2, S3) plus a common phase phi. The
only knob is whether the common phase is predictable:

  * common_phase="zero": phi == 0, so the target Stokes AND the full Jones field are known
    by construction. This isolates "can the unrolled architecture learn polarization
    structure in the under-determined regime" from "is the SPDataset random-phase
    surrogate the bottleneck". If M1 succeeds but the SPDataset run fails, the random
    common phase (modeling), not the architecture, is the limiter.
  * common_phase="random": same unpredictable smooth phase as the SPDataset surrogate
    (for an apples-to-apples control on the synthetic distribution).

Amplitudes reuse datagen._rand_patch so the spatial structure matches the rest of the
pipeline; nothing in the verified forward / network is touched.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from core import datagen as DG


def _lowdim_wavefront(size, dev, gen, scale=2.0):
    """Structured low-dimensional optical wavefront (tilt + defocus + astigmatism), i.e. a
    5-parameter aberration phase. Smooth and globally coherent, as in a real coherent
    system -- the physically relevant common phase, in contrast to high-entropy noise."""
    u = torch.linspace(-1, 1, size, device=dev).view(size, 1)
    v = torch.linspace(-1, 1, size, device=dev).view(1, size)
    c = torch.randn(5, generator=gen, device=dev)
    phi = (c[0] * u + c[1] * v + c[2] * (u**2 + v**2)
           + c[3] * (u**2 - v**2) + c[4] * (u * v))
    return scale * phi.expand(size, size)


def make_jones_batch_ctrl(B, size, dev, seed=0, common_phase="zero", phase_nmodes=5,
                          dtype=torch.float32):
    """-> x (B,size,size,4) Jones field. common_phase in {zero, lowdim, zernike, random}:
    zero=known constant; lowdim=structured 5-param aberration wavefront (real coherent
    system); zernike=phase_nmodes Zernike modes (complexity-continuum knob, n=5~lowdim);
    random=high-entropy smooth noise (the SPDataset surrogate's hardest feature)."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    xs = []
    for _ in range(B):
        p = DG._rand_patch(size, rng)
        Ax = torch.tensor(p[..., 0], device=dev, dtype=dtype) + 0.05
        Ay = torch.tensor(p[..., 1], device=dev, dtype=dtype) + 0.05
        delta = DG._smooth_phase(size, dev, gen).to(dtype)          # relative phase -> S2,S3
        if common_phase == "zero":
            phi = torch.zeros(size, size, device=dev, dtype=dtype)
        elif common_phase == "lowdim":
            phi = _lowdim_wavefront(size, dev, gen).to(dtype)
        elif common_phase == "zernike":
            from core.zernike import zernike_wavefront
            phi = zernike_wavefront(size, size, dev, gen, phase_nmodes).to(dtype)
        elif common_phase == "random":
            phi = DG._smooth_phase(size, dev, gen).to(dtype)
        else:
            raise ValueError(f"common_phase must be zero|lowdim|zernike|random, got {common_phase}")
        Ex = Ax * torch.exp(1j * phi.to(cdt))
        Ey = Ay * torch.exp(1j * (phi - delta).to(cdt))
        xs.append(torch.stack([Ex.real, Ex.imag, Ey.real, Ey.imag], dim=-1))
    x = torch.stack(xs)
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(size * size)
