"""
Synthetic Jones-field generator for feasibility training/eval.
A Jones field x=(E_x,E_y) per pixel: amplitudes from natural-image channels (spatial
structure), smooth random phases (non-trivial, spatially correlated polarization).
Plus random norm-preserving masks and analyzer Jones vectors. Natural-image
roots are configured explicitly; a procedural texture is used if none exist.
"""
from __future__ import annotations
import os, glob, math
import numpy as np
import torch
from PIL import Image

# Data roots are configurable for portability. Priority:
#   1) UQPR_DATA (an os.pathsep-separated list of image directories)
#   2) dataset/ inside this public package
# If no images are found, a procedural texture keeps smoke checks self-contained.
def _default_dirs():
    env = os.environ.get("UQPR_DATA")
    if env:
        return [d for d in env.split(os.pathsep) if d]
    here = os.path.join(os.path.dirname(__file__), "..", "dataset")
    return [here]


_DATA_DIRS = _default_dirs()
_FILES = None


def _files():
    global _FILES
    if _FILES is None:
        fs = []
        for d in _DATA_DIRS:
            if not d or not os.path.isdir(d):
                continue
            for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff"):
                fs += glob.glob(os.path.join(d, "**", f"*.{ext}"), recursive=True)
        _FILES = sorted(set(fs))
        print(f"[datagen] found {len(_FILES)} training images in {_DATA_DIRS}", flush=True)
    return _FILES


def _rand_patch(size, rng):
    fs = _files()
    if fs:
        f = fs[rng.integers(len(fs))]
        im = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
        H, W, _ = im.shape
        if H >= size and W >= size:
            y = rng.integers(H - size + 1); x = rng.integers(W - size + 1)
            return im[y:y+size, x:x+size]
    # procedural fallback: smooth random texture
    g = rng.standard_normal((size, size, 3)).astype(np.float32)
    return np.clip(0.5 + 0.3 * g, 0, 1)


def _smooth_phase(size, dev, gen, bw=0.10):
    r = torch.randn(size, size, generator=gen, device=dev)
    R = torch.fft.fft2(r)
    ky = torch.fft.fftfreq(size, device=dev).view(size, 1); kx = torch.fft.fftfreq(size, device=dev).view(1, size)
    R = R * torch.exp(-((ky**2 + kx**2) / (2 * bw**2)))
    ph = torch.fft.ifft2(R).real
    ph = ph / ph.std().clamp_min(1e-6)
    return math.pi * ph                                          # phase in ~[-pi,pi]


def make_jones_batch(B, size, dev, seed=0, dtype=torch.float32):
    """-> x (B,size,size,4) Jones field."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    xs = []
    for _ in range(B):
        p = _rand_patch(size, rng)
        Ax = torch.tensor(p[..., 0], device=dev, dtype=dtype) + 0.05
        Ay = torch.tensor(p[..., 1], device=dev, dtype=dtype) + 0.05
        phx = _smooth_phase(size, dev, gen).to(dtype); phy = _smooth_phase(size, dev, gen).to(dtype)
        Ex = Ax * torch.exp(1j * phx.to(torch.complex64)) if dtype == torch.float32 else Ax * torch.exp(1j * phx.to(torch.complex128))
        Ey = Ay * torch.exp(1j * phy.to(torch.complex64)) if dtype == torch.float32 else Ay * torch.exp(1j * phy.to(torch.complex128))
        xs.append(torch.stack([Ex.real, Ex.imag, Ey.real, Ey.imag], dim=-1))
    x = torch.stack(xs)
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(size * size)


def make_masks(B, L, size, dev, seed=0, dtype=torch.float32, coupled=True):
    """Random SU(2) masks (B,L,size,size,4). coupled=False -> diagonal (no E_x,E_y mix)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    d = torch.randn(B, L, size, size, 4, generator=g, device=dev, dtype=dtype)
    if not coupled:
        d[..., 2] = 0; d[..., 3] = 0                            # kill j,k parts -> diagonal-ish
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def make_analyzers(B, L, dev, seed=0, dtype=torch.float32):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    r = torch.randn(B, L, 2, 2, generator=g, device=dev, dtype=dtype)
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    a = torch.complex(r[..., 0], r[..., 1]).to(cdt)
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def add_noise(b, sigma, kind="gaussian", gen=None):
    if sigma <= 0:
        return b
    if kind == "gaussian":
        n = torch.randn(b.shape, generator=gen, device=b.device, dtype=b.dtype)
        return (b + sigma * b.mean() * n).clamp_min(0.0)
    if kind == "poisson":
        I = b ** 2; scale = (1.0 / sigma**2) / I.mean().clamp_min(1e-12)
        return (torch.poisson(I * scale, generator=gen) / scale).clamp_min(0.0).sqrt()
    raise ValueError(kind)
