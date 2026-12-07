"""S3: coupled sensing versus a fully decoupled control.

The test illustrates that independent scalar measurements of E_x and E_y leave an
independent global phase for each component. Their relative phase, and hence Stokes
S2 and S3, is not measurement-identifiable in this decoupled construction. The tested
cross-channel operator removes this specific ambiguity; no optimality claim is made."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_cdp as P
from core.quat_ops import quat_mul
from core.quat_metrics import quat_right_phase_align
torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def smooth_jones(H, W, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(H, W, 4, generator=g, device=dev)
    Z = torch.fft.fft2(torch.complex(z[..., 0::2], z[..., 1::2]).permute(2, 0, 1), norm="ortho")
    ky = torch.fft.fftfreq(H, device=dev).view(H, 1); kx = torch.fft.fftfreq(W, device=dev).view(1, W)
    Z = Z * torch.exp(-((ky ** 2 + kx ** 2) / (2 * 0.08 ** 2)))
    e = torch.fft.ifft2(Z, norm="ortho")
    x = torch.stack([e[0].real, e[0].imag, e[1].real, e[1].imag], dim=-1)
    return x / x.norm() * math.sqrt(H * W)


def stokes(x):
    Ex = torch.complex(x[..., 0], x[..., 1]); Ey = torch.complex(x[..., 2], x[..., 3])
    exy = Ex * Ey.conj()
    return torch.stack([Ex.abs()**2 + Ey.abs()**2, Ex.abs()**2 - Ey.abs()**2,
                        2*exy.real, 2*exy.imag], dim=-1)


def jones_err(xh, xt):  # SU(2)-gauge-aligned relative error on the Jones field
    q = quat_right_phase_align(xh.reshape(-1, 4), xt.reshape(-1, 4))
    return float((xh - quat_mul(xt, q.view(1, 1, 4))).norm() / xt.norm())


def stokes_err(xh, xt):  # relative error on the polarization state (gauge-INVARIANT S0)
    sh, st = stokes(xh), stokes(xt)
    return float((sh - st).norm() / st.norm())


# ---- decoupled control: scalar complex CDP on a single complex field ----
def cplx_cdp_recover(E, Lc, seed, T=800):
    H, W = E.shape
    g = torch.Generator(device=dev).manual_seed(seed)
    ang = 2*math.pi*torch.rand(Lc, H, W, generator=g, device=dev)
    m = torch.complex(torch.cos(ang), torch.sin(ang))
    b = (torch.fft.fft2(m*E.unsqueeze(0), norm="ortho")).abs()

    def fwd(z): return torch.fft.fft2(m*z.unsqueeze(0), norm="ortho")
    def adj(R): return (m.conj()*torch.fft.ifft2(R, norm="ortho")).sum(0)
    # spectral init
    z = torch.randn(H, W, dtype=torch.complex128, device=dev); z /= z.norm()
    w = b**2; w = w - w.mean()
    for _ in range(80):
        z = adj(w*fwd(z)); z /= z.norm()
    sc = (fwd(z).abs()**2).sum().clamp_min(1e-12); z *= torch.sqrt((b**2).sum()/sc)
    f = float(((fwd(z).abs()-b)**2).sum())
    for _ in range(T):
        Y = fwd(z); R = (Y.abs()-b)/Y.abs().clamp_min(1e-12)*Y; gr = adj(R)
        s = 1.0/Lc
        for _ in range(20):
            zn = z - s*gr; fn = float(((fwd(zn).abs()-b)**2).sum())
            if fn <= f - 0.25*s*float((gr.abs()**2).sum()) or s < 1e-12: break
            s *= 0.5
        z, f = zn, fn
    return z   # recovered up to a global phase


H = W = 24
x = smooth_jones(H, W, seed=3)
Ex = torch.complex(x[..., 0], x[..., 1]); Ey = torch.complex(x[..., 2], x[..., 3])

print("budget(real mags/pixel) | COUPLED jones_err / stokes_err | DECOUPLED jones_err / stokes_err")
for budget in [8, 16, 24]:
    # coupled: L analyzer measurements
    d = P.random_su2_masks(budget, H, W, device=dev, seed=0)
    a = P.random_analyzers(budget, device=dev, seed=0)
    b = P.measure(x, d, a)
    xc = P.amplitude_flow(d, a, b, T=800, mu=1.0)
    # decoupled: Lc per component, 2*Lc = budget
    Lc = budget // 2
    Exh = cplx_cdp_recover(Ex, Lc, seed=10)
    Eyh = cplx_cdp_recover(Ey, Lc, seed=20)
    xd = torch.stack([Exh.real, Exh.imag, Eyh.real, Eyh.imag], dim=-1)
    print(f"   budget={budget:2d}  | coupled  {jones_err(xc,x):.2e} / {stokes_err(xc,x):.2e}"
          f"  | decoupled {jones_err(xd,x):.2e} / {stokes_err(xd,x):.2e}")
