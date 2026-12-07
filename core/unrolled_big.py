"""
Scalable learned unrolled network for vectorial PR (cloud / A100). Same physics as
core/unrolled.py (quaternion data-consistency in the FIXED forward; learned REAL CNN
correction -> avoids the Q-LISTA trap), but with a high-capacity U-Net correction and
warm-start amplitude-flow initialization. All sizes configurable for scaling up.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from core import pol_batched as PB


def _flow_init(d, a, b, K):
    x = PB.spectral_init(d, a, b, n_iter=60)
    L = d.shape[1]
    for _ in range(K):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


class UNet(nn.Module):
    """Small configurable U-Net (cin->cout) for the learned correction."""
    def __init__(self, cin=12, cout=4, base=64, depth=3):
        super().__init__()
        self.depth = depth
        def cbr(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o),
                                 nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1),
                                 nn.GroupNorm(8, o), nn.ReLU(inplace=True))
        self.inc = cbr(cin, base)
        self.down = nn.ModuleList(); self.pool = nn.ModuleList()
        ch = base
        for _ in range(depth):
            self.pool.append(nn.Conv2d(ch, ch, 2, stride=2))
            self.down.append(cbr(ch, ch * 2)); ch *= 2
        self.up = nn.ModuleList(); self.upc = nn.ModuleList()
        for _ in range(depth):
            self.up.append(nn.ConvTranspose2d(ch, ch // 2, 2, stride=2))
            self.upc.append(cbr(ch, ch // 2)); ch //= 2
        self.outc = nn.Conv2d(base, cout, 3, padding=1)

    def forward(self, x):
        s = [self.inc(x)]
        h = s[0]
        for i in range(self.depth):
            h = self.down[i](self.pool[i](h)); s.append(h)
        for i in range(self.depth):
            h = self.up[i](h)
            h = self.upc[i](torch.cat([h, s[-2 - i]], dim=1))
        return self.outc(h)


class BigUnrolledQPR(nn.Module):
    def __init__(self, T=10, base=64, unet_depth=3, shared=True, kinit=40):
        super().__init__()
        self.T, self.kinit = T, kinit
        self.eta = nn.Parameter(torch.full((T,), 1.0))
        self.alpha = nn.Parameter(torch.full((T,), 0.1))
        if shared:
            net = UNet(12, 4, base, unet_depth); self.blocks = nn.ModuleList([net] * T)
        else:
            self.blocks = nn.ModuleList([UNet(12, 4, base, unet_depth) for _ in range(T)])

    def forward(self, d, a, b, x0=None):
        L = d.shape[1]
        if x0 is None:
            with torch.no_grad():
                x0 = _flow_init(d, a, b, self.kinit)
        x = x0
        for t in range(self.T):
            g = PB.amp_grad(x, d, a, b)
            z = x - self.eta[t] * (g / L)
            u = torch.cat([z.permute(0, 3, 1, 2), x.permute(0, 3, 1, 2),
                           g.permute(0, 3, 1, 2)], dim=1)
            r = self.blocks[t](u).permute(0, 2, 3, 1)
            x = z + self.alpha[t] * r
        return x
