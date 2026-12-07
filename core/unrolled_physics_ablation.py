"""
Physics-in-the-loop causal ablation network (cloud supplementary experiment).

Isolates whether the CORRECT, iterated data-consistency operator -- not merely
recurrent depth/compute -- is responsible for the unrolled solver's gain. Same
backbone/params/warm-start as core.unrolled_big.BigUnrolledQPR (shared U-Net,
T layers); only the IN-LOOP physics changes via physics_mode:

  * "correct" : z = x - eta*grad_f(x; d,a,b); CNN sees [z,x,grad]   (= ours, B1)
  * "none"    : z = x (no data-consistency step); grad feature := 0  (recurrent CNN
                with no physics in the loop, B2). The warm-start init is the same
                correct flow init, so this isolates the IN-LOOP physics.
  * "wrong"   : gradient uses MISMATCHED masks/analyzers (L rolled by 1) against the
                true measurement b -> a wrong-physics data-consistency step (B4).
                Tests whether the CORRECT operator (not any iteration) is needed.

The verified BigUnrolledQPR is NOT modified; this is a separate, additive module.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from core import pol_batched as PB
from core.unrolled_big import UNet, _flow_init


class PhysicsAblationQPR(nn.Module):
    def __init__(self, T=8, base=64, unet_depth=3, kinit=40, physics_mode="correct"):
        super().__init__()
        assert physics_mode in ("correct", "none", "wrong")
        self.T, self.kinit, self.physics_mode = T, kinit, physics_mode
        self.eta = nn.Parameter(torch.full((T,), 1.0))
        self.alpha = nn.Parameter(torch.full((T,), 0.1))
        net = UNet(12, 4, base, unet_depth)
        self.blocks = nn.ModuleList([net] * T)            # shared weights (matched params)

    def forward(self, d, a, b, x0=None):
        L = d.shape[1]
        # mismatched operator for the wrong-physics control (true b, wrong masks/analyzers)
        if self.physics_mode == "wrong":
            dg = torch.roll(d, shifts=1, dims=1)
            ag = torch.roll(a, shifts=1, dims=1)
        else:
            dg, ag = d, a
        if x0 is None:                                     # same correct warm start for all modes
            with torch.no_grad():
                x0 = _flow_init(d, a, b, self.kinit)
        x = x0
        for t in range(self.T):
            if self.physics_mode == "none":
                g = torch.zeros_like(x)                    # no physics in the loop
                z = x
            else:
                g = PB.amp_grad(x, dg, ag, b)              # correct or wrong (mismatched) gradient
                z = x - self.eta[t] * (g / L)
            u = torch.cat([z.permute(0, 3, 1, 2), x.permute(0, 3, 1, 2),
                           g.permute(0, 3, 1, 2)], dim=1)
            r = self.blocks[t](u).permute(0, 2, 3, 1)
            x = z + self.alpha[t] * r
        return x
