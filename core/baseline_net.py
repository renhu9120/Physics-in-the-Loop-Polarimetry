"""
Matched learned baseline used to isolate the effect of iterative data consistency:
a same-parameter learned post-processor that ISOLATES the contribution of
iterated physics-in-the-loop (the unrolling) from the learned prior itself.

Design rationale
----------------
The shared-weight unrolled network (core.unrolled_big.BigUnrolledQPR) is ONE
U-Net reused T times, interleaved with the quaternion data-consistency gradient.
Its parameter count is therefore ~one U-Net. The tightest "same-parameter
learned baseline" is thus a SINGLE U-Net of the same base/depth that:
  - starts from the SAME warm-start flow initialization (kinit steps), and
  - applies the learned correction ONCE (no iterated data-consistency),
trained with the SAME Stokes+measurement loss on the SAME data.

If this baseline matches the unrolled network, the unrolling/physics-in-the-loop
is decorative and must be reported as such (honesty discipline). If the unrolled
network is clearly better, the iterated data-consistency is load-bearing and the
"unrolled" framing is justified. Either outcome is a real, reportable result.

To avoid crippling the baseline, it is given one data-consistency cue at the
input (the gradient at x0), i.e. it sees [x0, grad_f(x0)] (8 channels). This is
the T=1-style learned inverse; the only thing it lacks vs. the unrolled net is
the *iteration*. Set --postproc_kinit 0 for a pure-spectral-init variant.

Interface matches BigUnrolledQPR: forward(d, a, b, x0=None) -> Jones field
stored as 4 real channels.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from core import pol_batched as PB
from core.unrolled_big import UNet, _flow_init


class LearnedPostProc(nn.Module):
    """Single-shot learned post-processor on a flow-initialized reconstruction.

    Same U-Net backbone (base, depth) as the unrolled net's correction block, so
    the parameter count matches a shared-weight BigUnrolledQPR to within the
    input-conv channel difference (negligible: a few k of ~4.5M params).
    """

    def __init__(self, base=64, unet_depth=3, kinit=40, use_grad=True):
        super().__init__()
        self.kinit = kinit
        self.use_grad = use_grad
        cin = 8 if use_grad else 4                      # [x0, grad_f(x0)] or [x0]
        self.net = UNet(cin, 4, base, unet_depth)
        self.alpha = nn.Parameter(torch.tensor(0.1))    # residual scale (learned)

    def forward(self, d, a, b, x0=None):
        if x0 is None:
            with torch.no_grad():
                x0 = _flow_init(d, a, b, self.kinit)
        if self.use_grad:
            g = PB.amp_grad(x0, d, a, b)                 # one data-consistency cue (no iteration)
            u = torch.cat([x0.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)], dim=1)
        else:
            u = x0.permute(0, 3, 1, 2)
        r = self.net(u).permute(0, 2, 3, 1)
        return x0 + self.alpha * r
