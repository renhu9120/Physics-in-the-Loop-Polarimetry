"""
Stokes-primary, anti-collapse losses for the Modify route (phase-invariant target).

Rationale (from the sp_run1 diagnosis): the synthetic common phase phi is unpredictable
by construction, so a sign-aligned Jones-MSE objective drives the unrolled net to the
trivial zero predictor (verified: sp_run1 training loss -> 1.000, which is exactly the
relative loss at x_hat = 0). Stokes is invariant to the common phase phi and carries the
real, learnable polarization structure; a measurement-consistency term anchors the
reconstruction to the actual data and structurally discourages the zero output.

All terms are relative (scale-normalized) and reduced to a scalar over the batch.
"""
from __future__ import annotations
import torch
from core.metrics_pol import stokes
from core.pol_batched import A_forward


def stokes_rel_loss(xh, xt, eps=1e-8):
    """Per-sample relative Stokes MSE, averaged over the batch. Invariant to the
    global common phase phi (Stokes is bilinear in conjugate pairs)."""
    Sh, St = stokes(xh), stokes(xt)
    num = ((Sh - St) ** 2).flatten(1).sum(1)
    den = (St ** 2).flatten(1).sum(1).clamp_min(eps)
    return (num / den).mean()


def meas_rel_loss(xh, d, a, b, eps=1e-8):
    """Relative L1 measurement consistency  || |A xh| - b ||_1 / ||b||_1 .
    Anti-collapse: at xh = 0 we have |A 0| = 0, so this term is ~1 with a gradient that
    pushes |A xh| up toward b (i.e. away from the zero predictor)."""
    bh = A_forward(xh, d, a).abs()
    num = (bh - b).abs().flatten(1).sum(1)
    den = b.abs().flatten(1).sum(1).clamp_min(eps)
    return (num / den).mean()


def jones_sign_loss(xh, xt, eps=1e-8):
    """Sign-aligned relative Jones MSE (the OLD objective). Default off; kept as an
    ablation knob to confirm it is the term that drives the collapse."""
    a = ((xh - xt) ** 2).flatten(1).sum(1)
    bb = ((xh + xt) ** 2).flatten(1).sum(1)
    return (torch.minimum(a, bb) / (xt ** 2).flatten(1).sum(1).clamp_min(eps)).mean()


def combined_loss(xh, xt, d, a, b, lam_s=1.0, lam_b=0.5, lam_j=0.0):
    """total = lam_s * stokes + lam_b * meas + lam_j * jones. Returns (total, terms-dict)."""
    terms = {
        "stokes": stokes_rel_loss(xh, xt),
        "meas": meas_rel_loss(xh, d, a, b),
    }
    if lam_j > 0:
        terms["jones"] = jones_sign_loss(xh, xt)
    else:
        terms["jones"] = torch.zeros((), device=xh.device, dtype=xh.dtype)
    total = lam_s * terms["stokes"] + lam_b * terms["meas"] + lam_j * terms["jones"]
    return total, terms
