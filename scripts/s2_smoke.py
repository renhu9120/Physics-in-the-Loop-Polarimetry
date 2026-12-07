"""S2: identifiability / gauge check.
Verify Proposition (gauge): the COMBINED total intensity is invariant under the global
SU(2) right-multiplication x -> x q (for every unit q), while an analyzer measurement
is not (the analyzer removes that invariance)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_cdp as P
from core.quat_ops import quat_mul
torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
from scripts.s1_smoke import smooth_jones  # reuse synthetic Jones field

H = W = 24
x = smooth_jones(H, W, seed=2)
L = 12
d = P.random_su2_masks(L, H, W, device=dev, seed=0)
a = P.random_analyzers(L, device=dev, seed=0)


def rand_unit_quat(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(4, generator=g, device=dev); return q / q.norm()


print("=== Prop (gauge): is the measurement invariant under x -> x q, q in SU(2)? ===")
b_comb = P.measure(x, d, a=None)            # combined total intensity
b_anal = P.measure(x, d, a)                 # analyzer
for s in range(3):
    q = rand_unit_quat(100 + s)
    xq = quat_mul(x, q.view(1, 1, 4))
    dc = float((P.measure(xq, d, a=None) - b_comb).abs().max())
    da = float((P.measure(xq, d, a) - b_anal).abs().max())
    print(f"  q#{s}: combined max|delta|={dc:.2e}  (invariant)   "
          f"analyzer max|delta|={da:.3e}  (broken)")

print("\n=== sign (q=-1) leaves both invariant (universal PR ambiguity) ===")
xm = quat_mul(x, torch.tensor([-1.0, 0, 0, 0], device=dev).view(1, 1, 4))
print(f"  combined max|delta|={float((P.measure(xm,d,a=None)-b_comb).abs().max()):.2e}   "
      f"analyzer max|delta|={float((P.measure(xm,d,a)-b_anal).abs().max()):.2e}")
