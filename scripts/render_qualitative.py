"""
Qualitative polarization reconstruction figure (real test scene).

Loads one frozen SPDataset scene, builds the Jones surrogate (structured common phase),
simulates L coded measurements, and reconstructs with: ours (unrolled), AF-TV, and
no-prior amplitude flow. Renders GT vs each method as S0 / DoLP / AoLP maps so the
recovery is visible, not just tabulated. Read-only w.r.t. results/checkpoints.

  python scripts/render_qualitative.py --scene dataset/.../test/0053.npy \
     --ckpt results/sp_lowdim_coupled/final.pt --L 8 --noise 0.05 --crop 256 --y0 700 --x0 800
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import pol_batched as PB, datagen as DG, baselines as BL, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def flow(d, a, b, T=400):
    x = PB.spectral_init(d, a, b, n_iter=80); L = d.shape[1]
    for _ in range(T):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--crop", type=int, default=256); ap.add_argument("--y0", type=int, default=700)
    ap.add_argument("--x0", type=int, default=800); ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--unet_depth", type=int, default=3); ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--pnp_tv_weight", type=float, default=0.03); ap.add_argument("--pnp_K", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(FIGDIR, "qualitative.png"))
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- build GT Jones field from a real test-scene crop ----
    S = SP._load_stokes(args.scene, args.sp_channel)                 # (H,W,4)
    H, W, _ = S.shape; c = args.crop
    y0 = min(max(0, args.y0), H - c); x0 = min(max(0, args.x0), W - c)
    patch = torch.tensor(S[y0:y0 + c, x0:x0 + c], device=dev, dtype=torch.float32)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    x = SP.stokes_to_jones(patch, gen=gen, phase_mode="lowdim").unsqueeze(0)   # (1,c,c,4)
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * (c)   # match training norm

    # ---- simulate measurements (coupled sensing) ----
    d = DG.make_masks(1, args.L, c, dev, seed=args.seed * 7 + 1, coupled=True)
    a = DG.make_analyzers(1, args.L, dev, seed=args.seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(args.seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), args.noise, "gaussian", gn)

    # ---- reconstructions ----
    net = BigUnrolledQPR(T=args.T, base=args.base, unet_depth=args.unet_depth, kinit=args.kinit).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()
    with torch.no_grad():
        xo = net(d, a, b)
    xp = BL.pnp_tv(d, a, b, K=args.pnp_K, tv_weight=args.pnp_tv_weight)
    xn = flow(d, a, b)
    recons = [("Ground truth", x), ("Ours (unrolled)", xo),
              ("AF-TV", xp), ("No-prior", xn)]

    # ---- maps + metrics ----
    def maps(xx):
        S0 = M.stokes(xx)[0, ..., 0].cpu().numpy()
        return S0, M.dolp(xx)[0].cpu().numpy(), M.aolp(xx)[0].cpu().numpy()
    rows = ["$S_0$ (intensity)", "DoLP", "AoLP (rad)"]
    cmaps = ["gray", "viridis", "twilight"]
    vr = [None, (0, 1), (-np.pi / 2, np.pi / 2)]

    fig, ax = plt.subplots(3, 4, figsize=(8.6, 6.4))
    for j, (name, xx) in enumerate(recons):
        S0, D, A = maps(xx)
        mp = [S0, D, A]
        metric = ""
        if name != "Ground truth":
            sr = M.stokes_rmse(xx, x)[0]; dp = M.dolp_psnr(xx, x)[0]; ae = M.aolp_err(xx, x)[0]
            metric = f"sRMSE {sr:.2f}\nDoLP {dp:.1f}dB\nAoLP {ae:.2f}rad"
        for i in range(3):
            vlo, vhi = (vr[i] if vr[i] else (None, None))
            ax[i, j].imshow(mp[i], cmap=cmaps[i], vmin=vlo, vmax=vhi)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(rows[i], fontsize=12)
            if i == 0:
                ax[i, j].set_title(name, fontsize=11)
            if i == 2:
                ax[i, j].set_xlabel(metric, fontsize=9)
    plt.tight_layout(); plt.subplots_adjust(wspace=0.05, hspace=0.08)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in (".png", ".pdf"):
        fp = os.path.splitext(args.out)[0] + ext
        plt.savefig(fp, dpi=170, bbox_inches="tight"); print(f"[render] wrote {fp}", flush=True)
    # report numbers
    print(f"[render] scene={os.path.basename(args.scene)} crop={c}@({y0},{x0}) L={args.L} noise={args.noise}")
    for name, xx in recons[1:]:
        print(f"  {name:18s} sRMSE={M.stokes_rmse(xx,x)[0]:.3f} "
              f"DoLP_PSNR={M.dolp_psnr(xx,x)[0]:.2f}dB AoLP_err={M.aolp_err(xx,x)[0]:.3f}rad")


if __name__ == "__main__":
    main()
