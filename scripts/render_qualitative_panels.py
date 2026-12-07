"""Export the qualitative figure's 12 panels as INDIVIDUAL native-resolution
images (no matplotlib canvas, no resampling), for a LaTeX-side grid layout.
Reproduces render_qualitative.py's pipeline exactly (same scene/crop/seed/
checkpoint/colormaps), so the panels are pixel-faithful to the composite
figure. Writes to figures/qpanels_<scene>/{col}_{row}.png and
prints the per-method metrics for the LaTeX annotations.

  python scripts/render_qualitative_panels.py --scene dataset/.../test/0061.npy \
      --ckpt results/sp_lowdim_coupled/final.pt --y0 0 --x0 1000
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
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    S = SP._load_stokes(args.scene, args.sp_channel)
    H, W, _ = S.shape; c = args.crop
    y0 = min(max(0, args.y0), H - c); x0 = min(max(0, args.x0), W - c)
    patch = torch.tensor(S[y0:y0 + c, x0:x0 + c], device=dev, dtype=torch.float32)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    x = SP.stokes_to_jones(patch, gen=gen, phase_mode="lowdim").unsqueeze(0)
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * (c)

    d = DG.make_masks(1, args.L, c, dev, seed=args.seed * 7 + 1, coupled=True)
    a = DG.make_analyzers(1, args.L, dev, seed=args.seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(args.seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), args.noise, "gaussian", gn)

    net = BigUnrolledQPR(T=args.T, base=args.base, unet_depth=args.unet_depth, kinit=args.kinit).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()
    with torch.no_grad():
        xo = net(d, a, b)
    xp = BL.pnp_tv(d, a, b, K=args.pnp_K, tv_weight=args.pnp_tv_weight)
    xn = flow(d, a, b)
    recons = [("gt", x), ("ours", xo), ("pnp", xp), ("np", xn)]

    scene_id = os.path.splitext(os.path.basename(args.scene))[0]
    outdir = os.path.join(FIGDIR, f"qpanels_{scene_id}")
    os.makedirs(outdir, exist_ok=True)

    for tag, xx in recons:
        with torch.no_grad():
            S0 = M.stokes(xx)[0, ..., 0].cpu().numpy()
            D = M.dolp(xx)[0].detach().cpu().numpy()
            A = M.aolp(xx)[0].detach().cpu().numpy()
        # identical normalization/colormaps to render_qualitative.py:
        # S0: gray with per-panel auto range; DoLP: viridis on [0,1];
        # AoLP: twilight on [-pi/2, pi/2]
        plt.imsave(os.path.join(outdir, f"{tag}_s0.png"), S0, cmap="gray")
        plt.imsave(os.path.join(outdir, f"{tag}_dolp.png"), np.clip(D, 0, 1),
                   cmap="viridis", vmin=0, vmax=1)
        plt.imsave(os.path.join(outdir, f"{tag}_aolp.png"), A,
                   cmap="twilight", vmin=-np.pi / 2, vmax=np.pi / 2)
        print(f"[panels] wrote {outdir}/{tag}_{{s0,dolp,aolp}}.png", flush=True)

    print(f"[panels] scene={scene_id} crop={c}@({y0},{x0}) L={args.L} noise={args.noise}")
    for (tag, xx), name in zip(recons[1:], ["Ours", "AF-TV", "No-prior"]):
        with torch.no_grad():
            sr = M.stokes_rmse(xx, x)[0]; dp = M.dolp_psnr(xx, x)[0]; ae = M.aolp_err(xx, x)[0]
        print(f"  {name:10s} sRMSE {sr:.2f} / DoLP {dp:.1f} dB / AoLP {ae:.2f} rad", flush=True)


if __name__ == "__main__":
    main()
