"""Feasibility render for the page-2 teaser: capture the unrolled solver's
per-layer iterates x^0..x^T on a validation scene (final.pt, same protocol as the
other figures: seed 12345, L=8, sigma=0.05, lowdim phase, coupled masks) plus
the coded phaseless measurement frames b_l and the no-prior amplitude-flow
sRMSE trajectory. Writes native-resolution panels to
figures/tpanels_<scene>/, a trajectory CSV, and a composite preview under
figures/previews/.

  python scripts/render_teaser_trajectory.py --scene dataset/.../test/0059.npy --y0 0 --x0 1000
"""
import sys, os, argparse, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import pol_batched as PB, datagen as DG, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR, _flow_init

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
CMPDIR = os.path.join(FIGDIR, "previews")


def srmse(x, ref):
    with torch.no_grad():
        return float(M.stokes_rmse(x, ref)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--crop", type=int, default=256); ap.add_argument("--y0", type=int, default=0)
    ap.add_argument("--x0", type=int, default=1000); ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--np_iters", type=int, default=400)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    S = SP._load_stokes(args.scene, args.sp_channel)
    H, W, _ = S.shape; c = args.crop
    y0 = min(max(0, args.y0), H - c); x0 = min(max(0, args.x0), W - c)
    patch = torch.tensor(S[y0:y0 + c, x0:x0 + c], device=dev, dtype=torch.float32)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    x = SP.stokes_to_jones(patch, gen=gen, phase_mode="lowdim").unsqueeze(0)
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * c

    d = DG.make_masks(1, args.L, c, dev, seed=args.seed * 7 + 1, coupled=True)
    a = DG.make_analyzers(1, args.L, dev, seed=args.seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(args.seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), args.noise, "gaussian", gn)

    net = BigUnrolledQPR(T=8, base=64, unet_depth=3, kinit=40).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()

    # --- per-layer trajectory (replicates BigUnrolledQPR.forward) ---
    traj = []
    with torch.no_grad():
        xt = _flow_init(d, a, b, net.kinit)
        traj.append(xt.clone())
        L = d.shape[1]
        for t in range(net.T):
            g = PB.amp_grad(xt, d, a, b)
            z = xt - net.eta[t] * (g / L)
            u = torch.cat([z.permute(0, 3, 1, 2), xt.permute(0, 3, 1, 2),
                           g.permute(0, 3, 1, 2)], dim=1)
            r = net.blocks[t](u).permute(0, 2, 3, 1)
            xt = z + net.alpha[t] * r
            traj.append(xt.clone())
    ours_err = [srmse(v, x) for v in traj]

    # --- no-prior amplitude-flow trajectory ---
    np_err = []
    with torch.no_grad():
        xn = PB.spectral_init(d, a, b, n_iter=80)
        np_err.append(srmse(xn, x))
        for _ in range(args.np_iters):
            xn = xn - (1.0 / args.L) * PB.amp_grad(xn, d, a, b)
            np_err.append(srmse(xn, x))

    scene_id = os.path.splitext(os.path.basename(args.scene))[0]
    outdir = os.path.join(FIGDIR, f"tpanels_{scene_id}")
    os.makedirs(outdir, exist_ok=True); os.makedirs(CMPDIR, exist_ok=True)

    # --- panels: measurement frames (fftshifted log amplitude) ---
    for l in range(args.L):
        bl = b[0, l].detach().cpu().numpy()
        img = np.log1p(np.fft.fftshift(bl))
        plt.imsave(os.path.join(outdir, f"meas_{l}.png"), img, cmap="magma")

    # --- panels: per-layer DoLP + AoLP (S0 only for final/GT) ---
    def panels(tag, xx, with_s0=False):
        with torch.no_grad():
            D = M.dolp(xx)[0].detach().cpu().numpy()
            A = M.aolp(xx)[0].detach().cpu().numpy()
        plt.imsave(os.path.join(outdir, f"{tag}_dolp.png"), np.clip(D, 0, 1),
                   cmap="viridis", vmin=0, vmax=1)
        plt.imsave(os.path.join(outdir, f"{tag}_aolp.png"), A,
                   cmap="twilight", vmin=-np.pi / 2, vmax=np.pi / 2)
        if with_s0:
            with torch.no_grad():
                S0 = M.stokes(xx)[0, ..., 0].cpu().numpy()
            plt.imsave(os.path.join(outdir, f"{tag}_s0.png"), S0, cmap="gray")

    for t, v in enumerate(traj):
        panels(f"x{t}", v, with_s0=(t == net.T))
    panels("gt", x, with_s0=True)

    # --- mock of the proposed figure* layout: 2 rows x [meas | x^0..x^8 sel | GT] ---
    sel = [0, 2, 4, 6, 8]
    ncols = 1 + len(sel) + 1
    figm, axm = plt.subplots(2, ncols, figsize=(2.05 * ncols, 4.4))
    for ax in axm.ravel():
        ax.axis("off")
    for r, l in enumerate((0, 1)):
        bl = b[0, l].detach().cpu().numpy()
        axm[r, 0].imshow(np.log1p(np.fft.fftshift(bl)), cmap="magma")
    axm[0, 0].set_title("coded amplitudes\n$b_1,b_2$ (of $L=8$)", fontsize=9)
    for j, t in enumerate(sel):
        v = traj[t]
        with torch.no_grad():
            axm[0, 1 + j].imshow(np.clip(M.dolp(v)[0].cpu().numpy(), 0, 1),
                                 cmap="viridis", vmin=0, vmax=1)
            axm[1, 1 + j].imshow(M.aolp(v)[0].cpu().numpy(),
                                 cmap="twilight", vmin=-np.pi / 2, vmax=np.pi / 2)
        lbl = f"$x^{{{t}}}$" + ("  (init)" if t == 0 else "")
        axm[0, 1 + j].set_title(f"{lbl}\nsRMSE {ours_err[t]:.2f}", fontsize=9)
    with torch.no_grad():
        axm[0, -1].imshow(np.clip(M.dolp(x)[0].cpu().numpy(), 0, 1),
                          cmap="viridis", vmin=0, vmax=1)
        axm[1, -1].imshow(M.aolp(x)[0].cpu().numpy(),
                          cmap="twilight", vmin=-np.pi / 2, vmax=np.pi / 2)
    axm[0, -1].set_title("ground truth", fontsize=9)
    axm[0, 0].set_ylabel("DoLP", fontsize=9); axm[1, 0].set_ylabel("AoLP", fontsize=9)
    figm.suptitle(
        f"unrolled layers $t$: phaseless coded measurements $\\rightarrow$ polarization state   "
        f"(no-prior flow plateaus at {min(np_err):.2f} after {args.np_iters} it.)",
        fontsize=10)
    figm.tight_layout()
    mock = os.path.join(CMPDIR, f"teaser_mock_{scene_id}.png")
    figm.savefig(mock, dpi=140); plt.close(figm)
    print("  mock ->", mock)

    with open(os.path.join(outdir, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "step", "srmse"])
        for t, e in enumerate(ours_err):
            w.writerow(["unrolled", t, f"{e:.4f}"])
        for k, e in enumerate(np_err):
            w.writerow(["no-prior", k, f"{e:.4f}"])

    # --- composite discussion preview ---
    ncol = max(net.T + 1, 6)
    fig, axes = plt.subplots(3, ncol, figsize=(2.1 * ncol, 6.6))
    for ax in axes.ravel():
        ax.axis("off")
    for l in range(min(4, args.L)):
        bl = b[0, l].detach().cpu().numpy()
        axes[0, l].imshow(np.log1p(np.fft.fftshift(bl)), cmap="magma")
        axes[0, l].set_title(f"$b_{{{l+1}}}$ (coded amp.)", fontsize=8)
    with torch.no_grad():
        axes[0, 4].imshow(np.clip(M.dolp(x)[0].cpu().numpy(), 0, 1), cmap="viridis", vmin=0, vmax=1)
        axes[0, 4].set_title("GT DoLP", fontsize=8)
        axes[0, 5].imshow(M.aolp(x)[0].cpu().numpy(), cmap="twilight", vmin=-np.pi/2, vmax=np.pi/2)
        axes[0, 5].set_title("GT AoLP", fontsize=8)
    for t, v in enumerate(traj):
        with torch.no_grad():
            axes[1, t].imshow(np.clip(M.dolp(v)[0].cpu().numpy(), 0, 1), cmap="viridis", vmin=0, vmax=1)
        axes[1, t].set_title(f"$x^{{{t}}}$  {ours_err[t]:.3f}", fontsize=8)
    ax = fig.add_subplot(3, 2, 5)
    ax.semilogy(range(len(np_err)), np_err, color="0.55", label=f"no-prior flow ({args.np_iters} it.)")
    ax.semilogy(range(len(ours_err)), ours_err, "o-", color="#2B6CB0", label="unrolled (8 layers)")
    ax.set_xlabel("iteration / layer"); ax.set_ylabel("sRMSE"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax2 = fig.add_subplot(3, 2, 6)
    ax2.semilogy(range(len(ours_err)), ours_err, "o-", color="#2B6CB0")
    ax2.set_xlabel("unrolled layer $t$"); ax2.set_ylabel("sRMSE"); ax2.grid(alpha=0.3)
    fig.suptitle(f"teaser feasibility: scene {scene_id} crop@({y0},{x0}) L={args.L} noise={args.noise}", fontsize=10)
    fig.tight_layout()
    prev = os.path.join(CMPDIR, f"teaser_preview_{scene_id}.png")
    fig.savefig(prev, dpi=130); plt.close(fig)

    print(f"[teaser] scene={scene_id} crop@({y0},{x0})")
    print("  per-layer sRMSE:", " ".join(f"{e:.3f}" for e in ours_err))
    print(f"  no-prior: init {np_err[0]:.3f} -> final {np_err[-1]:.3f} (best {min(np_err):.3f})")
    print("  wrote", outdir, "and", prev)


if __name__ == "__main__":
    main()
