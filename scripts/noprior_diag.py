"""
No-prior amplitude-flow diagnostic on the validation scenes.
Sweeps the step-size multiplier c (step = c/L) and logs both the amplitude
objective f(x) and the sRMSE along the iteration, to (a) FREEZE a defensible
step size / iteration count for the no-prior baseline and (b) supply the
objective+sRMSE trajectory for the supplement (answering "is no-prior merely
under-optimized?"). Does NOT claim AF-TV proves the bottleneck is regularization.

Read-only: writes results/noprior_diag.csv and Figures/noprior_diag.{pdf,png}
(fonttype 42, Type3-safe). Validation scenes, L=8, sigma=0.05 by default.

  python scripts/noprior_diag.py \
     --sp_val dataset/SPDataset_trichromatic_original_50_10/test --L 8
"""
import sys, os, csv, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib as mpl
mpl.use("Agg"); mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from core import pol_batched as PB, datagen as DG, metrics_pol as M
import core.spdata as SP

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp_val", required=True)
    ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--nimg", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--steps", default="0.25,0.5,1,2,4", help="step-size multipliers c (step=c/L)")
    ap.add_argument("--iters", type=int, default=1600)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="results/noprior_diag.csv")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    steps = [float(s) for s in args.steps.split(",") if s != ""]

    SP.list_sp_files(args.sp_val)
    seed = args.seed + args.L
    x = SP.make_jones_batch_sp(args.nimg, args.patch, dev, args.sp_val,
                               channel=args.sp_channel, seed=seed, phase_mode="lowdim")
    d = DG.make_masks(x.shape[0], args.L, args.patch, dev, seed=seed * 7 + 1, coupled=True)
    a = DG.make_analyzers(x.shape[0], args.L, dev, seed=seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), args.noise, "gaussian", gn)
    print(f"[noprior-diag] VALIDATION={args.sp_val} L={args.L} noise={args.noise} "
          f"nimg={args.nimg} steps={steps} iters={args.iters} dev={dev}", flush=True)

    rows = [["step_mult", "iter", "amp_objective", "stokes_rmse"]]
    traj = {}
    with torch.no_grad():
        for c in steps:
            xk = PB.spectral_init(d, a, b, n_iter=80)
            its, fs, srs = [], [], []
            for it in range(args.iters + 1):
                if it % args.log_every == 0:
                    f = float(PB.loss_amp(xk, d, a, b).mean())
                    sr = float(np.mean(M.stokes_rmse(xk, x)))
                    its.append(it); fs.append(f); srs.append(sr)
                    rows.append([f"{c:g}", it, f"{f:.6e}", f"{sr:.4f}"])
                    if it % (args.log_every * 8) == 0:
                        print(f"  c={c:<4g} it={it:4d} f={f:.4e} sRMSE={sr:.4f}", flush=True)
                if it < args.iters:
                    xk = xk - (c / args.L) * PB.amp_grad(xk, d, a, b)
            traj[c] = (its, fs, srs)
            print(f"  [c={c:g}] final sRMSE={srs[-1]:.4f}  min sRMSE={min(srs):.4f} "
                  f"@ it={its[int(np.argmin(srs))]}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    best_c = min(traj, key=lambda c: traj[c][2][-1])
    print(f"\n[noprior-diag] wrote {args.out}", flush=True)
    print(f"[noprior-diag] best final sRMSE at step c/L with c={best_c:g} "
          f"(current paper uses c=1); FREEZE step+iters into D1 protocol.", flush=True)

    os.makedirs(FIGDIR, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for c in steps:
        its, fs, srs = traj[c]
        ax[0].semilogy(its, srs, lw=1.2, label=f"$c={c:g}$")
        ax[1].semilogy(its, fs, lw=1.2, label=f"$c={c:g}$")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("sRMSE"); ax[0].grid(alpha=0.3, which="both")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("amplitude objective $f(x)$"); ax[1].grid(alpha=0.3, which="both")
    leg_kw = dict(fontsize=6, ncol=1, framealpha=0.9, labelspacing=0.3,
                  handlelength=1.3, handletextpad=0.4, borderpad=0.3, borderaxespad=0.4)
    ax[0].legend(loc="lower right", **leg_kw)
    ax[1].legend(loc="upper right", **leg_kw)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "noprior_diag.pdf"))
    fig.savefig(os.path.join(FIGDIR, "noprior_diag.png"), dpi=200)
    print(f"[noprior-diag] wrote {FIGDIR}/noprior_diag.{{pdf,png}}", flush=True)


if __name__ == "__main__":
    main()
