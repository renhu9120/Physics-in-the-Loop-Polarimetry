"""Final-iterate version of render_mechanism.py: identical logic, but loads the
prespecified final training iterates (final.pt), matching the paper's
checkpoint protocol. Read-only with respect to result evidence.

  python scripts/render_mechanism_final.py --mode coupling --scene dataset/.../test/0056.npy --x0 1200
  python scripts/render_mechanism_final.py --mode phase    --scene dataset/.../test/0053.npy
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import pol_batched as PB, datagen as DG, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
CK = {"lowdim": "results/sp_lowdim_coupled/final.pt",
      "random": "results/sp_random_coupled/final.pt",
      "decouple": "results/sp_decouple_sensing/final.pt"}


def load(ck, dev):
    net = BigUnrolledQPR(T=8, base=64, unet_depth=3, kinit=40).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev)); net.eval(); return net


def axis_analyzers(B, L, dev):
    a = torch.zeros(B, L, 2, dtype=torch.complex64, device=dev)
    half = max(1, L // 2); a[:, :half, 0] = 1.0; a[:, half:, 1] = 1.0
    return a


def jones(patch, dev, seed, phase, nmodes=5):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = SP.stokes_to_jones(patch, gen=gen, phase_mode=phase).unsqueeze(0)
    c = patch.shape[0]
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * c


def measure(x, L, dev, seed, coupled, decouple=False):
    c = x.shape[1]
    if decouple:
        d = DG.make_masks(1, L, c, dev, seed=seed * 7 + 1, coupled=False); a = axis_analyzers(1, L, dev)
    else:
        d = DG.make_masks(1, L, c, dev, seed=seed * 7 + 1, coupled=coupled)
        a = DG.make_analyzers(1, L, dev, seed=seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), 0.05, "gaussian", gn)
    return d, a, b


def panels(fig_cols, titles, dev, out):
    fig, ax = plt.subplots(2, len(fig_cols), figsize=(2.1 * len(fig_cols), 4.3))
    rows = ["DoLP", "AoLP (rad)"]; cmaps = ["viridis", "twilight"]; vr = [(0, 1), (-np.pi / 2, np.pi / 2)]
    for j, (xx, sub) in enumerate(zip(fig_cols, titles)):
        D = M.dolp(xx)[0].cpu().numpy(); A = M.aolp(xx)[0].cpu().numpy()
        for i, mp in enumerate([D, A]):
            ax[i, j].imshow(mp, cmap=cmaps[i], vmin=vr[i][0], vmax=vr[i][1])
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(rows[i], fontsize=12)
            if i == 0:
                ax[i, j].set_title(sub, fontsize=10)
    plt.tight_layout(); plt.subplots_adjust(wspace=0.05, hspace=0.06)
    for ext in (".png", ".pdf"):
        fp = os.path.splitext(out)[0] + ext
        plt.savefig(fp, dpi=170, bbox_inches="tight"); print(f"[mech] wrote {fp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["phase", "coupling"])
    ap.add_argument("--scene", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--y0", type=int, default=0); ap.add_argument("--x0", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345); ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32); dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = SP._load_stokes(args.scene, args.sp_channel); c = args.crop
    patch = torch.tensor(S[args.y0:args.y0 + c, args.x0:args.x0 + c], device=dev, dtype=torch.float32)

    if args.mode == "phase":
        x_s = jones(patch, dev, args.seed, "lowdim"); x_r = jones(patch, dev, args.seed, "random")
        d, a, b = measure(x_s, args.L, dev, args.seed, coupled=True)
        rec_s = load(CK["lowdim"], dev)(d, a, b)
        d2, a2, b2 = measure(x_r, args.L, dev, args.seed, coupled=True)
        rec_r = load(CK["random"], dev)(d2, a2, b2)
        cols = [x_s, rec_s, rec_r]
        tit = ["Ground truth", "recovered\n(structured phase)", "recovered\n(random phase)"]
        out = args.out or os.path.join(FIGDIR, "mech_phase.png")
    else:
        x = jones(patch, dev, args.seed, "lowdim")
        d, a, b = measure(x, args.L, dev, args.seed, coupled=True)
        rec_c = load(CK["lowdim"], dev)(d, a, b)
        d2, a2, b2 = measure(x, args.L, dev, args.seed, coupled=False, decouple=True)
        rec_d = load(CK["decouple"], dev)(d2, a2, b2)
        cols = [x, rec_c, rec_d]
        tit = ["Ground truth", "coupled SU(2)\nsensing", "decoupled\nsensing"]
        out = args.out or os.path.join(FIGDIR, "mech_coupling.png")
    with torch.no_grad():
        panels(cols, tit, dev, out)
    for nm, xx in zip(tit[1:], cols[1:]):
        print(f"  {nm.splitlines()[0]:20s} sRMSE={M.stokes_rmse(xx, cols[0])[0]:.3f} "
              f"DoLP={M.dolp_psnr(xx, cols[0])[0]:.1f}dB", flush=True)


if __name__ == "__main__":
    main()
