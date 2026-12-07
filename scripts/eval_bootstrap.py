"""
Evaluation-only bootstrap for error bars (no retraining). Uses the existing
sp_lowdim_coupled checkpoint and samples many (scene, crop, noise, seed)
draws to report mean +/- std for ours vs AF-TV vs no-prior at each L. Read-only.

  python scripts/eval_bootstrap.py --sp_test dataset/.../test --Ls 6,8,12 --ncrop 6 --nseed 3
"""
import sys, os, csv, glob, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, baselines as BL, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR


def flow(d, a, b, T=400):
    x = PB.spectral_init(d, a, b, n_iter=80); L = d.shape[1]
    for _ in range(T):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--sp_test", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--Ls", default="6,8,12"); ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--ncrop", type=int, default=6); ap.add_argument("--nseed", type=int, default=3)
    ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--pnp_tv_weight", type=float, default=0.03); ap.add_argument("--pnp_K", type=int, default=200)
    ap.add_argument("--out", default="results/bootstrap_ci.csv")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32); dev = "cuda" if torch.cuda.is_available() else "cpu"
    Ls = [int(s) for s in args.Ls.split(",") if s]; noises = [float(s) for s in args.noises.split(",")]
    net = BigUnrolledQPR(T=8, base=64, unet_depth=3, kinit=40).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()
    scenes = sorted(glob.glob(os.path.join(args.sp_test, "*.npy")))
    print(f"[boot] {len(scenes)} scenes x {args.ncrop} crops x {len(noises)} noise x {args.nseed} seed, Ls={Ls}", flush=True)

    rows = [["L", "method", "metric", "mean", "std", "n"]]
    for L in Ls:
        acc = {m: {"sr": [], "dp": [], "ae": []} for m in ("ours", "pnp-tv", "no-prior")}
        for sd in range(args.nseed):
            for fi, f in enumerate(scenes):
                S = SP._load_stokes(f, args.sp_channel); H, W, _ = S.shape
                # deterministic per-(seed,scene) draw: Python's hash() is salted per
                # process (PYTHONHASHSEED), so use a stable index-based seed instead.
                rng = np.random.default_rng(1000 * sd + 131 * fi + 17)
                gen = torch.Generator(device=dev).manual_seed(1000 * sd + 7)
                xs = []
                for _ in range(args.ncrop):
                    y = rng.integers(0, H - args.patch); x0 = rng.integers(0, W - args.patch)
                    p = torch.tensor(S[y:y + args.patch, x0:x0 + args.patch], device=dev, dtype=torch.float32)
                    xs.append(SP.stokes_to_jones(p, gen=gen, phase_mode="lowdim"))
                x = torch.stack(xs); x = x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * args.patch
                for nz in noises:
                    d = DG.make_masks(x.shape[0], L, args.patch, dev, seed=1000 * sd + 1, coupled=True)
                    a = DG.make_analyzers(x.shape[0], L, dev, seed=1000 * sd + 2)
                    gn = torch.Generator(device=dev).manual_seed(1000 * sd + 3)
                    b = DG.add_noise(PB.measure(x, d, a), nz, "gaussian", gn)
                    with torch.no_grad():
                        out = {"ours": net(d, a, b),
                               "pnp-tv": BL.pnp_tv(d, a, b, K=args.pnp_K, tv_weight=args.pnp_tv_weight),
                               "no-prior": flow(d, a, b)}
                    for m, xh in out.items():
                        acc[m]["sr"] += M.stokes_rmse(xh, x)
                        acc[m]["dp"] += M.dolp_psnr(xh, x)
                        acc[m]["ae"] += M.aolp_err(xh, x)
        for m in acc:
            for mk, key in [("stokes_rmse", "sr"), ("dolp_psnr", "dp"), ("aolp_err", "ae")]:
                v = np.array(acc[m][key]); rows.append([L, m, mk, f"{v.mean():.4f}", f"{v.std():.4f}", len(v)])
        sr = np.array(acc["ours"]["sr"])
        print(f"  L={L}: ours sRMSE {sr.mean():.3f}+/-{sr.std():.3f} (n={len(sr)}) | "
              f"DoLP {np.mean(acc['ours']['dp']):.1f}+/-{np.std(acc['ours']['dp']):.1f}dB | "
              f"pnp {np.mean(acc['pnp-tv']['sr']):.3f}+/-{np.std(acc['pnp-tv']['sr']):.3f}", flush=True)
    with open(args.out, "w", newline="") as fo:
        csv.writer(fo).writerows(rows)
    print(f"[boot] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
