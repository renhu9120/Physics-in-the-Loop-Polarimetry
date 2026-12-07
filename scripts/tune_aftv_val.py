"""
Select the AF-TV outer-iteration count K and TV weight on the
validation scenes (the ten development scenes used for training monitoring and
baseline selection).
Grids over (tv_weight, K) at L=8, noise-averaged, and reports sRMSE / DoLP PSNR /
AoLP error so the selected `(w, K)` can be frozen before test evaluation.

Read-only: writes results/aftv_tune_val.csv only. Matches the headline eval protocol
(patch=96, nimg=64, seed=777, coupled sensing, lowdim phase, sp_channel=1).

  python scripts/tune_aftv_val.py \
     --sp_val dataset/SPDataset_trichromatic_original_50_10/test --L 8
"""
import sys, os, csv, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, baselines as BL, metrics_pol as M
import core.spdata as SP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp_val", required=True, help="validation scene dir (old 10 scenes)")
    ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--nimg", type=int, default=64)
    ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--weights", default="0.01,0.03,0.08,0.15,0.3,0.5,0.8")
    ap.add_argument("--Ks", default="150,200")
    ap.add_argument("--tv_iter", type=int, default=10)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="results/aftv_tune_val.csv")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    noises = [float(s) for s in args.noises.split(",") if s != ""]
    weights = [float(s) for s in args.weights.split(",") if s != ""]
    Ks = [int(s) for s in args.Ks.split(",") if s != ""]

    SP.list_sp_files(args.sp_val)
    print(f"[aftv-tune] VALIDATION={args.sp_val} L={args.L} nimg={args.nimg} "
          f"patch={args.patch} dev={dev} grid={len(weights)}w x {len(Ks)}K", flush=True)

    # Pre-generate the measurements once per noise (independent of w,K) to save time.
    seed = args.seed + args.L
    packs = []
    with torch.no_grad():
        for nz in noises:
            x = SP.make_jones_batch_sp(args.nimg, args.patch, dev, args.sp_val,
                                       channel=args.sp_channel, seed=seed, phase_mode="lowdim")
            d = DG.make_masks(x.shape[0], args.L, args.patch, dev, seed=seed * 7 + 1, coupled=True)
            a = DG.make_analyzers(x.shape[0], args.L, dev, seed=seed * 7 + 2)
            gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
            b = DG.add_noise(PB.measure(x, d, a), nz, "gaussian", gn)
            packs.append((x, d, a, b))

    rows = [["tv_weight", "K", "stokes_rmse", "dolp_psnr", "aolp_err"]]
    results = {}
    total = len(weights) * len(Ks)
    t0 = time.time(); done = 0
    with torch.no_grad():
        for K in Ks:
            for w in weights:
                sr, dp, ae = [], [], []
                for (x, d, a, b) in packs:
                    xh = BL.pnp_tv(d, a, b, K=K, tv_weight=w, tv_iter=args.tv_iter)
                    sr += M.stokes_rmse(xh, x); dp += M.dolp_psnr(xh, x); ae += M.aolp_err(xh, x)
                msr, mdp, mae = float(np.mean(sr)), float(np.mean(dp)), float(np.mean(ae))
                results[(w, K)] = msr
                rows.append([f"{w:g}", K, f"{msr:.4f}", f"{mdp:.2f}", f"{mae:.4f}"])
                done += 1
                el = time.time() - t0; eta = el / done * (total - done)
                print(f"  w={w:<5g} K={K}: sRMSE={msr:.4f} DoLP={mdp:.1f}dB AoLP={mae:.3f} "
                      f"({done}/{total}, {el/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    best = min(results, key=results.get)
    print(f"\n[aftv-tune] wrote {args.out}", flush=True)
    print(f"[aftv-tune] BEST (w,K) on validation = w={best[0]:g}, K={best[1]} "
          f"-> sRMSE={results[best]:.4f}", flush=True)
    print(f"[aftv-tune] current paper default (w=0.08, K=150) = "
          f"{results.get((0.08,150), float('nan')):.4f}; FREEZE the winner into D1 protocol.",
          flush=True)


if __name__ == "__main__":
    main()
