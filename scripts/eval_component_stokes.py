"""
Per-component Stokes error (backs Table tab:comp). Read-only: loads the coupled
(ours) checkpoint and the decoupled-sensing checkpoint, evaluates on the requested
scenes at L=8, and reports the intensity-normalized RMSE of each Stokes component
S0,S1,S2,S3 (same global Stokes-norm denominator as metrics_pol.stokes_rmse, applied
per component). Mirrors modify_eval's data/forward path; touches no verified module.

  python scripts/eval_component_stokes.py \
     --ckpt results/sp_lowdim_coupled/final.pt \
     --ckpt_decouple results/sp_decouple_sensing/final.pt \
     --sp_test dataset/SPDataset_trichromatic_original_50_10/test --L 8
"""
import sys, os, csv, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR


def comp_rmse(xh, xt):
    """per-component relative Stokes error e_c = ||dS_c||_2 / ||S||_2, where the
    denominator is the FULL four-component Stokes norm (same as metrics_pol.stokes_rmse).
    With this pooled convention sum_c e_c^2 == sRMSE^2 holds exactly per sample (verified
    by the assertion below). NOTE: an earlier version used .mean() on numerator (N terms)
    and denominator (4N terms), which inflated every e_c by exactly a factor of 2."""
    Sh, St = M.stokes(xh), M.stokes(xt)
    out = []
    for i in range(xh.shape[0]):
        denom = (St[i] ** 2).sum().sqrt().clamp_min(1e-12)              # ||S_i||_2 over all 4 comps
        e = [float(((Sh[i, ..., c] - St[i, ..., c]) ** 2).sum().sqrt() / denom)
             for c in range(4)]
        srmse_i = float(((Sh[i] - St[i]) ** 2).sum().sqrt() / denom)    # ||dS_i||_2 / ||S_i||_2
        assert abs(sum(v * v for v in e) - srmse_i ** 2) < 1e-6, (e, srmse_i)
        out.append(e)
    return out  # list of [s0,s1,s2,s3], sum of squares == sRMSE^2 per sample


def axis_analyzers(B, L, dev):
    a = torch.zeros(B, L, 2, dtype=torch.complex64, device=dev)
    half = max(1, L // 2); a[:, :half, 0] = 1.0; a[:, half:, 1] = 1.0
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--ckpt_decouple", default="results/sp_decouple_sensing/final.pt")
    ap.add_argument("--sp_test", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--nimg", type=int, default=64); ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--seed", type=int, default=777); ap.add_argument("--out", default="results/component_stokes.csv")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    noises = [float(s) for s in args.noises.split(",") if s != ""]

    def load(p):
        net = BigUnrolledQPR(T=8, base=64, unet_depth=3, kinit=40).to(dev)
        net.load_state_dict(torch.load(p, map_location=dev)); net.eval(); return net
    net_c = load(args.ckpt)
    net_d = load(args.ckpt_decouple) if os.path.exists(args.ckpt_decouple) else None

    SP.list_sp_files(args.sp_test)
    acc = {"coupled": [], "decoupled": []}
    with torch.no_grad():
        for nz in noises:
            x = SP.make_jones_batch_sp(args.nimg, args.patch, dev, args.sp_test,
                                       channel=args.sp_channel, seed=args.seed + args.L,
                                       phase_mode="lowdim")
            # coupled sensing (ours)
            d = DG.make_masks(x.shape[0], args.L, args.patch, dev, seed=(args.seed + args.L) * 7 + 1, coupled=True)
            a = DG.make_analyzers(x.shape[0], args.L, dev, seed=(args.seed + args.L) * 7 + 2)
            gn = torch.Generator(device=dev).manual_seed((args.seed + args.L) * 7 + 3)
            b = DG.add_noise(PB.measure(x, d, a), nz, "gaussian", gn)
            acc["coupled"] += comp_rmse(net_c(d, a, b), x)
            # decoupled sensing (diagonal masks + axis analyzers), decoupled-trained model
            if net_d is not None:
                dd = DG.make_masks(x.shape[0], args.L, args.patch, dev, seed=(args.seed + args.L) * 7 + 1, coupled=False)
                ad = axis_analyzers(x.shape[0], args.L, dev)
                bd = DG.add_noise(PB.measure(x, dd, ad), nz, "gaussian", gn)
                acc["decoupled"] += comp_rmse(net_d(dd, ad, bd), x)

    rows = [["method", "S0", "S1", "S2", "S3"]]
    print(f"[comp] L={args.L} nimg={args.nimg} noise-avg over {noises}", flush=True)
    for m, vals in acc.items():
        if not vals:
            continue
        mean = np.mean(np.array(vals), axis=0)
        rows.append([m] + [f"{v:.3f}" for v in mean])
        print(f"  {m:10s}: S0={mean[0]:.3f} S1={mean[1]:.3f} S2={mean[2]:.3f} S3={mean[3]:.3f}", flush=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[comp] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
