"""
Modify-route evaluator (Stokes-primary). Loads a trained learned model and sweeps the
oversampling L and noise on a specified evaluation split, reporting Stokes RMSE (primary), Jones PSNR,
DoLP PSNR and AoLP error for: learned (this ckpt), no-prior amplitude flow on the same
mask type, and a decoupled no-prior structural control (diagonal masks). Optionally a
second learned ckpt trained with --decoupled gives the learned-decoupled C2 row.

Writes eval.csv and prints a GO/NO-GO verdict for the under-determined regime.

  python scripts/modify_eval.py --ckpt results/sp_lowdim_coupled/final.pt --data_mode spdataset \
     --sp_root <test_dir> --T 8 --base 48 --patch 64 --nimg 32
"""
import sys, os, csv, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, metrics_pol as M, baselines as BL
from core.unrolled_big import BigUnrolledQPR


def load_net(path, args, dev):
    net = BigUnrolledQPR(T=args.T, base=args.base, unet_depth=args.unet_depth,
                         shared=not args.per_layer, kinit=args.kinit).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
    return net


def load_postproc(path, args, dev):
    from core.baseline_net import LearnedPostProc
    net = LearnedPostProc(base=args.base, unet_depth=args.unet_depth,
                          kinit=args.postproc_kinit, use_grad=not args.postproc_nograd).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
    return net


def load_physics(path, args, dev, mode):
    from core.unrolled_physics_ablation import PhysicsAblationQPR
    net = PhysicsAblationQPR(T=args.T, base=args.base, unet_depth=args.unet_depth,
                             kinit=args.kinit, physics_mode=mode).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
    return net


def flow(d, a, b, T=400):
    x = PB.spectral_init(d, a, b, n_iter=80); L = d.shape[1]
    for _ in range(T):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


def make_x(args, B, size, dev, seed):
    if args.data_mode == "ctrl":
        from core import datagen_ctrl as DC
        return DC.make_jones_batch_ctrl(B, size, dev, seed=seed,
                                        common_phase=args.common_phase, phase_nmodes=args.phase_nmodes)
    if args.data_mode == "spdataset":
        import core.spdata as SP
        SP.list_sp_files(args.sp_root)
        return SP.make_jones_batch_sp(B, size, dev, args.sp_root, channel=args.sp_channel,
                                      seed=seed, phase_mode=args.sp_phase,
                                      phase_nmodes=args.phase_nmodes, phase_bw=args.sp_phase_bw,
                                      phase_std=args.sp_phase_std)
    return DG.make_jones_batch(B, size, dev, seed=seed)


def _axis_analyzers(B, L, dev, dtype=torch.float32):
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    a = torch.zeros(B, L, 2, dtype=cdt, device=dev)
    half = max(1, L // 2); a[:, :half, 0] = 1.0; a[:, half:, 1] = 1.0
    return a


def make_inputs(args, x, L, noise, dev, seed, coupled, sensing_decouple=False):
    B, size = x.shape[0], x.shape[1]
    if sensing_decouple:                                        # fully decoupled sensing
        d = DG.make_masks(B, L, size, dev, seed=seed * 7 + 1, coupled=False)
        a = _axis_analyzers(B, L, dev)
    else:
        d = DG.make_masks(B, L, size, dev, seed=seed * 7 + 1, coupled=coupled)
        a = DG.make_analyzers(B, L, dev, seed=seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), noise, "gaussian", gn)
    return d, a, b


def row_metrics(xh, x):
    return (float(np.mean(M.stokes_rmse(xh, x))), float(np.mean(M.psnr_jones(xh, x))),
            float(np.mean(M.dolp_psnr(xh, x))), float(np.mean(M.aolp_err(xh, x))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="learned (coupled) checkpoint")
    ap.add_argument("--ckpt_decoupled", default="", help="optional learned-decoupled ckpt (C2)")
    ap.add_argument("--ckpt_postproc", default="", help="optional matched U-Net postproc baseline ckpt (fairness)")
    ap.add_argument("--ckpt_physnone", default="", help="optional recurrent-no-physics ablation ckpt (B2)")
    ap.add_argument("--ckpt_physwrong", default="", help="optional wrong-physics ablation ckpt (B4)")
    ap.add_argument("--postproc_kinit", type=int, default=40)
    ap.add_argument("--postproc_nograd", action="store_true")
    ap.add_argument("--data_mode", default="spdataset", choices=["ctrl", "spdataset", "rgb"])
    ap.add_argument("--common_phase", default="zero", choices=["zero", "lowdim", "zernike", "random"])
    ap.add_argument("--phase_nmodes", type=int, default=5,
                    help="Zernike-mode count for zernike phase mode (complexity-continuum knob)")
    ap.add_argument("--sp_phase_std", type=float, default=None,
                    help="target std of the common phase for sp_phase=zernike/random "
                         "(default None = historical values: 2.0 zernike, pi random)")
    ap.add_argument("--sp_phase_bw", type=float, default=0.10,
                    help="random-field bandwidth for sp_phase=random (ensemble-dimensionality knob)")
    ap.add_argument("--sp_root", default=""); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--sp_phase", default="lowdim", choices=["lowdim", "zernike", "random", "zero"])
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--unet_depth", type=int, default=3); ap.add_argument("--per_layer", action="store_true")
    ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--patch", type=int, default=64); ap.add_argument("--nimg", type=int, default=32)
    ap.add_argument("--pnp_tv_weight", type=float, default=0.03); ap.add_argument("--pnp_K", type=int, default=200)
    ap.add_argument("--no_pnp", action="store_true", help="skip the AF-TV baseline")
    ap.add_argument("--decouple_sensing", action="store_true",
                    help="evaluate the ckpt on fully decoupled sensing (for a decouple-sensing-trained model)")
    ap.add_argument("--Ls", default="4,6,8,10,12,16"); ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--out", default=""); ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Ls = [int(s) for s in args.Ls.split(",") if s]
    noises = [float(s) for s in args.noises.split(",") if s != ""]
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "eval.csv")

    net = load_net(args.ckpt, args, dev)
    net_dec = load_net(args.ckpt_decoupled, args, dev) if args.ckpt_decoupled else None
    net_pp = load_postproc(args.ckpt_postproc, args, dev) if args.ckpt_postproc else None
    net_pn = load_physics(args.ckpt_physnone, args, dev, "none") if args.ckpt_physnone else None
    net_pw = load_physics(args.ckpt_physwrong, args, dev, "wrong") if args.ckpt_physwrong else None

    rows = [["L", "noise", "method", "stokes_rmse", "psnr", "dolp_psnr", "aolp_err"]]
    print(f"[modify_eval] ckpt={args.ckpt} data={args.data_mode} nimg={args.nimg} dev={dev}", flush=True)
    agg = {}  # (L, method) -> list of stokes_rmse over noise
    with torch.no_grad():
        for L in Ls:
            for nz in noises:
                x = make_x(args, args.nimg, args.patch, dev, seed=args.seed + L)
                d, a, b = make_inputs(args, x, L, nz, dev, args.seed + L, coupled=True,
                                      sensing_decouple=args.decouple_sensing)
                methods = {"learned": net(d, a, b), "no-prior": flow(d, a, b),
                           "zero-pred": torch.zeros_like(x)}    # trivial floor: Stokes RMSE == 1.0
                if net_pp is not None:
                    methods["learned-postproc"] = net_pp(d, a, b)
                if net_pn is not None:
                    methods["phys-none"] = net_pn(d, a, b)
                if net_pw is not None:
                    methods["phys-wrong"] = net_pw(d, a, b)
                if not args.no_pnp:
                    methods["pnp-tv"] = BL.pnp_tv(d, a, b, K=args.pnp_K, tv_weight=args.pnp_tv_weight)
                dd, ad, bd = make_inputs(args, x, L, nz, dev, args.seed + L, coupled=False)
                methods["decoupled-np"] = flow(dd, ad, bd)
                if net_dec is not None:
                    methods["learned-decoupled"] = net_dec(dd, ad, bd)
                for name, xh in methods.items():
                    sr, ps, dp, ae = row_metrics(xh, x)
                    rows.append([L, nz, name, f"{sr:.3f}", f"{ps:.2f}", f"{dp:.2f}", f"{ae:.3f}"])
                    agg.setdefault((L, name), []).append(sr)
            ms = {nm: np.mean(agg[(L, nm)]) for (LL, nm) in agg if LL == L}
            print(f"  L={L:2d} | sRMSE " + " ".join(f"{nm}={v:.3f}" for nm, v in ms.items()), flush=True)
    with open(out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[modify_eval] wrote {out}", flush=True)

    # GO/NO-GO on the under-determined regime
    print("\n=== GO/NO-GO (under-determined L in {4,6,8}) ===", flush=True)
    go_hits = 0; checked = 0
    for L in [l for l in (4, 6, 8) if l in Ls]:
        lr = np.mean(agg[(L, "learned")]); npv = np.mean(agg[(L, "no-prior")])
        margin = npv - lr; checked += 1
        ok = (lr < 0.7) and (margin > 0.1)
        go_hits += int(ok)
        print(f"  L={L}: learned sRMSE={lr:.3f}  no-prior={npv:.3f}  margin={margin:+.3f}  "
              f"{'OK' if ok else 'weak'}", flush=True)
    verdict = "GO" if checked and go_hits == checked else ("PARTIAL" if go_hits else "NO-GO")
    print(f"  -> {verdict}  (learned sRMSE<0.7 AND beats no-prior by >0.1 on {go_hits}/{checked} L)", flush=True)


if __name__ == "__main__":
    main()
