"""
Per-scene evaluation on the frozen test split.

For every test scene, samples several patches and reports the noise-averaged Stokes
RMSE / DoLP PSNR / AoLP error for ours (unrolled), AF-TV, and no-prior, so the
paper can show the per-scene distribution of wins/losses instead of hand-picked
crops. patch=96 to match the headline aggregate. Read-only.

  python scripts/eval_per_scene.py --ckpt results/sp_lowdim_coupled/final.pt \
     --sp_test dataset/.../test --L 8 --ncrop 8 --patch 96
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


def scene_batch(path, ch, patch, ncrop, dev, seed):
    S = SP._load_stokes(path, ch); H, W, _ = S.shape
    rng = np.random.default_rng(seed); gen = torch.Generator(device=dev).manual_seed(seed)
    xs = []
    for _ in range(ncrop):
        y = rng.integers(0, H - patch); x0 = rng.integers(0, W - patch)
        p = torch.tensor(S[y:y + patch, x0:x0 + patch], device=dev, dtype=torch.float32)
        xs.append(SP.stokes_to_jones(p, gen=gen, phase_mode="lowdim"))
    xb = torch.stack(xs)
    return xb / xb.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * patch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--sp_test", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--ncrop", type=int, default=8); ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--unet_depth", type=int, default=3); ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--pnp_tv_weight", type=float, default=0.03); ap.add_argument("--pnp_K", type=int, default=200)
    ap.add_argument("--out", default="results/per_scene.csv"); ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    noises = [float(s) for s in args.noises.split(",") if s != ""]
    net = BigUnrolledQPR(T=args.T, base=args.base, unet_depth=args.unet_depth, kinit=args.kinit).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()
    scenes = sorted(glob.glob(os.path.join(args.sp_test, "*.npy")))
    print(f"[per_scene] {len(scenes)} scenes, L={args.L}, {args.ncrop} crops, patch {args.patch}", flush=True)

    rows = [["scene", "method", "stokes_rmse", "dolp_psnr", "aolp_err"]]
    agg = {m: [] for m in ("learned", "pnp-tv", "no-prior")}
    for f in scenes:
        name = os.path.splitext(os.path.basename(f))[0]
        per = {m: {"sr": [], "dp": [], "ae": []} for m in agg}
        for si, nz in enumerate(noises):
            x = scene_batch(f, args.sp_channel, args.patch, args.ncrop, dev, args.seed + si)
            d = DG.make_masks(x.shape[0], args.L, args.patch, dev, seed=args.seed + 1, coupled=True)
            a = DG.make_analyzers(x.shape[0], args.L, dev, seed=args.seed + 2)
            gn = torch.Generator(device=dev).manual_seed(args.seed + 3)
            b = DG.add_noise(PB.measure(x, d, a), nz, "gaussian", gn)
            with torch.no_grad():
                out = {"learned": net(d, a, b),
                       "pnp-tv": BL.pnp_tv(d, a, b, K=args.pnp_K, tv_weight=args.pnp_tv_weight),
                       "no-prior": flow(d, a, b)}
            for m, xh in out.items():
                per[m]["sr"] += M.stokes_rmse(xh, x)
                per[m]["dp"] += M.dolp_psnr(xh, x)
                per[m]["ae"] += M.aolp_err(xh, x)
        for m in agg:
            sr = float(np.mean(per[m]["sr"])); dp = float(np.mean(per[m]["dp"])); ae = float(np.mean(per[m]["ae"]))
            rows.append([name, m, f"{sr:.3f}", f"{dp:.2f}", f"{ae:.3f}"]); agg[m].append(sr)
        print(f"  {name}: learned {np.mean(per['learned']['sr']):.3f} | "
              f"pnp {np.mean(per['pnp-tv']['sr']):.3f} | np {np.mean(per['no-prior']['sr']):.3f}", flush=True)

    with open(args.out, "w", newline="") as fo:
        csv.writer(fo).writerows(rows)
    lo, pn = np.array(agg["learned"]), np.array(agg["pnp-tv"])
    wins = int((lo < pn).sum())
    print(f"\n[per_scene] wrote {args.out}", flush=True)
    print(f"[per_scene] mean Stokes RMSE: learned {lo.mean():.3f} | pnp-tv {pn.mean():.3f} | "
          f"no-prior {np.mean(agg['no-prior']):.3f}", flush=True)
    print(f"[per_scene] learned beats PnP-TV on {wins}/{len(lo)} scenes "
          f"(median learned {np.median(lo):.3f} vs pnp {np.median(pn):.3f})", flush=True)


if __name__ == "__main__":
    main()
