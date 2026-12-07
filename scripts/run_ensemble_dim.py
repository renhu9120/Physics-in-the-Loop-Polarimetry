"""
Coherent-phase ensemble comparison.

This orchestrator compares two phase families as Stokes RMSE versus spectral entropy:
  * fixed-basis (Zernike): read from an existing phase_complexity.csv (Stage 5), optionally
    extended with one high-mode point (--zernike_hi) for a high-entropy learnable anchor.
  * i.i.d. random: NEW training+eval at random-field bandwidths --bw_list (higher bw ->
    higher spectral entropy), giving the genuine within-ensemble degradation curve.

The primary output is the closest-entropy Zernike/random comparison. Interpretation must
remain restricted to the tested ensembles because other spatial statistics also differ.

Reuses the VERIFIED train/eval scripts as subprocesses; nothing in the forward/network is
touched. Writes results/<out>/ensemble_dim.csv.

Smoke (synthetic-free entropy check + tiny ctrl is in --smoke):
  python scripts/run_ensemble_dim.py --smoke

Cloud (real SPDataset, ~0.5 GPU-day):
  python scripts/run_ensemble_dim.py --data_mode spdataset \
     --sp_root <train> --sp_eval_root <test> --sp_channel 1 \
     --bw_list 0.03,0.06,0.10,0.20 --zernike_hi 200 --iters_per_pt 8000 \
     --base 64 --batch 16 --patch 96 --eval_Ls 4,6,8 --nimg 24 --amp \
     --zernike_csv results/phase_complexity/phase_complexity.csv --out results/ensemble_dim
"""
import sys, os, csv, argparse, subprocess, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from core.zernike import zernike_wavefront, spectral_entropy
from core.spdata import _smooth_phase

PY = sys.executable
HERE = os.path.dirname(__file__)


def fmt(sec):
    sec = max(0.0, float(sec))
    return f"{sec/60:.1f}m" if sec < 3600 else f"{sec/3600:.2f}h"


def mean_entropy_random(bw, size, samples=16):
    es = []
    for s in range(samples):
        g = torch.Generator(device="cpu").manual_seed(2000 + s)
        es.append(spectral_entropy(_smooth_phase(size, size, "cpu", g, bw)))
    return sum(es) / len(es)


def mean_entropy_zernike(nm, size, samples=16):
    es = []
    for s in range(samples):
        g = torch.Generator(device="cpu").manual_seed(1000 + s)
        es.append(spectral_entropy(zernike_wavefront(size, size, "cpu", g, nm)))
    return sum(es) / len(es)


def parse_eval_learned(path, eval_Ls):
    agg = {L: [] for L in eval_Ls}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["method"] == "learned" and int(row["L"]) in agg:
                agg[int(row["L"])].append(float(row["stokes_rmse"]))
    return {L: (sum(v) / len(v) if v else float("nan")) for L, v in agg.items()}


def train_eval_point(args, phase_flag, kout, eval_Ls):
    ckpt = os.path.join(kout, "final.pt"); ecsv = os.path.join(kout, "eval_final.csv")
    if args.resume and os.path.exists(ecsv):
        print(f"[ens] {kout}: eval_final.csv exists, skipping (resume)", flush=True)
        return ecsv
    sp_tr = ["--sp_root", args.sp_root, "--sp_eval_root", args.sp_eval_root,
             "--sp_channel", str(args.sp_channel)]
    sp_ev = ["--sp_root", (args.sp_eval_root or args.sp_root), "--sp_channel", str(args.sp_channel)]
    tr = [PY, os.path.join(HERE, "modify_train.py"), "--data_mode", "spdataset", *phase_flag, *sp_tr,
          "--T", str(args.T), "--base", str(args.base), "--unet_depth", str(args.unet_depth),
          "--kinit", str(args.kinit), "--batch", str(args.batch), "--patch", str(args.patch),
          "--iters", str(args.iters_per_pt), "--lmin", str(args.lmin), "--lmax", str(args.lmax),
          "--eval_every", "1000", "--print_every", "200", "--eval_Ls", args.eval_Ls, "--out", kout]
    if args.resume:
        tr.append("--resume")
    if args.amp:
        tr.append("--amp")
    subprocess.run(tr, check=True)
    ev = [PY, os.path.join(HERE, "modify_eval.py"), "--ckpt", ckpt, "--data_mode", "spdataset",
          *phase_flag, *sp_ev, "--T", str(args.T), "--base", str(args.base),
          "--unet_depth", str(args.unet_depth), "--kinit", str(args.kinit), "--patch", str(args.patch),
          "--nimg", str(args.nimg), "--Ls", args.eval_Ls, "--noises", args.eval_noise,
          "--no_pnp", "--out", ecsv]
    subprocess.run(ev, check=True)
    return ecsv


def read_zernike_series(path, eval_Ls):
    """Pull the Stage-5 Zernike series (ensemble='zernike') from phase_complexity.csv."""
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({"ensemble": "zernike", "param": f"n={r['n_modes']}",
                         "spectral_entropy": float(r["spectral_entropy"]),
                         **{f"srmse_L{L}": float(r.get(f"srmse_L{L}", "nan")) for L in eval_Ls}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="entropy sanity + arg check, no training")
    ap.add_argument("--data_mode", default="spdataset", choices=["spdataset"])
    ap.add_argument("--sp_root", default=""); ap.add_argument("--sp_eval_root", default="")
    ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--bw_list", default="0.03,0.06,0.10,0.20", help="random-field bandwidths (entropy axis)")
    ap.add_argument("--zernike_hi", type=int, default=0, help="optional extra high-mode Zernike point (0=skip)")
    ap.add_argument("--zernike_csv", default="results/phase_complexity/phase_complexity.csv")
    ap.add_argument("--iters_per_pt", type=int, default=8000)
    ap.add_argument("--base", type=int, default=64); ap.add_argument("--unet_depth", type=int, default=3)
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lmin", type=int, default=6); ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--eval_Ls", default="4,6,8"); ap.add_argument("--nimg", type=int, default=24)
    ap.add_argument("--eval_noise", default="0,0.05,0.1")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="results/ensemble_dim")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    eval_Ls = [int(s) for s in args.eval_Ls.split(",") if s]
    bws = [float(s) for s in args.bw_list.split(",") if s]

    if args.smoke:
        print("[ens-smoke] spectral entropy by ensemble (size=96):")
        for nm in [5, 64, 200]:
            print(f"  zernike n={nm:3d}: entropy={mean_entropy_zernike(nm, 96):.3f}")
        for bw in bws:
            print(f"  random  bw={bw:.2f}: entropy={mean_entropy_random(bw, 96):.3f}")
        print("[ens-smoke] OK (no training in smoke)")
        return

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rows = read_zernike_series(args.zernike_csv, eval_Ls)
    print(f"[ens] loaded {len(rows)} Zernike points from {args.zernike_csv}", flush=True)

    if args.zernike_hi > 0:                              # high-entropy learnable anchor
        kout = os.path.join(args.out, f"zernike_n{args.zernike_hi}")
        ent = mean_entropy_zernike(args.zernike_hi, args.patch)
        print(f"\n[ens] === Zernike n={args.zernike_hi} (entropy={ent:.3f}) ===", flush=True)
        ecsv = train_eval_point(args, ["--sp_phase", "zernike", "--phase_nmodes", str(args.zernike_hi)],
                                kout, eval_Ls)
        sr = parse_eval_learned(ecsv, eval_Ls)
        rows.append({"ensemble": "zernike", "param": f"n={args.zernike_hi}", "spectral_entropy": ent,
                     **{f"srmse_L{L}": sr[L] for L in eval_Ls}})

    for i, bw in enumerate(bws, 1):                      # i.i.d. random bandwidth sweep
        kout = os.path.join(args.out, f"random_bw{bw}")
        ent = mean_entropy_random(bw, args.patch)
        print(f"\n[ens] === random bw={bw} (entropy={ent:.3f}) point {i}/{len(bws)} "
              f"elapsed={fmt(time.time()-t0)} ===", flush=True)
        ecsv = train_eval_point(args, ["--sp_phase", "random", "--sp_phase_bw", str(bw)], kout, eval_Ls)
        sr = parse_eval_learned(ecsv, eval_Ls)
        rows.append({"ensemble": "random", "param": f"bw={bw}", "spectral_entropy": ent,
                     **{f"srmse_L{L}": sr[L] for L in eval_Ls}})

    out_csv = os.path.join(args.out, "ensemble_dim.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ensemble", "param", "spectral_entropy"] + [f"srmse_L{L}" for L in eval_Ls])
        for r in sorted(rows, key=lambda x: (x["ensemble"], x["spectral_entropy"])):
            w.writerow([r["ensemble"], r["param"], f"{r['spectral_entropy']:.4f}"]
                       + [f"{r[f'srmse_L{L}']:.4f}" for L in eval_Ls])
    print(f"\n[ens] wrote {out_csv}", flush=True)

    # matched-entropy contrast verdict (the decisive test): closest zernike/random entropy pair
    Lref = eval_Ls[-1]
    zs = [r for r in rows if r["ensemble"] == "zernike"]
    rs = [r for r in rows if r["ensemble"] == "random"]
    if zs and rs:
        best = min(((z, r) for z in zs for r in rs),
                   key=lambda p: abs(p[0]["spectral_entropy"] - p[1]["spectral_entropy"]))
        z, r = best
        gap_ent = abs(z["spectral_entropy"] - r["spectral_entropy"])
        ratio = r[f"srmse_L{Lref}"] / max(1e-6, z[f"srmse_L{Lref}"])
        print(f"\n=== MATCHED-ENTROPY CONTRAST (L={Lref}) ===", flush=True)
        print(f"  zernike {z['param']}: entropy={z['spectral_entropy']:.3f} "
              f"sRMSE={z[f'srmse_L{Lref}']:.3f}", flush=True)
        print(f"  random  {r['param']}: entropy={r['spectral_entropy']:.3f} "
              f"sRMSE={r[f'srmse_L{Lref}']:.3f}", flush=True)
        print(f"  entropy gap={gap_ent:.3f}  learnability ratio random/zernike={ratio:.1f}x", flush=True)
        print("  This contrast is descriptive; family-specific spatial statistics remain confounded.", flush=True)


if __name__ == "__main__":
    main()
