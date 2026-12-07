"""
Zernike phase-family sweep used in the coherent-phase study.

For each Zernike-mode count, train an otherwise identical model on the corresponding
common-phase ensemble and report validation Stokes RMSE and spectral entropy. The script
does not assume a monotone relationship.

Reuses the VERIFIED train/eval scripts as subprocesses (nothing in the forward/network is
touched). For each n_modes it writes results/<out>/k<nm>/{final.pt,eval_final.csv}, then
aggregates results/<out>/phase_complexity.csv with columns:
    n_modes, spectral_entropy, srmse_L<...>(learned, noise-averaged)

Smoke (synthetic ctrl, tiny):
  python scripts/run_phase_complexity.py --data_mode ctrl --nmodes 2,8,32 \
     --iters_per_k 60 --eval_every 30 --base 32 --batch 4 --patch 64 \
     --eval_Ls 6,8 --nimg 4 --out results/smoke_phasecx

Cloud (real SPDataset):
  python scripts/run_phase_complexity.py --data_mode spdataset \
     --sp_root <train> --sp_eval_root <test> --sp_channel 1 \
     --nmodes 1,2,3,5,8,16,32,64 --iters_per_k 8000 --base 64 --batch 16 \
     --patch 96 --eval_Ls 4,6,8 --nimg 24 --amp --out results/phase_complexity
"""
import sys, os, csv, argparse, subprocess, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from core.zernike import zernike_wavefront, spectral_entropy

PY = sys.executable
HERE = os.path.dirname(__file__)


def fmt_seconds(sec):
    sec = max(0.0, float(sec))
    if sec < 3600:
        return f"{sec/60:.1f}m"
    return f"{sec/3600:.2f}h"


def mean_entropy(nm, size, samples=16):
    es = []
    for s in range(samples):
        g = torch.Generator(device="cpu").manual_seed(1000 + s)
        es.append(spectral_entropy(zernike_wavefront(size, size, "cpu", g, nm)))
    return sum(es) / len(es)


def parse_eval_learned(path, eval_Ls):
    """eval.csv -> {L: noise-averaged learned Stokes RMSE}."""
    agg = {L: [] for L in eval_Ls}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["method"] == "learned" and int(row["L"]) in agg:
                agg[int(row["L"])].append(float(row["stokes_rmse"]))
    return {L: (sum(v) / len(v) if v else float("nan")) for L, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_mode", default="spdataset", choices=["ctrl", "spdataset"])
    ap.add_argument("--sp_root", default=""); ap.add_argument("--sp_eval_root", default="")
    ap.add_argument("--sp_channel", type=int, default=1); ap.add_argument("--sp_exclude", default="")
    ap.add_argument("--nmodes", default="1,2,3,5,8,16,32,64",
                    help="comma list of Zernike-mode counts (the complexity axis)")
    ap.add_argument("--iters_per_k", type=int, default=8000,
                    help="training iters per n_modes (trend matters; keep modest to fit budget)")
    ap.add_argument("--base", type=int, default=64); ap.add_argument("--unet_depth", type=int, default=3)
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lmin", type=int, default=6); ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--print_every", type=int, default=100,
                    help="progress print interval passed to modify_train for each n_modes")
    ap.add_argument("--eval_Ls", default="4,6,8"); ap.add_argument("--nimg", type=int, default=24)
    ap.add_argument("--eval_noise", default="0,0.05,0.1")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="results/phase_complexity")
    ap.add_argument("--resume", action="store_true", help="skip n_modes whose eval.csv already exists")
    args = ap.parse_args()

    nmodes = [int(s) for s in args.nmodes.split(",") if s]
    eval_Ls = [int(s) for s in args.eval_Ls.split(",") if s]
    os.makedirs(args.out, exist_ok=True)
    t_all = time.time()
    print(f"[phase_cx] start={time.strftime('%Y-%m-%d %H:%M:%S')} "
          f"n_modes sweep={nmodes} iters/k={args.iters_per_k} data={args.data_mode}", flush=True)

    rows = []
    for idx, nm in enumerate(nmodes, start=1):
        t_nm = time.time()
        print(f"\n[phase_cx] point {idx}/{len(nmodes)} n_modes={nm} "
              f"elapsed_total={fmt_seconds(t_nm - t_all)}", flush=True)
        kout = os.path.join(args.out, f"k{nm}")
        ckpt = os.path.join(kout, "final.pt"); ecsv = os.path.join(kout, "eval_final.csv")
        ent = mean_entropy(nm, args.patch)
        if args.resume and os.path.exists(ecsv):
            print(f"[phase_cx] n_modes={nm}: eval_final.csv exists, skipping (resume)", flush=True)
        else:
            phase_flag = (["--sp_phase", "zernike"] if args.data_mode == "spdataset"
                          else ["--common_phase", "zernike"])
            if args.data_mode == "spdataset":
                sp_train_args = ["--sp_root", args.sp_root, "--sp_eval_root", args.sp_eval_root,
                                 "--sp_channel", str(args.sp_channel)]
                if args.sp_exclude:
                    sp_train_args += ["--sp_exclude", args.sp_exclude]
                sp_eval_root = args.sp_eval_root or args.sp_root
                sp_eval_args = ["--sp_root", sp_eval_root, "--sp_channel", str(args.sp_channel)]
            else:
                sp_train_args = []
                sp_eval_args = []
            tr = [PY, os.path.join(HERE, "modify_train.py"), "--data_mode", args.data_mode,
                  *phase_flag, "--phase_nmodes", str(nm), *sp_train_args,
                  "--T", str(args.T), "--base", str(args.base), "--unet_depth", str(args.unet_depth),
                  "--kinit", str(args.kinit), "--batch", str(args.batch), "--patch", str(args.patch),
                  "--iters", str(args.iters_per_k), "--lmin", str(args.lmin), "--lmax", str(args.lmax),
                  "--eval_every", str(args.eval_every), "--print_every", str(args.print_every),
                  "--eval_Ls", args.eval_Ls, "--out", kout]
            if args.resume:
                tr.append("--resume")
            if args.amp:
                tr.append("--amp")
            print(f"[phase_cx] === train n_modes={nm} (entropy={ent:.3f}) ===", flush=True)
            subprocess.run(tr, check=True)
            ev = [PY, os.path.join(HERE, "modify_eval.py"), "--ckpt", ckpt, "--data_mode", args.data_mode,
                  *phase_flag, "--phase_nmodes", str(nm), *sp_eval_args,
                  "--T", str(args.T), "--base", str(args.base), "--unet_depth", str(args.unet_depth),
                  "--kinit", str(args.kinit), "--patch", str(args.patch), "--nimg", str(args.nimg),
                  "--Ls", args.eval_Ls, "--noises", args.eval_noise, "--no_pnp", "--out", ecsv]
            print(f"[phase_cx] === eval  n_modes={nm} ===", flush=True)
            subprocess.run(ev, check=True)

        sr = parse_eval_learned(ecsv, eval_Ls)
        row = {"n_modes": nm, "spectral_entropy": ent, **{f"srmse_L{L}": sr[L] for L in eval_Ls}}
        rows.append(row)
        elapsed_total = time.time() - t_all
        avg_per_point = elapsed_total / idx
        eta = avg_per_point * (len(nmodes) - idx)
        print(f"[phase_cx] n_modes={nm}: {row} | point_time={fmt_seconds(time.time() - t_nm)} "
              f"elapsed={fmt_seconds(elapsed_total)} ETA={fmt_seconds(eta)}", flush=True)

    out_csv = os.path.join(args.out, "phase_complexity.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_modes", "spectral_entropy"] + [f"srmse_L{L}" for L in eval_Ls])
        for r in rows:
            w.writerow([r["n_modes"], f"{r['spectral_entropy']:.4f}"]
                       + [f"{r[f'srmse_L{L}']:.4f}" for L in eval_Ls])
    print(f"[phase_cx] wrote {out_csv}", flush=True)

    # Descriptive monotonicity summary at the smallest evaluated acquisition budget.
    Lref = eval_Ls[0]
    seq = [r[f"srmse_L{Lref}"] for r in rows]
    incr = sum(1 for i in range(1, len(seq)) if seq[i] >= seq[i - 1] - 0.02)
    needed = max(1, len(seq) - 2)
    print(f"\n=== Zernike sweep summary (L={Lref}) ===", flush=True)
    print("  n_modes : " + " ".join(f"{r['n_modes']:>6d}" for r in rows), flush=True)
    print("  sRMSE   : " + " ".join(f"{v:6.3f}" for v in seq), flush=True)
    print(f"  approximately nondecreasing steps: {incr}/{len(seq)-1} "
          f"(descriptive only; threshold={needed})", flush=True)


if __name__ == "__main__":
    main()
