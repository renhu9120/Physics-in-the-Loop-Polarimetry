"""
Final frozen-model evaluation on the preregistered test split. Every model
checkpoint, the AF-TV parameters, and the no-prior parameters are fixed before
this script is run. It produces per-scene and aggregate sRMSE, DoLP PSNR, and
AoLP error, plus an exact two-sided scene-level sign test at L=8.

Use the frozen split manifests in data_manifests/. Do not tune configurations on
the test split. Crops are deterministic for a given scene, noise level, and seed.

Read-only: writes results/fresh_scenes_eval.csv and results/fresh_scenes_per_scene.csv.

  python scripts/eval_fresh_scenes.py \
     --sp_test dataset/test \
     --aftv_w 0.03 --aftv_K 200 --np_step 1.0 --np_iters 400
"""
import sys, os, csv, glob, time, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, baselines as BL, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR


def load_unrolled(path, base, T, depth, kinit, dev):
    net = BigUnrolledQPR(T=T, base=base, unet_depth=depth, kinit=kinit).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); return net


def load_postproc(path, base, depth, kinit, dev):
    from core.baseline_net import LearnedPostProc
    net = LearnedPostProc(base=base, unet_depth=depth, kinit=kinit, use_grad=True).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); return net


def load_physics(path, base, T, depth, kinit, mode, dev):
    from core.unrolled_physics_ablation import PhysicsAblationQPR
    net = PhysicsAblationQPR(T=T, base=base, unet_depth=depth, kinit=kinit, physics_mode=mode).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); return net


def axis_analyzers(B, L, dev):
    a = torch.zeros(B, L, 2, dtype=torch.complex64, device=dev)
    half = max(1, L // 2); a[:, :half, 0] = 1.0; a[:, half:, 1] = 1.0
    return a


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


def no_prior(d, a, b, step, iters):
    x = PB.spectral_init(d, a, b, n_iter=80); L = d.shape[1]
    for _ in range(iters):
        x = x - (step / L) * PB.amp_grad(x, d, a, b)
    return x


def sign_test_two_sided(wins, n):
    """exact two-sided sign test p-value: 2 * P(X >= max(wins, n-wins)) under Bin(n,0.5),
    capped at 1 (ties assumed absent)."""
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp_test", required=True, help="directory containing the frozen test scenes")
    ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--ckpt", default="results/sp_lowdim_coupled/final.pt")
    ap.add_argument("--ckpt_postproc", default="results/sp_postproc_lowdim/final.pt")
    ap.add_argument("--ckpt_physnone", default="results/sp_phys_none/final.pt")
    ap.add_argument("--ckpt_physwrong", default="results/sp_phys_wrong/final.pt")
    ap.add_argument("--ckpt_decoupled", default="results/sp_decouple_sensing/final.pt")
    ap.add_argument("--ckpt_physonly", default="results/d2b_sp_physics_only/final.pt",
                    help="frozen-alpha physics-only control (same arch as the unrolled model)")
    ap.add_argument("--base", type=int, default=64); ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--unet_depth", type=int, default=3); ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--patch", type=int, default=96); ap.add_argument("--ncrop", type=int, default=8)
    ap.add_argument("--noises", default="0,0.05,0.1")
    ap.add_argument("--Ls", default="4,6,8,12,16", help="main-battery L grid")
    ap.add_argument("--Ls_decoupled", default="4,6,8,12")
    # FROZEN baseline params (from D1 protocol; defaults = current paper values)
    ap.add_argument("--aftv_w", type=float, default=0.03); ap.add_argument("--aftv_K", type=int, default=200)
    ap.add_argument("--np_step", type=float, default=1.0); ap.add_argument("--np_iters", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", default="results/fresh_scenes_eval.csv")
    ap.add_argument("--out_per_scene", default="results/fresh_scenes_per_scene.csv")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    noises = [float(s) for s in args.noises.split(",") if s != ""]
    Ls = [int(s) for s in args.Ls.split(",") if s]
    Ls_dec = [int(s) for s in args.Ls_decoupled.split(",") if s]
    scenes = sorted(glob.glob(os.path.join(args.sp_test, "*.npy")))
    assert scenes, f"no .npy under {args.sp_test}"

    net = load_unrolled(args.ckpt, args.base, args.T, args.unet_depth, args.kinit, dev)
    net_pp = load_postproc(args.ckpt_postproc, args.base, args.unet_depth, args.kinit, dev) \
        if os.path.exists(args.ckpt_postproc) else None
    net_pn = load_physics(args.ckpt_physnone, args.base, args.T, args.unet_depth, args.kinit, "none", dev) \
        if os.path.exists(args.ckpt_physnone) else None
    net_pw = load_physics(args.ckpt_physwrong, args.base, args.T, args.unet_depth, args.kinit, "wrong", dev) \
        if os.path.exists(args.ckpt_physwrong) else None
    net_dec = load_unrolled(args.ckpt_decoupled, args.base, args.T, args.unet_depth, args.kinit, dev) \
        if os.path.exists(args.ckpt_decoupled) else None
    net_po = load_unrolled(args.ckpt_physonly, args.base, args.T, args.unet_depth, args.kinit, dev) \
        if os.path.exists(args.ckpt_physonly) else None

    print(f"[D1] TEST={args.sp_test} ({len(scenes)} scenes) L={Ls} ncrop={args.ncrop} "
          f"AF-TV(w={args.aftv_w},K={args.aftv_K}) no-prior(step={args.np_step},it={args.np_iters}) dev={dev}",
          flush=True)
    print("[D1] Test-split configurations must remain frozen.", flush=True)

    per_rows = [["scene", "L", "method", "stokes_rmse", "dolp_psnr", "aolp_err"]]
    agg = {}                                   # (L, method) -> list of per-scene means
    win_l8 = {"aftv": [], "ours": []}          # per-scene sRMSE at L=8 for sign test
    t0 = time.time()

    for si, f in enumerate(scenes):
        name = os.path.splitext(os.path.basename(f))[0]
        with torch.no_grad():
            for L in Ls:
                acc = {}
                for k, nz in enumerate(noises):
                    x = scene_batch(f, args.sp_channel, args.patch, args.ncrop, dev, args.seed + k)
                    d = DG.make_masks(x.shape[0], L, args.patch, dev, seed=args.seed + 1, coupled=True)
                    a = DG.make_analyzers(x.shape[0], L, dev, seed=args.seed + 2)
                    gn = torch.Generator(device=dev).manual_seed(args.seed + 3)
                    b = DG.add_noise(PB.measure(x, d, a), nz, "gaussian", gn)
                    out = {"ours": net(d, a, b),
                           "aftv": BL.pnp_tv(d, a, b, K=args.aftv_K, tv_weight=args.aftv_w),
                           "no-prior": no_prior(d, a, b, args.np_step, args.np_iters),
                           "zero-pred": torch.zeros_like(x)}
                    if net_pp is not None:
                        out["postproc"] = net_pp(d, a, b)
                    if L == 8 and net_pn is not None:
                        out["phys-none"] = net_pn(d, a, b)
                    if L == 8 and net_pw is not None:
                        out["phys-wrong"] = net_pw(d, a, b)
                    if L in (4, 6, 8, 12) and net_po is not None:
                        out["phys-only"] = net_po(d, a, b)
                    for m, xh in out.items():
                        acc.setdefault(m, {"sr": [], "dp": [], "ae": []})
                        acc[m]["sr"] += M.stokes_rmse(xh, x)
                        acc[m]["dp"] += M.dolp_psnr(xh, x); acc[m]["ae"] += M.aolp_err(xh, x)
                for m, v in acc.items():
                    sr = float(np.mean(v["sr"])); dp = float(np.mean(v["dp"])); ae = float(np.mean(v["ae"]))
                    per_rows.append([name, L, m, f"{sr:.4f}", f"{dp:.2f}", f"{ae:.4f}"])
                    agg.setdefault((L, m), []).append(sr)
                    if L == 8 and m in win_l8:
                        win_l8[m].append(sr)
            # decoupled-learned on decoupled sensing
            if net_dec is not None:
                for L in Ls_dec:
                    srs, srs_np = [], []
                    for k, nz in enumerate(noises):
                        x = scene_batch(f, args.sp_channel, args.patch, args.ncrop, dev, args.seed + k)
                        dd = DG.make_masks(x.shape[0], L, args.patch, dev, seed=args.seed + 1, coupled=False)
                        ad = axis_analyzers(x.shape[0], L, dev)
                        gn = torch.Generator(device=dev).manual_seed(args.seed + 3)
                        bd = DG.add_noise(PB.measure(x, dd, ad), nz, "gaussian", gn)
                        srs += M.stokes_rmse(net_dec(dd, ad, bd), x)
                        srs_np += M.stokes_rmse(no_prior(dd, ad, bd, args.np_step, args.np_iters), x)
                    sr = float(np.mean(srs)); srn = float(np.mean(srs_np))
                    per_rows.append([name, L, "learned-decoupled", f"{sr:.4f}", "", ""])
                    agg.setdefault((L, "learned-decoupled"), []).append(sr)
                    per_rows.append([name, L, "decoupled-np", f"{srn:.4f}", "", ""])
                    agg.setdefault((L, "decoupled-np"), []).append(srn)
        el = time.time() - t0; eta = el / (si + 1) * (len(scenes) - si - 1)
        o8 = np.mean(agg[(8, "ours")]); a8 = np.mean(agg[(8, "aftv")])
        print(f"  [{si+1}/{len(scenes)}] {name}: ours@L8={o8:.4f} AF-TV@L8={a8:.4f} "
              f"({el/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)

    # aggregate table
    agg_rows = [["L", "method", "mean_sRMSE", "n_scenes"]]
    for (L, m) in sorted(agg):
        v = np.array(agg[(L, m)])
        agg_rows.append([L, m, f"{v.mean():.4f}", len(v)])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fo:
        csv.writer(fo).writerows(agg_rows)
    with open(args.out_per_scene, "w", newline="") as fo:
        csv.writer(fo).writerows(per_rows)

    ours8 = np.array(win_l8["ours"]); aftv8 = np.array(win_l8["aftv"])
    wins = int((ours8 < aftv8).sum()); n = len(ours8)
    p = sign_test_two_sided(wins, n)
    print(f"\n[D1] wrote {args.out} + {args.out_per_scene}", flush=True)
    print(f"[D1] L=8: ours mean {ours8.mean():.4f} vs AF-TV mean {aftv8.mean():.4f}; "
          f"ours wins {wins}/{n} scenes; exact two-sided sign test p={p:.5f}", flush=True)


if __name__ == "__main__":
    main()
