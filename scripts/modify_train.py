"""
Modify-route trainer: Stokes-primary, anti-collapse objective for learned unrolled
vectorial phase retrieval.

Fixes the zero-collapse seen in sp_run1 (Jones-MSE -> trivial zero output, train loss
1.000) with three changes:
  (1) phase-invariant Stokes loss + L1 measurement-consistency (core/loss_pol),
  (2) a FIXED moderate-hard L window (no anneal into the L=4 zero basin),
  (3) cosine LR with a NONZERO floor (no freeze-at-zero).

Data sources (--data_mode): ctrl (known/zero-phase synthetic = M1 sanity),
spdataset (real Stokes surrogate = M2/M3), rgb (legacy synthetic). Mask coupling:
coupled SU(2) (ours, default) vs decoupled diagonal (--decoupled, the C2 control).

The validation Stokes RMSE is logged as a training diagnostic. Paper results use the
prespecified final iterate (final.pt), not the diagnostic best.pt checkpoint.

Smoke / timing (M0):
  python scripts/modify_train.py --data_mode ctrl --common_phase zero \
      --T 8 --base 48 --batch 8 --patch 64 --iters 60 --eval_every 30 --out results/m0_smoke
"""
import sys, os, time, csv, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core import pol_batched as PB, datagen as DG, metrics_pol as M, loss_pol as LP
from core.unrolled_big import BigUnrolledQPR


def build_net(args, dev):
    if args.model == "postproc":                                # matched learned baseline
        from core.baseline_net import LearnedPostProc
        return LearnedPostProc(base=args.base, unet_depth=args.unet_depth,
                               kinit=args.postproc_kinit, use_grad=not args.postproc_nograd).to(dev)
    if args.physics_mode != "correct":                          # physics-in-the-loop ablation
        from core.unrolled_physics_ablation import PhysicsAblationQPR
        return PhysicsAblationQPR(T=args.T, base=args.base, unet_depth=args.unet_depth,
                                  kinit=args.kinit, physics_mode=args.physics_mode).to(dev)
    return BigUnrolledQPR(T=args.T, base=args.base, unet_depth=args.unet_depth,
                          shared=not args.per_layer, kinit=args.kinit).to(dev)


def flow(d, a, b, T):
    """No-prior amplitude flow (the floor baseline)."""
    x = PB.spectral_init(d, a, b, n_iter=80); L = d.shape[1]
    for _ in range(T):
        x = x - (1.0 / L) * PB.amp_grad(x, d, a, b)
    return x


def make_x(args, B, size, dev, seed, eval=False):
    if args.data_mode == "ctrl":
        from core import datagen_ctrl as DC
        return DC.make_jones_batch_ctrl(B, size, dev, seed=seed,
                                        common_phase=args.common_phase, phase_nmodes=args.phase_nmodes)
    if args.data_mode == "spdataset":
        import core.spdata as SP
        SP._SP_FILES = EVAL_FILES if eval else TRAIN_FILES
        return SP.make_jones_batch_sp(B, size, dev, args.sp_root, channel=args.sp_channel,
                                      seed=seed, phase_mode=args.sp_phase,
                                      phase_nmodes=args.phase_nmodes, phase_bw=args.sp_phase_bw,
                                      phase_std=args.sp_phase_std)
    return DG.make_jones_batch(B, size, dev, seed=seed)


def axis_analyzers(B, L, dev, dtype=torch.float32):
    """Axis-aligned analyzers: first half measure E_x ([1,0]), second half E_y ([0,1]).
    Combined with diagonal masks -> FULLY decoupled sensing (no cross-channel info, so the
    relative phase S2,S3 is structurally unmeasurable): the learning-level extension of S3."""
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    a = torch.zeros(B, L, 2, dtype=cdt, device=dev)
    half = max(1, L // 2)
    a[:, :half, 0] = 1.0
    a[:, half:, 1] = 1.0
    return a


def gen(args, B, L, noise, size, dev, seed, eval=False):
    x = make_x(args, B, size, dev, seed, eval=eval)
    if args.decouple_sensing:
        d = DG.make_masks(B, L, size, dev, seed=seed * 7 + 1, coupled=False)
        a = axis_analyzers(B, L, dev)
    else:
        d = DG.make_masks(B, L, size, dev, seed=seed * 7 + 1, coupled=not args.decoupled)
        a = DG.make_analyzers(B, L, dev, seed=seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), noise, "gaussian", gn)
    return x, d, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_mode", default="ctrl", choices=["ctrl", "spdataset", "rgb"])
    ap.add_argument("--common_phase", default="zero", choices=["zero", "lowdim", "zernike", "random"])  # ctrl only
    ap.add_argument("--phase_nmodes", type=int, default=5,
                    help="Zernike-mode count for phase_mode/common_phase=zernike (complexity-continuum knob)")
    ap.add_argument("--sp_phase_bw", type=float, default=0.10,
                    help="random-field bandwidth for sp_phase=random (ensemble-dimensionality knob)")
    ap.add_argument("--sp_phase_std", type=float, default=None,
                    help="target std of the common phase for sp_phase=zernike/random "
                         "(default None = historical values: 2.0 zernike, pi random). "
                         "D2c phase-RMS control knob.")
    ap.add_argument("--decoupled", action="store_true", help="diagonal masks (weak C2 control)")
    ap.add_argument("--decouple_sensing", action="store_true",
                    help="diagonal masks + axis-aligned analyzers = fully decoupled sensing "
                         "(decisive C2: no cross-channel info, S2/S3 unmeasurable)")
    ap.add_argument("--sp_root", default=""); ap.add_argument("--sp_eval_root", default="")
    ap.add_argument("--sp_channel", type=int, default=1); ap.add_argument("--sp_exclude", default="")
    ap.add_argument("--sp_phase", default="lowdim", choices=["lowdim", "zernike", "random", "zero"],
                    help="SPDataset synthetic common wavefront (lowdim=learnable, recommended; "
                         "zernike=complexity-continuum knob via --phase_nmodes)")
    ap.add_argument("--model", default="unrolled", choices=["unrolled", "postproc"],
                    help="unrolled = ours; postproc = matched same-param U-Net baseline (no iterated "
                         "data-consistency) isolating the contribution of unrolling")
    ap.add_argument("--postproc_kinit", type=int, default=40, help="flow-init steps for postproc (0=spectral only)")
    ap.add_argument("--postproc_nograd", action="store_true", help="postproc input = x0 only (no grad cue)")
    ap.add_argument("--physics_mode", default="correct", choices=["correct", "none", "wrong"],
                    help="physics-in-the-loop ablation: none=recurrent CNN no physics (B2); "
                         "wrong=mismatched-mask gradient (B4)")
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--unet_depth", type=int, default=3); ap.add_argument("--per_layer", action="store_true")
    ap.add_argument("--kinit", type=int, default=40)
    ap.add_argument("--batch", type=int, default=12); ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--iters", type=int, default=40000); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr_floor_frac", type=float, default=0.1, help="eta_min = lr*frac (no freeze)")
    ap.add_argument("--lmin", type=int, default=6); ap.add_argument("--lmax", type=int, default=10)
    ap.add_argument("--noise_max", type=float, default=0.10)
    ap.add_argument("--lam_s", type=float, default=1.0); ap.add_argument("--lam_b", type=float, default=0.5)
    ap.add_argument("--lam_j", type=float, default=0.0)
    ap.add_argument("--eval_Ls", default="4,6,8"); ap.add_argument("--eval_noise", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--print_every", type=int, default=100,
                    help="lightweight progress print interval; does not run validation probes")
    ap.add_argument("--out", default="results/modify_run"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze_alpha", action="store_true", help="ablation: zero+freeze alpha (no CNN correction)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=2)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    eval_Ls = [int(s) for s in args.eval_Ls.split(",") if s]

    if args.data_mode == "spdataset":
        import core.spdata as SP
        global TRAIN_FILES, EVAL_FILES
        excl = [s for s in args.sp_exclude.split(",") if s]
        TRAIN_FILES = SP.list_sp_files(args.sp_root, exclude=excl)
        assert TRAIN_FILES, "no SPDataset train scenes; check --sp_root"
        EVAL_FILES = SP.list_sp_files(args.sp_eval_root, exclude=excl) if args.sp_eval_root else TRAIN_FILES
        assert EVAL_FILES, "no SPDataset eval scenes; check --sp_eval_root"

    net = build_net(args, dev)
    if args.freeze_alpha:                                       # ablation: no CNN correction
        net.alpha.data.zero_(); net.alpha.requires_grad_(False)
        print("[ablation] alpha frozen at 0 -> learnable step sizes only, no CNN correction", flush=True)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * args.lr_floor_frac)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    npar = sum(p.numel() for p in net.parameters())
    start, best = 0, 1e9                                         # best = lowest mean Stokes RMSE
    ck = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        start, best = st["it"] + 1, st["best"]
        print(f"[resume] from it={start}, best_srmse={best:.3f}", flush=True)
    logf = open(os.path.join(args.out, "train_log.csv"), "a", newline=""); logw = csv.writer(logf)
    if start == 0:
        logw.writerow(["it", "loss", "l_stokes", "l_meas", "lr", "L"]
                      + [f"srmse_L{Le}_learn" for Le in eval_Ls]
                      + [f"srmse_L{Le}_np" for Le in eval_Ls]
                      + [f"psnr_L{Le}_learn" for Le in eval_Ls])
    phase_desc = args.sp_phase if args.data_mode == "spdataset" else args.common_phase
    print(f"[modify_train] data={args.data_mode}/{phase_desc} decoupled={args.decoupled} "
          f"decouple_sensing={args.decouple_sensing} "
          f"T={args.T} base={args.base} params={npar/1e6:.2f}M batch={args.batch} patch={args.patch} "
          f"L[{args.lmin},{args.lmax}] lam_s={args.lam_s} lam_b={args.lam_b} lam_j={args.lam_j} "
          f"dev={dev} amp={args.amp} iters={args.iters}", flush=True)

    t0 = time.time()
    last_prog_it, last_prog_t = start, t0
    for it in range(start, args.iters + 1):
        L = int(np.random.randint(args.lmin, args.lmax + 1))
        noise = float(np.random.uniform(0.02, args.noise_max))
        x, d, a, b = gen(args, args.batch, L, noise, args.patch, dev, seed=it + 1)
        with torch.cuda.amp.autocast(enabled=args.amp):
            xh = net(d, a, b)
            loss, terms = LP.combined_loss(xh, x, d, a, b, args.lam_s, args.lam_b, args.lam_j)
        opt.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step()

        do_eval = (it % args.eval_every == 0 or it == args.iters)
        if args.print_every > 0 and (it % args.print_every == 0) and not do_eval:
            now = time.time()
            el = now - t0
            avg_per = el / max(1, it - start + 1)
            recent_per = (now - last_prog_t) / max(1, it - last_prog_it)
            eta = avg_per * (args.iters - it)
            mem = ""
            if dev == "cuda":
                mem = f" mem={torch.cuda.max_memory_allocated() / (1024**3):.1f}GB"
            print(f"it={it:6d}/{args.iters} [progress] loss={float(loss.detach()):.3f}"
                  f"(S={float(terms['stokes'].detach()):.3f},b={float(terms['meas'].detach()):.3f}) "
                  f"lr={sch.get_last_lr()[0]:.1e} L={L} | avg {avg_per*1000:.0f}ms/it "
                  f"recent {recent_per*1000:.0f}ms/it {el/60:.0f}m ETA {eta/60:.0f}m{mem}",
                  flush=True)
            last_prog_it, last_prog_t = it, now

        if do_eval:
            net.eval(); srl, srn, psl = [], [], []
            with torch.no_grad():
                for Le in eval_Ls:
                    xv, dv, av, bv = gen(args, 16, Le, args.eval_noise, args.patch, dev,
                                         seed=10**6 + Le, eval=True)
                    xh_l = net(dv, av, bv); xh_n = flow(dv, av, bv, 400)
                    srl.append(float(np.mean(M.stokes_rmse(xh_l, xv))))
                    srn.append(float(np.mean(M.stokes_rmse(xh_n, xv))))
                    psl.append(float(np.mean(M.psnr_jones(xh_l, xv))))
            net.train()
            mean_sr = float(np.mean(srl))
            el = time.time() - t0; per = el / max(1, it - start + 1); eta = per * (args.iters - it)
            sr_str = " ".join(f"L{Le}:{s:.2f}/{n:.2f}" for Le, s, n in zip(eval_Ls, srl, srn))
            print(f"it={it:6d}/{args.iters} loss={float(loss.detach()):.3f}"
                  f"(S={float(terms['stokes'].detach()):.3f},b={float(terms['meas'].detach()):.3f}) "
                  f"lr={sch.get_last_lr()[0]:.1e} L={L} | sRMSE learn/np {sr_str} "
                  f"| {per*1000:.0f}ms/it {el/60:.0f}m ETA {eta/60:.0f}m", flush=True)
            last_prog_it, last_prog_t = it, time.time()
            logw.writerow([it, f"{float(loss.detach()):.4f}",
                           f"{float(terms['stokes'].detach()):.4f}",
                           f"{float(terms['meas'].detach()):.4f}",
                           f"{sch.get_last_lr()[0]:.2e}", L]
                          + [f"{s:.4f}" for s in srl] + [f"{s:.4f}" for s in srn]
                          + [f"{s:.3f}" for s in psl]); logf.flush()
            if mean_sr < best:
                best = mean_sr; torch.save(net.state_dict(), os.path.join(args.out, "best.pt"))
        if it % args.ckpt_every == 0 or it == args.iters:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "it": it, "best": best}, ck)
    torch.save(net.state_dict(), os.path.join(args.out, "final.pt"))
    print(f"[done] final.pt saved at the prespecified final iterate; "
          f"diagnostic best validation sRMSE={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
