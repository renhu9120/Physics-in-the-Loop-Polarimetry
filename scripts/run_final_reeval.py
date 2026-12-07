"""Sequential re-evaluation battery at the prespecified final training iterates.
The script reads final.pt checkpoints and writes *_final.csv result files.

  python scripts/run_final_reeval.py
"""
import subprocess, sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

PY = sys.executable
TEST = os.path.join("dataset", "SPDataset_trichromatic_original_50_10", "test")
ARCH = ["--T", "8", "--base", "64", "--unet_depth", "3", "--patch", "96", "--sp_channel", "1"]
SP = ["--data_mode", "spdataset", "--sp_root", TEST]

def run(tag, args):
    t0 = time.time()
    print(f"\n===== [{tag}] {' '.join(args)}", flush=True)
    r = subprocess.run([PY] + args)
    print(f"===== [{tag}] exit={r.returncode}  {(time.time()-t0)/60:.1f} min", flush=True)
    return r.returncode

jobs = []

# 1) physics ablation at final iterates (fast, no PnP) -> ours/phys-none/phys-wrong
jobs.append(("physics_final", ["scripts/modify_eval.py",
    "--ckpt", "results/sp_lowdim_coupled/final.pt",
    "--ckpt_physnone", "results/sp_phys_none/final.pt",
    "--ckpt_physwrong", "results/sp_phys_wrong/final.pt",
    *SP, "--sp_phase", "lowdim", *ARCH, "--nimg", "64",
    "--Ls", "4,6,8,12", "--noises", "0,0.05,0.1", "--no_pnp",
    "--out", "results/sp_lowdim_coupled/eval_final_with_physics.csv"]))

# 2) decoupled-sensing learned model at final iterate (fast, no PnP)
jobs.append(("decoupled_final", ["scripts/modify_eval.py",
    "--ckpt", "results/sp_decouple_sensing/final.pt",
    "--decouple_sensing",
    *SP, "--sp_phase", "lowdim", *ARCH, "--nimg", "64",
    "--Ls", "4,6,8,12", "--noises", "0,0.05,0.1", "--no_pnp",
    "--out", "results/c2_decouple_sensing_eval_final.csv"]))

# 3) ensemble/learnability models at final iterates (fast, no PnP)
ENS = [
    ("results/phase_complexity/k1",  ["--sp_phase", "zernike", "--phase_nmodes", "1"]),
    ("results/phase_complexity/k5",  ["--sp_phase", "zernike", "--phase_nmodes", "5"]),
    ("results/phase_complexity/k16", ["--sp_phase", "zernike", "--phase_nmodes", "16"]),
    ("results/phase_complexity/k64", ["--sp_phase", "zernike", "--phase_nmodes", "64"]),
    ("results/ensemble_dim_formal_20260617_bw006/zernike_n200", ["--sp_phase", "zernike", "--phase_nmodes", "200"]),
    ("results/ensemble_dim_formal_20260617_bw006/random_bw0.03", ["--sp_phase", "random", "--sp_phase_bw", "0.03"]),
    ("results/ensemble_dim_formal_20260617_bw006/random_bw0.06", ["--sp_phase", "random", "--sp_phase_bw", "0.06"]),
    ("results/ensemble_dim_formal_20260617_bw006/random_bw0.1",  ["--sp_phase", "random", "--sp_phase_bw", "0.1"]),
    ("results/ensemble_dim_formal_20260617_bw006/random_bw0.2",  ["--sp_phase", "random", "--sp_phase_bw", "0.2"]),
]
for out_dir, phase in ENS:
    tag = "ens_" + out_dir.split("/")[-1]
    jobs.append((tag, ["scripts/modify_eval.py",
        "--ckpt", f"{out_dir}/final.pt",
        *SP, *phase, *ARCH, "--nimg", "64",
        "--Ls", "4,6,8", "--noises", "0,0.05,0.1", "--no_pnp",
        "--out", f"{out_dir}/eval_final.csv"]))

# 4) main table with AF-TV + matched post-processor (heavy)
jobs.append(("baseline_final", ["scripts/modify_eval.py",
    "--ckpt", "results/sp_lowdim_coupled/final.pt",
    "--ckpt_postproc", "results/sp_postproc_lowdim/final.pt",
    *SP, "--sp_phase", "lowdim", *ARCH, "--nimg", "64",
    "--Ls", "4,6,8,12,16", "--noises", "0,0.05,0.1",
    "--pnp_tv_weight", "0.03", "--pnp_K", "200",
    "--out", "results/sp_lowdim_coupled/eval_final_with_baseline.csv"]))

# 5) component-wise Stokes at final iterates (fast)
jobs.append(("component_final", ["scripts/eval_component_stokes.py",
    "--ckpt", "results/sp_lowdim_coupled/final.pt",
    "--ckpt_decouple", "results/sp_decouple_sensing/final.pt",
    "--sp_test", TEST, "--out", "results/component_stokes_final.csv"]))

# 6) per-scene at final iterate (heavy: PnP per scene)
jobs.append(("per_scene_final", ["scripts/eval_per_scene.py",
    "--ckpt", "results/sp_lowdim_coupled/final.pt",
    "--sp_test", TEST, "--out", "results/per_scene_final.csv"]))

# 7) evaluation bootstrap at final iterate (heaviest)
jobs.append(("bootstrap_final", ["scripts/eval_bootstrap.py",
    "--ckpt", "results/sp_lowdim_coupled/final.pt",
    "--sp_test", TEST, "--out", "results/bootstrap_final.csv"]))

fails = []
for tag, args in jobs:
    if run(tag, args) != 0:
        fails.append(tag)
print(f"\n[run_final_reeval] done. failures: {fails if fails else 'none'}", flush=True)
