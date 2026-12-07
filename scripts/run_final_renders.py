"""Complete the final-iterate transition for figures: extract remaining final.pt
checkpoints, re-evaluate the four Zernike points not covered by the first
battery, regenerate the ensemble-dimensionality figure, and re-render the
qualitative and mechanism figures from final iterates.

  python scripts/run_final_renders.py
"""
import subprocess, sys, os, time
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import torch

PY = sys.executable
TEST = os.path.join("dataset", "SPDataset_trichromatic_original_50_10", "test")
ARCH = ["--T", "8", "--base", "64", "--unet_depth", "3", "--patch", "96", "--sp_channel", "1"]
SP = ["--data_mode", "spdataset", "--sp_root", TEST]

# 1) extract remaining final checkpoints
for r in ["phase_complexity/k2", "phase_complexity/k3", "phase_complexity/k8",
          "phase_complexity/k32", "sp_random_coupled"]:
    st = torch.load(os.path.join("results", r, "ckpt.pt"), map_location="cpu", weights_only=False)
    torch.save(st["net"], os.path.join("results", r, "final.pt"))
    print(f"[extract] {r}: it={st['it']} -> final.pt", flush=True)

def run(tag, args):
    t0 = time.time()
    print(f"\n===== [{tag}]", flush=True)
    rc = subprocess.run([PY] + args).returncode
    print(f"===== [{tag}] exit={rc}  {(time.time()-t0)/60:.1f} min", flush=True)
    return rc

fails = []
# 2) re-evaluate the remaining Zernike figure points at final iterates
for n in [2, 3, 8, 32]:
    rc = run(f"ens_k{n}", ["scripts/modify_eval.py",
        "--ckpt", f"results/phase_complexity/k{n}/final.pt",
        *SP, "--sp_phase", "zernike", "--phase_nmodes", str(n), *ARCH, "--nimg", "64",
        "--Ls", "4,6,8", "--noises", "0,0.05,0.1", "--no_pnp",
        "--out", f"results/phase_complexity/k{n}/eval_final.csv"])
    if rc: fails.append(f"k{n}")

# 3) ensemble-dimensionality figure from final evaluations
if run("plot_ensemble_dim", ["scripts/plot_ensemble_dim_final.py"]): fails.append("plot")

# 4) qualitative figures (final iterate)
for scene in ["0061", "0060"]:
    rc = run(f"qual_{scene}", ["scripts/render_qualitative.py",
        "--scene", os.path.join(TEST, f"{scene}.npy"),
        "--ckpt", "results/sp_lowdim_coupled/final.pt",
        "--L", "8", "--noise", "0.05", "--crop", "256", "--y0", "700", "--x0", "800",
        "--out", os.path.join("figures", f"qual_{scene}.png")])
    if rc: fails.append(f"qual_{scene}")

# 5) mechanism figures (final iterate)
if run("mech_coupling", ["scripts/render_mechanism_final.py", "--mode", "coupling",
        "--scene", os.path.join(TEST, "0056.npy"), "--x0", "1200"]): fails.append("mech_coupling")
if run("mech_phase", ["scripts/render_mechanism_final.py", "--mode", "phase",
        "--scene", os.path.join(TEST, "0053.npy")]): fails.append("mech_phase")

print(f"\n[run_final_renders] done. failures: {fails if fails else 'none'}", flush=True)
