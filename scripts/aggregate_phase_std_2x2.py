"""
Aggregate the 2 x 2 amplitude-controlled phase-ensemble table.

Cells (all trained/evaluated under the identical ensemble protocol: 8k iters, seed 0,
base 64, T=8, patch 96; eval = final-iterate ckpt, nimg=64, L in {4,6,8},
noise-averaged over {0, 0.05, 0.1}):

  (zernike n=64, std=2)   existing  results/phase_complexity/k64/eval_final.csv
  (random bw=0.06, std=pi) existing results/ensemble_dim_formal_20260617_bw006/random_bw0.06/eval_final.csv
  (zernike n=64, std=pi)  NEW D2c   results/d2c_zernike_n64_stdpi/eval_final.csv
  (random bw=0.06, std=2) NEW D2c   results/d2c_random_bw006_std2/eval_final.csv

Also reports each cell's measured std(phi) and mean spectral entropy (same sampling
convention as run_ensemble_dim.py: 16 draws at size=96, seeds 1000+/2000+ series),
so the table shows entropy is (i) matched across families and (ii) insensitive to std.

  python scripts/aggregate_phase_std_2x2.py
"""
import sys, os, csv, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from core.zernike import zernike_wavefront, spectral_entropy
from core.spdata import _smooth_phase

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
SIZE, NSAMP = 96, 16
CELLS = [
    ("zernike", "n=64", 2.0,      "results/phase_complexity/k64/eval_final.csv"),
    ("zernike", "n=64", math.pi,  "results/d2c_zernike_n64_stdpi/eval_final.csv"),
    ("random",  "bw=0.06", 2.0,     "results/d2c_random_bw006_std2/eval_final.csv"),
    ("random",  "bw=0.06", math.pi, "results/ensemble_dim_formal_20260617_bw006/random_bw0.06/eval_final.csv"),
]


def phase_stats(ens, std):
    stds, ents = [], []
    for s in range(NSAMP):
        if ens == "zernike":
            g = torch.Generator(device="cpu").manual_seed(1000 + s)
            phi = zernike_wavefront(SIZE, SIZE, "cpu", g, 64, scale=std)
        else:
            g = torch.Generator(device="cpu").manual_seed(2000 + s)
            phi = _smooth_phase(SIZE, SIZE, "cpu", g, 0.06, std=std)
        stds.append(float(phi.std())); ents.append(float(spectral_entropy(phi)))
    return float(np.mean(stds)), float(np.mean(ents))


def learned_srmse(path):
    agg = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["method"] == "learned":
                agg.setdefault(int(r["L"]), []).append(float(r["stokes_rmse"]))
    return {L: float(np.mean(v)) for L, v in agg.items()}


rows = [["ensemble", "param", "phase_std_target", "phase_std_measured",
         "spectral_entropy", "srmse_L4", "srmse_L6", "srmse_L8", "source"]]
for ens, par, std, path in CELLS:
    sr = learned_srmse(path)
    mstd, ent = phase_stats(ens, std)
    rows.append([ens, par, f"{std:.4f}", f"{mstd:.4f}", f"{ent:.4f}",
                 f"{sr.get(4, float('nan')):.4f}", f"{sr.get(6, float('nan')):.4f}",
                 f"{sr.get(8, float('nan')):.4f}", path])
    print(f"{ens:8s} {par:8s} std={std:.3f} (measured {mstd:.3f}, entropy {ent:.3f}) "
          f"sRMSE L4/L6/L8 = {sr.get(4, float('nan')):.3f}/{sr.get(6, float('nan')):.3f}/"
          f"{sr.get(8, float('nan')):.3f}", flush=True)

out = "results/phase_std_2x2.csv"
with open(out, "w", newline="") as f:
    csv.writer(f).writerows(rows)
print(f"\n[2x2] wrote {out}", flush=True)

# structure-vs-amplitude decomposition at L=8 (for the manuscript paragraph)
v = {(r[0], r[2]): float(r[7]) for r in rows[1:]}
s2, spi = f"{2.0:.4f}", f"{math.pi:.4f}"
print(f"[2x2] L=8 family gap  @ std=2 : random/zernike = {v[('random', s2)]/v[('zernike', s2)]:.1f}x")
print(f"[2x2] L=8 family gap  @ std=pi: random/zernike = {v[('random', spi)]/v[('zernike', spi)]:.1f}x")
print(f"[2x2] L=8 amplitude effect zernike std2->pi: x{v[('zernike', spi)]/v[('zernike', s2)]:.1f}")
print(f"[2x2] L=8 amplitude effect random  std2->pi: x{v[('random', spi)]/v[('random', s2)]:.1f}")
