"""Compare final-iterate re-evaluation CSVs against the audited best.pt CSVs and
print every number the paper needs (noise-averaged sRMSE per method per L, plus
DoLP/AoLP for ours), ready for table filling.

  python scripts/compare_final_vs_best.py
"""
import csv, os, sys
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

def load(path):
    agg = defaultdict(list)      # (L, method) -> [(srmse, dolp, aolp)]
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            agg[(int(row["L"]), row["method"])].append(
                (float(row["stokes_rmse"]), float(row["dolp_psnr"]), float(row["aolp_err"])))
    return agg

def avg(agg, L, m, idx=0):
    v = agg.get((L, m))
    return sum(x[idx] for x in v) / len(v) if v else float("nan")

def table(title, old_path, new_path, methods, Ls):
    print(f"\n===== {title}")
    old, new = load(old_path), load(new_path)
    if new is None:
        print(f"  [missing] {new_path}")
        return
    hdr = "  {:<18}".format("method") + "".join(f"  L={L}: old->new  " for L in Ls)
    print(hdr)
    for m in methods:
        cells = []
        for L in Ls:
            o = avg(old, L, m) if old else float("nan")
            n = avg(new, L, m)
            cells.append(f"  {o:.3f}->{n:.3f}   ")
        print("  {:<18}".format(m) + "".join(cells))

# main table (tab:main)
table("MAIN (tab:main)",
      "results/sp_lowdim_coupled/eval_with_baseline.csv",
      "results/sp_lowdim_coupled/eval_final_with_baseline.csv",
      ["learned", "learned-postproc", "pnp-tv", "no-prior", "zero-pred"], [4, 6, 8, 12, 16])

# ours metrics vs L (tab:smetrics left) — dolp/aolp
new = load("results/sp_lowdim_coupled/eval_final_with_baseline.csv")
if new:
    print("\n===== ours metrics vs L (sRMSE / DoLP dB / AoLP rad), noise-avg")
    for L in [4, 6, 8, 12, 16]:
        print(f"  L={L:2d}: {avg(new,L,'learned',0):.3f} / {avg(new,L,'learned',1):.1f} / {avg(new,L,'learned',2):.3f}")
    print("\n===== sRMSE vs noise at L=8 (endpoints)")
    for m in ["learned", "learned-postproc", "pnp-tv", "no-prior"]:
        vals = {}
        with open("results/sp_lowdim_coupled/eval_final_with_baseline.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if int(row["L"]) == 8 and row["method"] == m:
                    vals[float(row["noise"])] = float(row["stokes_rmse"])
        print(f"  {m:<18} sigma=0: {vals.get(0.0, float('nan')):.3f}  sigma=0.1: {vals.get(0.1, float('nan')):.3f}")

# physics (tab:physics)
table("PHYSICS (tab:physics)",
      "results/sp_lowdim_coupled/eval_with_physics.csv",
      "results/sp_lowdim_coupled/eval_final_with_physics.csv",
      ["learned", "phys-none", "phys-wrong"], [4, 6, 8, 12])

# decoupled (tab:c2 rows 2-3)
table("DECOUPLED (tab:c2 rows 2-3)",
      "results/c2_decouple_sensing_eval.csv",
      "results/c2_decouple_sensing_eval_final.csv",
      ["learned", "no-prior"], [4, 6, 8, 12])

# ensembles (tab:dim / tab:sbwsweep)
ENS = [
    ("Zernike n=1",   "results/phase_complexity/k1"),
    ("Zernike n=5",   "results/phase_complexity/k5"),
    ("Zernike n=16",  "results/phase_complexity/k16"),
    ("Zernike n=64",  "results/phase_complexity/k64"),
    ("Zernike n=200", "results/ensemble_dim_formal_20260617_bw006/zernike_n200"),
    ("random bw=0.03","results/ensemble_dim_formal_20260617_bw006/random_bw0.03"),
    ("random bw=0.06","results/ensemble_dim_formal_20260617_bw006/random_bw0.06"),
    ("random bw=0.10","results/ensemble_dim_formal_20260617_bw006/random_bw0.1"),
    ("random bw=0.20","results/ensemble_dim_formal_20260617_bw006/random_bw0.2"),
]
print("\n===== ENSEMBLES (tab:dim: L6/L8; sbwsweep: L8), old->new noise-avg learned sRMSE")
for name, d in ENS:
    old = load(os.path.join(d, "eval.csv"))
    newE = load(os.path.join(d, "eval_final.csv"))
    if newE is None:
        print(f"  {name:<16} [pending]")
        continue
    o6 = avg(old, 6, "learned") if old else float("nan")
    o8 = avg(old, 8, "learned") if old else float("nan")
    print(f"  {name:<16} L6: {o6:.3f}->{avg(newE,6,'learned'):.3f}   L8: {o8:.3f}->{avg(newE,8,'learned'):.3f}")

# component-wise
print("\n===== COMPONENT (tab:scomp): see results/component_stokes_final.csv directly")
for p in ["results/component_stokes.csv", "results/component_stokes_final.csv"]:
    if os.path.exists(p):
        print(f"  --- {p}")
        print("  " + open(p, encoding="utf-8").read().strip().replace("\n", "\n  "))

# per-scene
print("\n===== PER-SCENE: results/per_scene_final.csv")
if os.path.exists("results/per_scene_final.csv"):
    print("  " + open("results/per_scene_final.csv", encoding="utf-8").read().strip().replace("\n", "\n  "))

# bootstrap
print("\n===== BOOTSTRAP: results/bootstrap_final.csv")
if os.path.exists("results/bootstrap_final.csv"):
    print("  " + open("results/bootstrap_final.csv", encoding="utf-8").read().strip().replace("\n", "\n  "))
