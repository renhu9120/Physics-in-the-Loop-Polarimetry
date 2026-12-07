"""Final-iterate version of the ensemble-dimensionality figure (mirrors
plot_ensemble_dim.py, but reads the eval_final.csv re-evaluations so the figure
matches the paper's final-checkpoint protocol). Entropies are ensemble
properties and are reused from the original aggregates. Read-only w.r.t.
results; writes figures/ensemble_dim.png and figures/ensemble_dim.pdf.

  python scripts/plot_ensemble_dim_final.py
"""
import sys, os, csv, glob, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from core.spdata import _smooth_phase

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "figures")
RAND_DIR = os.path.join(RES, "ensemble_dim_formal_20260617_bw006")
ZERN_CSV = os.path.join(RES, "phase_complexity", "phase_complexity.csv")


def navg_learned_L(path, L=8):
    vals = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["method"] == "learned" and int(r["L"]) == L:
                vals.append(float(r["stokes_rmse"]))
    return float(np.mean(vals)) if vals else float("nan")


def entropy_random(bw, size=96, n=16):
    from core.zernike import spectral_entropy
    es = [spectral_entropy(_smooth_phase(size, size, "cpu", torch.Generator().manual_seed(2000 + s), bw))
          for s in range(n)]
    return float(np.mean(es))


def load_zernike():
    ent = {}
    with open(ZERN_CSV) as f:
        for r in csv.DictReader(f):
            ent[int(r["n_modes"])] = float(r["spectral_entropy"])
    pts = []
    for d in sorted(glob.glob(os.path.join(RES, "phase_complexity", "k*"))):
        m = re.match(r"k(\d+)$", os.path.basename(d))
        ec = os.path.join(d, "eval_final.csv")
        if not m or not os.path.exists(ec):
            continue
        n = int(m.group(1))
        if n not in ent:
            continue
        pts.append((ent[n], navg_learned_L(ec, 8), f"n={n}"))
    n200_eval = os.path.join(RAND_DIR, "zernike_n200", "eval_final.csv")
    if os.path.exists(n200_eval):
        pts.append((0.7219, navg_learned_L(n200_eval, 8), "n=200"))
    return sorted(pts)


def load_random():
    pts = []
    for d in sorted(glob.glob(os.path.join(RAND_DIR, "random_bw*"))):
        m = re.search(r"random_bw([0-9.]+)", os.path.basename(d))
        ec = os.path.join(d, "eval_final.csv")
        if not m or not os.path.exists(ec):
            continue
        bw = float(m.group(1))
        pts.append((entropy_random(bw), navg_learned_L(ec, 8), f"bw={bw}"))
    return sorted(pts)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    zern = load_zernike()
    rand = load_random()

    out_csv = os.path.join(RES, "ensemble_dim", "ensemble_dim_final_reeval.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ensemble", "param", "spectral_entropy", "srmse_L8"])
        for e, v, p in zern:
            w.writerow(["zernike", p, f"{e:.4f}", f"{v:.4f}"])
        for e, v, p in rand:
            w.writerow(["random", p, f"{e:.4f}", f"{v:.4f}"])
    print(f"[plot] wrote {out_csv}")

    ze, zv = [p[0] for p in zern], [p[1] for p in zern]
    re_, rv = [p[0] for p in rand], [p[1] for p in rand]

    plt.figure(figsize=(4.2, 3.1))
    plt.plot(ze, zv, "o-", color="#1f77b4", lw=1.8, ms=5,
             label="Zernike (fixed low-dim basis)")
    plt.plot(re_, rv, "^--", color="#d62728", lw=1.8, ms=6,
             label="random (band-limited field)")

    z64 = min(zern, key=lambda p: abs(p[0] - 0.599))
    r06 = min(rand, key=lambda p: abs(p[0] - 0.577))
    xm = 0.5 * (z64[0] + r06[0])
    plt.axvline(xm, color="gray", ls=":", lw=1.0)
    ratio = r06[1] / max(1e-6, z64[1])
    plt.annotate(f"matched entropy:\n{ratio:.0f}$\\times$ gap",
                 xy=(xm, 0.42), xytext=(0.30, 0.34),
                 fontsize=8, color="dimgray",
                 arrowprops=dict(arrowstyle="->", color="dimgray", lw=0.9))

    plt.xlabel("spectral entropy of common phase $\\phi$")
    plt.ylabel("validation relative Stokes RMSE ($L{=}8$)")
    plt.ylim(0, 0.92)
    plt.legend(fontsize=8, loc="upper left", framealpha=0.9)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fp = os.path.join(FIGDIR, f"ensemble_dim.{ext}")
        plt.savefig(fp, dpi=200)
        print(f"[plot] wrote {fp}")
    print(f"[plot] matched-entropy contrast: zernike {z64[2]} (e={z64[0]:.3f}, {z64[1]:.3f}) "
          f"vs random {r06[2]} (e={r06[0]:.3f}, {r06[1]:.3f}) -> {ratio:.1f}x")


if __name__ == "__main__":
    main()
